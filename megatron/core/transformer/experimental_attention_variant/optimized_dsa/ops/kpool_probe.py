# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Opt-in device qualification and dispatch evidence for the packed KPool benchmark."""

import os
from contextlib import contextmanager
from functools import lru_cache

import torch


@contextmanager
def scoring_precision(hf_scoring):
    """Limit any change in TF32 policy to the HF discrete selector."""
    old = torch.backends.cuda.matmul.allow_tf32
    change = hf_scoring and not old and os.getenv("MCORE_KPOOL_VERIFY") == "1"
    if change:
        torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        if change:
            torch.backends.cuda.matmul.allow_tf32 = old


@lru_cache(maxsize=None)
def _emit(rank, path, capturing):
    print(f"KPOOL_PATH rank={rank} path={path} capture={int(capturing)}", flush=True)


def record(path):
    """Record each dispatch once per rank in eager and in graph capture."""
    if os.getenv("MCORE_KPOOL_VERIFY") == "1":
        _emit(torch.distributed.get_rank(), path, torch.cuda.is_current_stream_capturing())


@torch.no_grad()
def verify_device():
    """Qualify the device before graph warm-up using an isolated RNG and fixed BF16 data."""
    from .kpool_indices import prepare_pool_indices
    from .kpool_scores import pooled_scores
    from .kpool_select import get_cuda_selector

    sm = torch.cuda.get_device_capability()
    rank = torch.distributed.get_rank()
    if sm not in ((10, 0), (10, 3)):
        raise RuntimeError(f"Unsupported KPool device {sm}")
    selector = get_cuda_selector()
    if selector is None:
        raise RuntimeError("KPool CUB selector failed to load")
    rng = torch.Generator(device="cuda").manual_seed(65)
    opts = dict(generator=rng, dtype=torch.bfloat16, device="cuda")
    q = torch.randn((1024, 1, 32, 128), **opts)
    k = torch.randn((16384, 1, 128), **opts)
    w = torch.randn((1024, 1, 32), **opts).float() * (32**-0.5)
    with scoring_precision(True):
        logits = q.transpose(0, 1).float() @ k.permute(1, 2, 0).float().unsqueeze(1)
        logits.mul_(128**-0.5).relu_()
        reference = (w.transpose(0, 1).unsqueeze(-2) @ logits).squeeze(-2)
        del logits
        scores = pooled_scores(q, k, w, None, None, None, None)
        if not torch.equal(scores, reference):
            error = (scores - reference).abs().amax().item()
            raise RuntimeError(f"KPool score mismatch vs TF32 reference on {sm}, max {error}")
        starts = torch.zeros(1024, device="cuda", dtype=torch.long)
        ends = torch.full_like(starts, 65536)
        base = torch.arange(16384, device="cuda") * 4
        ids = torch.empty((1, 1024, 2051), dtype=torch.int32, device="cuda")
        selector(scores, base, starts, ends, ids)
        packed, lengths = prepare_pool_indices(ids)
        selected = packed[:, :, :2048:4].long() // 4
        if not torch.all(lengths == 2048) or not torch.all(ids[:, :, 2048:] == -1):
            raise RuntimeError("KPool candidate count or tail mismatch")
        actual = reference.gather(-1, selected).sort(descending=True).values
        if not torch.equal(actual, reference.topk(512).values):
            raise RuntimeError("KPool CUDA selection mismatch")
        if not torch.all(selected.diff(dim=-1) > 0):
            raise RuntimeError("KPool groups are not strictly increasing")
    print(
        f"KPOOL_CHECK rank={rank} sm={sm} exact_scores=True selector=True indices=True", flush=True
    )
