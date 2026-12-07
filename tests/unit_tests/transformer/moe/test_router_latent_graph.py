# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
from megatron.core.tensor_parallel.random import is_activation_recomputing
from megatron.core.transformer.cuda_graphs import (
    CudaGraphManager,
    _CudagraphGlobalRecord,
    _CudagraphReplayNode,
    _CudaGraphRunner,
    _GraphStatus,
)
from megatron.core.transformer.enums import CudaGraphModule
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe.moe_layer import MoELayer, _RouterAndLatentProjection
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.moe.token_dispatcher import MoEFlexTokenDispatcher
from megatron.core.transformer.transformer_config import TransformerConfig


@pytest.mark.parametrize("dynamic_cp", [False, True])
def test_router_projection_boundary_and_gradients(dynamic_cp, monkeypatch):
    """Both branches consume one input. Dispatch owns the original mask and THD metadata."""
    layer = MoELayer.__new__(MoELayer)
    config = SimpleNamespace(
        cuda_graph_impl="local",
        moe_megakernel_backend=None,
        moe_latent_size=3,
        sequence_parallel=False,
    )
    MegatronModule.__init__(layer, config)
    layer.shared_expert_overlap = False
    layer.router = TopKRouter.__new__(TopKRouter)
    torch.nn.Module.__init__(layer.router)
    layer.router.gate = torch.nn.Linear(4, 3, bias=False)
    layer.fc1_latent_proj = torch.nn.Linear(4, 3, bias=False)
    project = layer.fc1_latent_proj.forward
    calls = []

    def project_input(x):
        calls.append("fc1")
        # TE Linear exposes a view of the flat GEMM output for THD input.
        projected = project(x.flatten(0, -2))
        return projected.view(*x.shape[:-1], projected.shape[-1]), None

    monkeypatch.setattr(layer.fc1_latent_proj, "forward", project_input)

    group = object() if dynamic_cp else None
    pack = PackedSeqParams(local_cp_size=2 if dynamic_cp else None, cp_group=group)
    layer.token_dispatcher = MoEFlexTokenDispatcher.__new__(MoEFlexTokenDispatcher)
    monkeypatch.setattr(layer.token_dispatcher, "wrap_layer_input", lambda x: x)

    def route(x, padding_mask, input_ids, packed_seq_params):
        calls.append("router")
        assert torch.equal(padding_mask, mask.T) and torch.equal(input_ids, ids)
        if packed_seq_params is not pack:
            if dynamic_cp:
                assert packed_seq_params.cp_group is group and packed_seq_params.local_cp_size == 2
            else:
                assert packed_seq_params is None
        probs = layer.router.gate(x.float()).softmax(-1).reshape(-1, 3)
        return probs, probs == probs.amax(dim=-1, keepdim=True)

    def dispatch(latent, routing_map, probs, padding_mask, packed_seq_params):
        calls.append("dispatch")
        assert padding_mask is mask and packed_seq_params is pack
        assert probs.dtype == torch.float32 and routing_map.dtype == torch.bool
        return latent.view(-1, 3), probs * routing_map

    monkeypatch.setattr(layer.router, "forward", route)
    monkeypatch.setattr(layer.token_dispatcher, "dispatch_preprocess", dispatch)
    region = _RouterAndLatentProjection(layer)

    def run_graph(**kwargs):
        calls.append("enter")
        outputs = region(**kwargs)
        assert outputs[0]._base is None
        calls.append("exit")
        return outputs

    for step in range(2):
        x = torch.arange(16, dtype=torch.float32).view(4, 1, 4).sub(8 + step).requires_grad_()
        ids = torch.arange(4).view(1, 4) + step
        mask = ids.remainder(2).bool()
        results = []
        for graph in (None, run_graph):
            layer._router_latent_graph = graph
            calls.clear()
            latent, scores = layer._route_for_dispatch(x, mask, ids, pack)
            assert calls == (
                ["router", "fc1", "dispatch"]
                if graph is None
                else ["enter", "router", "fc1", "exit", "dispatch"]
            )
            grads = torch.autograd.grad((latent * scores).sum(), (x, *layer.parameters()))
            results.append((latent, scores, *grads))
        for eager, graphed in zip(*results):
            torch.testing.assert_close(graphed, eager, rtol=0, atol=0)

    with torch.no_grad():
        layer._route_for_dispatch(x, mask, ids, pack)


def test_attnres_router_projection_scope_and_gtp_placement(monkeypatch):
    config = TransformerConfig(
        num_layers=4,
        hidden_size=128,
        num_attention_heads=8,
        num_moe_experts=8,
        moe_latent_size=64,
        add_bias_linear=False,
        is_hybrid_model=True,
        enable_attention_residuals=True,
        attn_res_block_layers=2,
        cuda_graph_impl="local",
        cuda_graph_modules=["attn", "moe_router_latent_proj"],
    )
    assert config.cuda_graph_modules == [
        CudaGraphModule.attn,
        CudaGraphModule.moe_router_latent_proj,
    ]
    monkeypatch.setattr(
        gtp, "_CUDA_GRAPH_MODULES", {scope.name for scope in config.cuda_graph_modules}
    )
    monkeypatch.setattr(gtp, "_FULL_ITERATION", False)
    monkeypatch.setattr(gtp, "_MOE_SHARED_EXPERT_OVERLAP", False)
    for role, captured in (
        ("fc1_latent_proj", True),
        ("fc2_latent_proj", False),
        ("shared_experts.linear_fc1", False),
        ("experts.linear_fc1", False),
    ):
        chain = gtp._classify_param_chain(f"decoder.layers.1.mlp.{role}.weight")
        assert gtp._chain_is_graphed(chain) == captured


@pytest.mark.parametrize("recompute", [False, True])
def test_capture_uses_recorded_gtp_gather_phase(recompute):
    runner = SimpleNamespace(
        gtp_recompute_forward=recompute, func=lambda: is_activation_recomputing()
    )
    assert not is_activation_recomputing()
    assert _CudaGraphRunner._run_capture_forward(runner) is recompute
    assert not is_activation_recomputing()


@pytest.mark.parametrize(
    "options,error",
    [
        (dict(moe_latent_size=None), "latent MoE"),
        (dict(cuda_graph_modules=["moe_router", "moe_router_latent_proj"]), "overlaps"),
        (
            dict(
                fp8="hybrid",
                fp8_recipe="delayed",
                recompute_granularity="selective",
                recompute_modules=["moe"],
            ),
            "delayed-scaling",
        ),
    ],
)
def test_router_projection_rejects_incompatible_scopes(options, error, monkeypatch):
    if "fp8" in options:
        # This configuration check exercises a supported TE version without constructing a kernel.
        monkeypatch.setattr(
            "megatron.core.transformer.transformer_config.is_te_min_version", lambda *_: True
        )
    config = dict(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=8,
        num_moe_experts=4,
        moe_latent_size=64,
        cuda_graph_impl="local",
        cuda_graph_modules=["moe_router_latent_proj"],
    )
    with pytest.raises(ValueError, match=error):
        TransformerConfig(**(config | options))


def test_checkpoint_forward_and_recompute_select_distinct_router_runners(monkeypatch):
    def runner(grad_enabled):
        return SimpleNamespace(
            status=_GraphStatus.FWD_READY,
            grad_enabled=grad_enabled,
            mempool=1,
            captures_router_latent_projection=True,
            get_mismatch_errors=lambda *_: [],
        )

    recompute, first_forward = runner(True), runner(False)
    manager = SimpleNamespace(
        need_backward=True,
        _initialize_mempool=lambda: None,
        cudagraph_runners=[recompute, first_forward],
    )
    monkeypatch.setattr(_CudagraphGlobalRecord, "cudagraph_created", True)
    for grad_enabled, expected in ((False, first_forward), (True, recompute)):
        with torch.set_grad_enabled(grad_enabled):
            actual = CudaGraphManager.get_cudagraph_runner(manager, None, (), {}, True)
        assert actual is expected


def test_replay_hands_eager_dispatch_independent_storage():
    # The next graph sharing the pool may overwrite the previous router's static surfaces.
    buffers = [
        torch.ones(2, 3, dtype=dtype) for dtype in (torch.bfloat16, torch.float32, torch.bool)
    ]
    runner = SimpleNamespace(
        captures_router_latent_projection=True,
        fwd_graph=SimpleNamespace(replay=lambda: None),
        status=_GraphStatus.FWD_READY,
        fwd_graph_input_surface=(),
        fwd_graph_output_surface=buffers,
        fp8_enabled=False,
        fp4_enabled=False,
        use_stream=False,
    )
    first = _CudagraphReplayNode.forward(SimpleNamespace(), runner, False)
    for buffer in buffers:
        buffer.zero_()
    second = _CudagraphReplayNode.forward(SimpleNamespace(), runner, False)
    for saved, current, buffer in zip(first, second, buffers):
        torch.testing.assert_close(saved, torch.ones_like(buffer))
        torch.testing.assert_close(current, buffer)
        assert saved.can_skip_replay_copy is False
