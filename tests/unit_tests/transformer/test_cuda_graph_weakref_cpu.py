# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CPU regressions for CUDA graph tensor lifetimes."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.transformer import cuda_graphs


def test_weakref_failure_retains_tensor_without_distributed_initialization(monkeypatch):
    tensor = torch.ones(4, dtype=torch.float64)
    tensor.is_from_global_mempool = True

    def fail_weakref(_tensor):
        raise RuntimeError("unsupported dtype")

    monkeypatch.setattr(cuda_graphs, "HAVE_TE_GRAPHS", True)
    monkeypatch.setattr(cuda_graphs, "make_weak_ref", fail_weakref, raising=False)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: pytest.fail("no process group"))
    result = cuda_graphs.make_weakref(tensor)
    assert result is tensor
    assert result.dtype == torch.float64
    torch.testing.assert_close(result, torch.ones(4, dtype=torch.float64))


def test_replay_registers_output_hooks_on_each_backward_node(monkeypatch):
    static_in, static_out, grad_in, grad_out = (torch.empty(3) for _ in range(4))
    static_out.can_skip_replay_copy = False
    runner = SimpleNamespace(
        status=cuda_graphs._GraphStatus.FWD_READY,
        fwd_graph_input_surface=(static_in,),
        fwd_graph_output_surface=(static_out,),
        static_grad_inputs=(grad_in,),
        static_grad_outputs=(grad_out,),
        fwd_graph=SimpleNamespace(replay=lambda: torch.mul(static_in, 3, out=static_out)),
        bwd_graph=SimpleNamespace(replay=lambda: torch.mul(grad_out, 3, out=grad_in)),
        bwd_graph_replay_complete_event=SimpleNamespace(record=lambda stream: None),
        params_to_backprop=(),
        fp8_enabled=False,
        fp4_enabled=False,
        gtp_remat=False,
        use_stream=False,
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    callbacks = []
    for step in range(3):
        x = (torch.arange(3.0) + step).requires_grad_()
        (out,) = cuda_graphs._CudagraphReplayNode.apply(runner, False, x)
        assert out.data_ptr() == static_out.data_ptr()
        assert out.can_skip_replay_copy is False
        out.register_hook(lambda grad, step=step: callbacks.append(step))
        runner.status = cuda_graphs._GraphStatus.BWD_READY
        out.square().sum().backward()
        torch.testing.assert_close(x.grad, 18 * x.detach())
    assert callbacks == [0, 1, 2]
