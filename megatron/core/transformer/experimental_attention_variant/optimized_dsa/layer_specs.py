# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Opt-in hybrid stack with packed KPool scoring and absorbed MLA projections."""

import os
from dataclasses import replace

import torch

from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec

from ..absorbed_mla import AbsorbedMLASelfAttention
from ..dsa import DSAIndexer, DSAttention
from . import dispatch, kpool


class ProfiledAbsorbedMLASelfAttention(AbsorbedMLASelfAttention):
    """Mark the default attention path with the same ranges as the packed path."""

    def forward(self, hidden_states, *args, **kwargs):
        """Mark the attention interval on the host, including MLA checkpoint replay."""
        if os.getenv("MCORE_DSA_NVTX") != "1":
            return super().forward(hidden_states, *args, **kwargs)

        with torch.cuda.nvtx.range("PackedDSA/F"):
            output, bias = super().forward(hidden_states, *args, **kwargs)
        if output.requires_grad and hidden_states.requires_grad:
            # This layer's input is the private pre-attention norm output.
            # Retain only the range handle between its two gradient hooks.
            handle = []

            def start(grad):
                handle.append(torch.cuda.nvtx.range_start("PackedDSA/B"))

            def finish(grad):
                if handle:
                    torch.cuda.nvtx.range_end(handle.pop())

            output.register_hook(start)
            hidden_states.register_hook(finish)
        return output, bias


class PackedAbsorbedMLASelfAttention(ProfiledAbsorbedMLASelfAttention):
    """Project and rotate the absorbed query directly in token order."""

    _packed_ops = dispatch


class PackedDSAIndexer(DSAIndexer):
    """Use key-dtype compression and HF scoring when KPool is enabled."""

    _kpool_ops = kpool
    _packed_rope = dispatch


class PackedDSAttention(DSAttention):
    """Reuse MCore's CP gather, index sharing and sparse attention backends."""

    _packed_ops = dispatch


def _packed_dsa_spec(stack):
    # Reuse parameter construction and sharding from the existing MLA and MTP specs.
    layer = stack.submodules.dsa_layer
    mla = layer.submodules.self_attention
    core = mla.submodules.core_attention
    indexer = replace(core.submodules.indexer, module=PackedDSAIndexer)
    core = replace(
        core, module=PackedDSAttention, submodules=replace(core.submodules, indexer=indexer)
    )
    mla = replace(
        mla,
        module=PackedAbsorbedMLASelfAttention,
        submodules=replace(mla.submodules, core_attention=core),
    )
    layer = replace(layer, submodules=replace(layer.submodules, self_attention=mla))
    return replace(stack, submodules=replace(stack.submodules, dsa_layer=layer))


def _profiled_default_spec(stack):
    """Keep the default core, indexer and projection implementations intact."""
    layer = stack.submodules.dsa_layer
    mla = layer.submodules.self_attention
    if mla.module is not AbsorbedMLASelfAttention:
        raise ValueError("Expected absorbed MLA in the default DSA spec")
    mla = replace(mla, module=ProfiledAbsorbedMLASelfAttention)
    layer = replace(layer, submodules=replace(layer.submodules, self_attention=mla))
    return replace(stack, submodules=replace(stack.submodules, dsa_layer=layer))


optimized_dsa_stack_spec = _packed_dsa_spec(hybrid_stack_spec)
profiled_default_stack_spec = _profiled_default_spec(hybrid_stack_spec)
