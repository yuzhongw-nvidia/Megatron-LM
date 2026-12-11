# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch

from megatron.core.packed_seq_params import FixedAttentionPackedLayout, PackedSeqParams


def make_pack(bounds, padded=None):
    q = torch.tensor(bounds, dtype=torch.int32)
    p = torch.tensor(padded, dtype=torch.int32) if padded is not None else q
    return PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=q,
        cu_seqlens_kv=q.view_as(q),
        cu_seqlens_q_padded=p,
        cu_seqlens_kv_padded=p,
        max_seqlen_q=16,
        max_seqlen_kv=16,
        cp_partition_mode="contiguous",
    )


def test_fixed_attention_layout_retains_aliases_and_validates_new_batches():
    first = make_pack([0, 7, 15], [0, 8, 16])
    layout = FixedAttentionPackedLayout.bind(None, first)
    assert layout.params.cu_seqlens_q is layout.params.cu_seqlens_kv
    assert layout.params.cu_seqlens_q_padded is layout.params.cu_seqlens_kv_padded
    assert layout.params.cu_seqlens_q.data_ptr() != first.cu_seqlens_q.data_ptr()
    assert layout.params.thd_cp_host_cu_seqlens_q == [0, 8, 16]
    assert FixedAttentionPackedLayout.bind(layout, make_pack([0, 7, 15], [0, 8, 16])) is layout
    # Same token count and tensor shape, different valid or physical document boundary.
    for changed in (make_pack([0, 8, 15], [0, 8, 16]), make_pack([0, 7, 15], [0, 12, 16])):
        with pytest.raises(ValueError, match="boundaries or CP topology"):
            FixedAttentionPackedLayout.bind(layout, changed)
    first.cu_seqlens_q[1] = 6
    with pytest.raises(ValueError, match="boundaries or CP topology"):
        FixedAttentionPackedLayout.bind(layout, first)
    assert layout.params.cu_seqlens_q.tolist() == [0, 7, 15]


def test_fixed_attention_layout_rejects_changed_communicator_and_keeps_padded_slots():
    params = make_pack([0, 16, 16])
    layout = FixedAttentionPackedLayout.bind(None, params)
    assert layout.params.cu_seqlens_q.tolist() == [0, 16, 16]
    assert layout.params.thd_cp_host_cu_seqlens_q == [0, 16]
    params.local_cp_size = 1
    with pytest.raises(ValueError, match="boundaries or CP topology"):
        FixedAttentionPackedLayout.bind(layout, params)
