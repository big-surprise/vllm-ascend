# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Direct-output bridge to the unchanged CANN TND/paged FlashAttn kernel."""

from importlib import import_module

import torch

from vllm_ascend.utils import bootstrap_custom_op_env


def get_flash_attn_out_op():
    """Resolve before graph capture; old extension builds retain the copy path."""
    bootstrap_custom_op_env()
    try:
        import_module("vllm_ascend.vllm_ascend_C")
    except ImportError:
        return None
    if not hasattr(torch.ops._C_ascend, "has_flash_attn_out") or not torch.ops._C_ascend.has_flash_attn_out():
        return None
    return flash_attn_out


def flash_attn_out(
    q,
    k,
    v,
    *,
    output,
    block_table,
    cu_seqlens_q,
    cu_seqlens_kv,
    seqused_q,
    seqused_kv,
    sinks,
    metadata,
    softmax_scale,
    mask_mode,
    attn_mask,
    win_left,
    win_right,
    max_seqlen_q,
    max_seqlen_kv,
    layout_q,
    layout_kv,
    layout_out,
    return_softmax_lse,
):
    if (layout_q, layout_kv, layout_out) != ("TND", "PA_BBND", "TND"):
        raise ValueError("flash_attn_out supports TND with PA_BBND caches")
    if cu_seqlens_kv is not None or seqused_q is not None or return_softmax_lse:
        raise ValueError("flash_attn_out requires paged KV lengths and no LSE output")
    torch.ops._C_ascend.flash_attn_out(
        q,
        k,
        v,
        output,
        block_table,
        cu_seqlens_q,
        seqused_kv,
        sinks,
        attn_mask,
        metadata,
        softmax_scale,
        mask_mode,
        win_left,
        win_right,
        max_seqlen_q,
        max_seqlen_kv,
    )
