# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import torch
from vllm.triton_utils import HAS_TRITON
from vllm.utils.torch_utils import direct_register_custom_op

# Bound fusion to small batches; large prefill keeps the CANN kernels.
_MAX_DECODE_TOKENS = 32

if HAS_TRITON:
    from vllm_ascend.ops.triton.sigmoid_mul import sigmoid_mul_triton


def sigmoid_mul(attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Apply the attention output gate with the eager intermediate dtype."""
    if (
        HAS_TRITON
        and attn_output.device.type == "npu"
        and attn_output.ndim == gate.ndim == 2
        and attn_output.shape[0] <= _MAX_DECODE_TOKENS
        and attn_output.shape == gate.shape
        and attn_output.dtype == gate.dtype
        and attn_output.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return sigmoid_mul_triton(attn_output, gate)
    return attn_output * torch.sigmoid(gate)


def _sigmoid_mul_fake(attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(attn_output, memory_format=torch.contiguous_format)


direct_register_custom_op(
    op_name="ascend_sigmoid_mul",
    op_func=sigmoid_mul,
    fake_impl=_sigmoid_mul_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
