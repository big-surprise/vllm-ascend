# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

_MIN_BLOCK_SIZE = 64


@triton.jit
def _sigmoid_mul_kernel(
    X,
    Gate,
    Output,
    x_stride_row: tl.constexpr,
    x_stride_col: tl.constexpr,
    gate_stride_row: tl.constexpr,
    gate_stride_col: tl.constexpr,
    width: tl.constexpr,
    numel: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = offsets // width, offsets % width
    mask = offsets < numel
    x = tl.load(X + row * x_stride_row + col * x_stride_col, mask, 0).to(tl.float32)
    gate = tl.load(Gate + row * gate_stride_row + col * gate_stride_col, mask, 0).to(tl.float32)
    # Eager sigmoid materializes in gate.dtype before the multiplication.
    scale = tl.sigmoid(gate).to(Gate.dtype.element_ty).to(tl.float32)
    tl.store(Output + offsets, x * scale, mask)


def sigmoid_mul_triton(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    numel = x.numel()
    if numel:
        init_device_properties_triton()
        block_size = triton.next_power_of_2(max(_MIN_BLOCK_SIZE, triton.cdiv(numel, get_vectorcore_num())))
        grid = (triton.cdiv(numel, block_size),)
        _sigmoid_mul_kernel[grid](
            x,
            gate,
            output,
            *x.stride(),
            *gate.stride(),
            x.shape[1],
            numel,
            BLOCK=block_size,
        )
    return output
