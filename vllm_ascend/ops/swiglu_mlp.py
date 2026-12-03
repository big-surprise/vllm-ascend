# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import torch
import torch_npu
from vllm import envs
from vllm.config import get_current_vllm_config
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.utils.torch_utils import direct_register_custom_op
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.device_config import is_950
from vllm_ascend.utils import bootstrap_custom_op_env, enable_dense_sp

TOKEN_LIMIT = 64
ACL_FORMAT_ND = 2


def _ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def prepare_swiglu_mlp_weight(layer):
    """Pack the local TP weight before generic NZ conversion and graph capture."""
    prefix = layer.prefix
    if not prefix.endswith((".mlp.gate_up_proj", ".mlp.down_proj")):
        return
    fusion = get_ascend_config().ascend_fusion_config
    if not fusion.fusion_ops_swiglu_mlp or not is_950() or envs.VLLM_BATCH_INVARIANT:
        return
    config = get_current_vllm_config()
    if (
        config.lora_config is not None
        or config.model_config.hf_text_config.model_type != "qwen3_5_text"
        or enable_dense_sp(config)
    ):
        return
    weight = layer.weight.detach()
    if (
        weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or weight.device.type != "npu"
        or layer.bias is not None
        or layer.custom_op is not None
        or min(weight.shape) == 0
        or any(dim % 16 for dim in weight.shape)
    ):
        return
    if getattr(layer, "gather_output", False) or not getattr(layer, "input_is_parallel", True):
        return
    if not hasattr(torch.ops._C_ascend, "has_fused_swiglu_mlp"):
        bootstrap_custom_op_env()
        import vllm_ascend.vllm_ascend_C  # noqa: F401
    if not torch.ops._C_ascend.has_fused_swiglu_mlp():
        raise RuntimeError("fusion_ops_swiglu_mlp requires the A5 vLLM Ascend custom operator package")
    cores = torch.npu.get_device_properties(weight.device).cube_core_num
    if prefix.endswith(".gate_up_proj"):
        if weight.shape[0] % 32:
            return
        n, k = weight.shape[0] // 2, weight.shape[1]
        half = min(144, _ceil_div(n, 16 * cores) * 16)
        columns = _ceil_div(n, half)
        branches = torch.nn.functional.pad(weight.reshape(2, n, k), (0, 0, 0, columns * half - n))
        tiles = branches.reshape(2, columns, half, k).permute(1, 2, 0, 3).contiguous()
        tiles = tiles.reshape(columns, half * 2, k)
    else:
        out, n = weight.shape
        tile = min(256, _ceil_div(out, 16 * cores) * 16)
        columns = _ceil_div(out, tile)
        tiles = torch.nn.functional.pad(weight, (0, 0, 0, columns * tile - out)).reshape(columns, tile, n)
    layer.register_buffer("_packed_swiglu_mlp_weight", torch_npu.npu_format_cast(tiles, 29), persistent=False)


def is_swiglu_mlp_batch(x: torch.Tensor) -> bool:
    return x.ndim == 2 and 0 < x.shape[0] < TOKEN_LIMIT and x.dtype == torch.bfloat16


def packed_swiglu_gate_weight(mlp):
    if getattr(mlp, "expert_gate", None) is not None:
        return None
    down = getattr(mlp, "down_proj", None)
    if getattr(down, "_packed_swiglu_mlp_weight", None) is None:
        return None
    return getattr(getattr(mlp, "gate_up_proj", None), "_packed_swiglu_mlp_weight", None)


def _local_swiglu_mlp(
    x: torch.Tensor,
    gate: torch.Tensor,
    down: torch.Tensor,
    gate_packed: torch.Tensor,
    down_packed: torch.Tensor,
    down_prefetch_ratio: float,
) -> torch.Tensor:
    m = x.shape[0]
    if m == 0:
        return x.new_empty((0, down.shape[0]))
    # NZ tensors can have contiguous logical strides. The kernel reads row-major ND.
    input_format = torch_npu.get_npu_format(x)
    if not (is_swiglu_mlp_batch(x) and x.is_contiguous() and input_format == ACL_FORMAT_ND):
        from vllm_ascend.ops.mlp_weight_prefetch import prefetch_swiglu

        if input_format != ACL_FORMAT_ND:
            x = torch_npu.npu_format_cast(x, ACL_FORMAT_ND)
        projected = torch.nn.functional.linear(x, gate)
        hidden = (
            prefetch_swiglu(projected, down, down_prefetch_ratio)
            if down_prefetch_ratio > 0
            else (torch_npu.npu_swiglu(projected))
        )
        return torch.nn.functional.linear(hidden, down)

    cores = torch.npu.get_device_properties(x.device).cube_core_num
    return torch.ops._C_ascend.fused_swiglu_mlp(x, gate_packed, down_packed, down.shape[0], cores)


def _local_swiglu_mlp_fake(
    x: torch.Tensor,
    gate: torch.Tensor,
    down: torch.Tensor,
    gate_packed: torch.Tensor,
    down_packed: torch.Tensor,
    down_prefetch_ratio: float,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], down.shape[0]))


def maybe_fused_dense_mlp(mlp, x, down_prefetch_ratio=0.0):
    gate_packed = packed_swiglu_gate_weight(mlp)
    if gate_packed is None or x.ndim != 2:
        return None

    down = mlp.down_proj
    output = torch.ops.vllm.local_swiglu_mlp(
        x, mlp.gate_up_proj.weight, down.weight, gate_packed, down._packed_swiglu_mlp_weight, down_prefetch_ratio
    )
    if down.reduce_results and down.tp_size > 1:
        from vllm_ascend.ops.mlp_weight_prefetch import _all_reduce_prefetch_target

        target = _all_reduce_prefetch_target(down.prefix)
        if target is not None:
            return torch.ops.vllm.all_reduce_with_weight_prefetch(output, *target)
        return tensor_model_parallel_all_reduce(output)
    return output


direct_register_custom_op(
    op_name="local_swiglu_mlp",
    op_func=_local_swiglu_mlp,
    fake_impl=_local_swiglu_mlp_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
