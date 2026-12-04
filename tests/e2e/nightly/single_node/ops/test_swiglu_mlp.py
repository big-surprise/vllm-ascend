# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch
import torch_npu
from vllm_ascend.device.device_config import is_950
from vllm_ascend.utils import bootstrap_custom_op_env

from vllm_ascend.ops import swiglu_mlp


@pytest.mark.parametrize(
    "k, n, tokens, fmt",
    [
        (256, 128, 1, 2),
        (256, 128, 16, 2),
        (256, 128, 16, 29),
        (256, 128, 63, 2),
        (256, 128, 64, 2),
        (5120, 4352, 16, 2),
        (5120, 4352, 16, 29),
    ],
)
@torch.no_grad()
def test_swiglu_mlp_input_layout(monkeypatch, k, n, tokens, fmt):
    if not is_950():
        pytest.skip("Requires Ascend 950")
    bootstrap_custom_op_env()
    import vllm_ascend.vllm_ascend_C  # noqa: F401

    assert torch.ops._C_ascend.has_fused_swiglu_mlp(), "Missing A5 ACLNN SwiGLU package"

    config = SimpleNamespace(
        lora_config=None,
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen3_5_text")),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    monkeypatch.setattr(swiglu_mlp, "get_current_vllm_config", lambda: config)
    fusion = SimpleNamespace(fusion_ops_swiglu_mlp=True)
    monkeypatch.setattr(swiglu_mlp, "get_ascend_config", lambda: SimpleNamespace(ascend_fusion_config=fusion))
    torch.manual_seed(13)
    gate, down = torch.nn.Linear(k, 2 * n, bias=False), torch.nn.Linear(n, k, bias=False)
    for layer, name in ((gate, "gate_up_proj"), (down, "down_proj")):
        layer.to(device="npu", dtype=torch.bfloat16)
        layer.prefix = "model.layers.0.mlp." + name
        layer.custom_op = None
        swiglu_mlp.prepare_swiglu_mlp_weight(layer)

    x = torch.randn(tokens, k, dtype=torch.bfloat16, device="npu")
    expected = down(torch_npu.npu_swiglu(gate(x)))
    arg = torch_npu.npu_format_cast(x, fmt)
    gp, dp = gate._packed_swiglu_mlp_weight, down._packed_swiglu_mlp_weight
    result = torch.ops.vllm.local_swiglu_mlp(arg, gate.weight, down.weight, gp, dp, 0.0)
    torch.testing.assert_close(result, expected, atol=0.015, rtol=0.02)
    if tokens == 1 and fmt == 2:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured = torch.ops.vllm.local_swiglu_mlp(arg, gate.weight, down.weight, gp, dp, 0.0)
        arg.copy_(torch.randn_like(arg))
        graph.replay()
        torch.testing.assert_close(captured, down(torch_npu.npu_swiglu(gate(arg))), atol=0.015, rtol=0.02)
    if fmt == 29:
        assert arg.is_contiguous()
        with pytest.raises(RuntimeError, match="ND input storage"):
            torch.ops._C_ascend.fused_swiglu_mlp(
                arg, gp, dp, k, torch.npu.get_device_properties(arg.device).cube_core_num
            )
