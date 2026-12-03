# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm_ascend.ascend_config import AscendFusionConfig

from vllm_ascend.ops import swiglu_mlp


def test_fusion_defaults_to_disabled():
    assert AscendFusionConfig().fusion_ops_swiglu_mlp is False


@pytest.mark.parametrize(
    "tokens, fmt, launches", [(0, 2, 0), (1, 2, 1), (63, 2, 1), (64, 2, 0), (65, 2, 0), (16, 29, 0)]
)
def test_native_launch_is_limited_to_small_batches(monkeypatch, tokens, fmt, launches):
    monkeypatch.setattr(swiglu_mlp.torch_npu, "get_npu_format", lambda x: fmt, raising=False)
    monkeypatch.setattr(swiglu_mlp.torch_npu, "npu_format_cast", lambda x, layout: x)
    launch = Mock(side_effect=lambda x, gate, down, out, cores: x.new_empty((x.shape[0], out)))
    monkeypatch.setattr(torch.ops._C_ascend, "fused_swiglu_mlp", launch, raising=False)
    monkeypatch.setattr(torch.npu, "get_device_properties", lambda _: SimpleNamespace(cube_core_num=32))
    monkeypatch.setattr(swiglu_mlp.torch_npu, "npu_swiglu", lambda x: torch.nn.functional.silu(x[:, :16]) * x[:, 16:])

    x = torch.ones((tokens, 16), dtype=torch.bfloat16)
    gate = torch.ones((32, 16), dtype=x.dtype)
    down = torch.ones((16, 16), dtype=x.dtype)
    result = swiglu_mlp._local_swiglu_mlp(x, gate, down, gate.view(1, 32, 16), down.view(1, 16, 16), 0.0)

    assert result.shape == (tokens, 16)
    assert launch.call_count == launches


@pytest.mark.parametrize("suffix", ["gate_up_proj", "down_proj"])
def test_dense_sp_skips_packing(monkeypatch, suffix):
    config = SimpleNamespace(
        lora_config=None, model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen3_5_text"))
    )
    monkeypatch.setattr(swiglu_mlp, "get_current_vllm_config", lambda: config)
    fusion = AscendFusionConfig(fusion_ops_swiglu_mlp=True)
    monkeypatch.setattr(swiglu_mlp, "get_ascend_config", lambda: SimpleNamespace(ascend_fusion_config=fusion))
    monkeypatch.setattr(swiglu_mlp, "is_950", lambda: True)
    monkeypatch.setattr(swiglu_mlp.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(swiglu_mlp, "enable_dense_sp", lambda cfg: cfg is config)
    layer = torch.nn.Module()
    layer.prefix = "model.layers.0.mlp." + suffix
    swiglu_mlp.prepare_swiglu_mlp_weight(layer)
    assert "_packed_swiglu_mlp_weight" not in layer._buffers
