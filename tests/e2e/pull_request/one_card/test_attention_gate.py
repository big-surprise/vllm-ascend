# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch

from vllm_ascend.ops import attention_gate  # noqa: F401 (registers ascend_sigmoid_mul)


@pytest.mark.parametrize("tokens", [1, 4, 33])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_attention_gate_matches_eager(tokens, dtype):
    x = torch.randn(tokens, 1536, device="npu", dtype=dtype)
    gate = torch.randn(tokens, 3072, device="npu", dtype=dtype)[:, ::2]
    actual = torch.ops.vllm.ascend_sigmoid_mul(x, gate)
    expected = x * torch.sigmoid(gate)
    torch.testing.assert_close(actual, expected)
