#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""Routing unit tests for the out-of-place all-reduce size gate.

The gate is pure arithmetic over ``numel * element_size``, so it is tested on
CPU tensors with the NPU-format probe patched out. No collective is issued.
"""

from unittest.mock import patch

import torch

import vllm_ascend.distributed.device_communicators.hccl_outplace_ar as oop_mod
from tests.ut.base import TestBase
from vllm_ascend.distributed.device_communicators.hccl_outplace_ar import (
    HcclOutOfPlaceAllReduce,
    format_bytes,
)

MIB = 1024 * 1024

# Measured per-all-reduce payloads for Qwen3.5-27B BF16 TP4, as reported by
# the fast path itself in the profile of the switched-on run.
KIB = 1024
DECODE_BYTES_PER_TOKEN = 20 * KIB  # decode: 20 KiB x batch, linear in batch
MAX_CAPTURED_BATCH = 32  # largest entry of cudagraph_capture_sizes
PREFILL_2210_TOKENS = 2210 * 10 * KIB  # 21.58 MiB: single-request prefill
PREFILL_7736_TOKENS = 7736 * 10 * KIB  # 75.54 MiB: bulk prefill chunk


def _decode(batch):
    return _tensor(batch * DECODE_BYTES_PER_TOKEN)


def _make(max_bytes):
    """Fast-path object wired to fakes: no HCCL, no stream, CPU device."""
    return HcclOutOfPlaceAllReduce(
        hccl_lib=object(),  # never used: all_reduce is not called here
        comm_handle=1,
        coll_stream=None,
        device=torch.device("cpu"),
        max_bytes=max_bytes,
    )


def _tensor(num_bytes):
    # bf16 == 2 bytes/element, so numel = bytes // 2.
    return torch.empty(num_bytes // 2, dtype=torch.bfloat16)


class TestSizeGate(TestBase):
    def setUp(self):
        super().setUp()
        self._fmt = patch.object(oop_mod, "_tensor_in_base_format", return_value=True)
        self._fmt.start()
        self.addCleanup(self._fmt.stop)

    def test_decode_payloads_are_routed(self):
        # B=1, 8 are measured; B=32 is the largest captured graph and the
        # closest a decode all-reduce gets to the default ceiling.
        oop = _make(MIB)
        for batch in (1, 7, 8, MAX_CAPTURED_BATCH):
            with self.subTest(batch=batch):
                self.assertTrue(oop.should_use(_decode(batch)))

    def test_budget_below_largest_decode_batch_gives_the_win_back(self):
        # The ceiling is coupled to max tokens per decode step: a budget that
        # does not clear the largest captured batch leaves those graphs on the
        # in-place path. Not wrong, but the decode saving is lost there.
        oop = _make(MIB // 2)
        self.assertTrue(oop.should_use(_decode(8)))
        self.assertFalse(oop.should_use(_decode(MAX_CAPTURED_BATCH)))

    def test_prefill_payloads_fall_back(self):
        oop = _make(MIB)
        self.assertFalse(oop.should_use(_tensor(PREFILL_2210_TOKENS)))
        self.assertFalse(oop.should_use(_tensor(PREFILL_7736_TOKENS)))

    def test_default_ceiling_clears_both_phases(self):
        # Guards the default while capture sizes or chunking change.
        self.assertGreater(MIB, MAX_CAPTURED_BATCH * DECODE_BYTES_PER_TOKEN)
        self.assertLess(MIB, PREFILL_2210_TOKENS)

    def test_ceiling_is_inclusive(self):
        oop = _make(MIB)
        exact = torch.empty(MIB // 2, dtype=torch.bfloat16)  # exactly 1 MiB
        self.assertTrue(oop.should_use(exact))
        over = torch.empty(MIB // 2 + 1, dtype=torch.bfloat16)
        self.assertFalse(oop.should_use(over))

    def test_zero_budget_routes_nothing(self):
        oop = _make(0)
        self.assertFalse(oop.should_use(_decode(1)))
        self.assertFalse(oop.should_use(torch.empty(0, dtype=torch.bfloat16)))

    def test_no_ceiling_routes_everything(self):
        # max_bytes=None reproduces the historical global switch, for A/B.
        oop = _make(None)
        self.assertTrue(oop.should_use(_tensor(PREFILL_7736_TOKENS)))

    def test_ineligible_dtype_never_routes(self):
        oop = _make(None)
        int_tensor = torch.empty(8, dtype=torch.int32)
        self.assertFalse(oop.accepts(int_tensor))
        self.assertFalse(oop.should_use(int_tensor))


class TestTelemetry(TestBase):
    def setUp(self):
        super().setUp()
        self._fmt = patch.object(oop_mod, "_tensor_in_base_format", return_value=True)
        self._fmt.start()
        self.addCleanup(self._fmt.stop)

    def test_counts_split_by_branch(self):
        oop = _make(MIB)
        for _ in range(3):
            oop.should_use(_decode(1))
        for _ in range(2):
            oop.should_use(_tensor(PREFILL_2210_TOKENS))

        self.assertEqual(oop._routed_calls, 3)
        self.assertEqual(oop._fallback_calls, 2)

        summary = oop.summary()
        self.assertIn("out-of-place 3 calls", summary)
        self.assertIn("in-place 2 calls", summary)
        self.assertIn("max_bytes=1.00 MiB", summary)

    def test_summary_is_empty_before_any_call(self):
        self.assertEqual(_make(MIB).summary(), "")

    def test_larger_bucket_reported_separately(self):
        oop = _make(MIB)
        oop.should_use(_decode(1))
        oop.should_use(_decode(8))
        # 20 KiB -> [16 KiB, 32 KiB) bucket, 160 KiB -> [128 KiB, 256 KiB).
        self.assertEqual(sorted(oop._routed_buckets), [14, 17])


class TestAllReduceGuard(TestBase):
    def test_oversized_tensor_rejected_before_any_hccl_call(self):
        oop = _make(MIB)
        with self.assertRaises(RuntimeError):
            oop.all_reduce(_tensor(PREFILL_7736_TOKENS))

    def test_shutdown_object_rejects(self):
        oop = _make(MIB)
        oop._comm = None
        with self.assertRaises(RuntimeError):
            oop.all_reduce(_decode(1))


class TestFormatBytes(TestBase):
    def test_units(self):
        self.assertEqual(format_bytes(None), "unlimited")
        self.assertEqual(format_bytes(512), "0.5 KiB")
        self.assertEqual(format_bytes(MIB), "1.00 MiB")
        self.assertEqual(format_bytes(32 * MIB), "32.00 MiB")
        self.assertEqual(format_bytes(2 * MIB * MIB), "2.00 GiB")


class _FakeConfig:
    def __init__(self, enabled, max_mb):
        self.allreduce_outplace = enabled
        self.allreduce_outplace_max_mb = max_mb


class TestConfigSettings(TestBase):
    """``--additional-config`` is the only configuration surface."""

    def _resolve(self, cfg):
        from vllm_ascend.distributed.device_communicators import npu_communicator as nc

        with patch("vllm_ascend.ascend_config.get_ascend_config", return_value=cfg):
            return nc._outplace_ar_settings()

    def test_disabled_by_default(self):
        self.assertEqual(self._resolve(_FakeConfig(False, 1.0)), (False, MIB))

    def test_ceiling_applies_even_when_switched_off(self):
        # The pair is resolved together; the caller decides what to build.
        self.assertEqual(self._resolve(_FakeConfig(False, -1.0)), (False, None))

    def test_enabled_with_default_budget(self):
        self.assertEqual(self._resolve(_FakeConfig(True, 1.0)), (True, MIB))

    def test_custom_budget_in_mib(self):
        self.assertEqual(self._resolve(_FakeConfig(True, 2.5)), (True, int(2.5 * MIB)))

    def test_zero_budget_stays_zero(self):
        self.assertEqual(self._resolve(_FakeConfig(True, 0.0)), (True, 0))

    def test_negative_budget_means_no_ceiling(self):
        self.assertEqual(self._resolve(_FakeConfig(True, -1.0)), (True, None))

    def test_unreadable_config_means_off(self):
        from vllm_ascend.distributed.device_communicators import npu_communicator as nc

        with patch("vllm_ascend.ascend_config.get_ascend_config", side_effect=RuntimeError("not ready")):
            self.assertEqual(nc._outplace_ar_settings(), (False, 0))
