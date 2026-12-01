#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
"""Unit tests for the flash_attn operand diagnostics.

Deliberately plain ``unittest``: the module under test must stay importable
and testable without an NPU, which is the property that keeps the debug aid
from being the thing that breaks a run.
"""

import os
import sys
import types
import unittest
from unittest import mock

import torch

from vllm_ascend.attention import flash_attn_diagnostics


class TestFlashAttnDiagnostics(unittest.TestCase):
    def setUp(self):
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        for name in (
            "VLLM_ASCEND_FLASH_ATTN_DEBUG",
            "VLLM_ASCEND_FLASH_ATTN_DEBUG_LAYERS",
            "VLLM_ASCEND_FLASH_ATTN_DEBUG_MAX_VALUES",
            "VLLM_ASCEND_FLASH_ATTN_DEBUG_FILE",
        ):
            os.environ.pop(name, None)
        flash_attn_diagnostics.reset()
        self._real_capture_active = flash_attn_diagnostics._capture_active
        self._capture = mock.patch.object(flash_attn_diagnostics, "_capture_active", return_value=False)
        self._capture.start()
        self.records = []
        self._emit = mock.patch.object(
            flash_attn_diagnostics, "_emit", side_effect=lambda payload: self.records.append(payload)
        )
        self._emit.start()

    def tearDown(self):
        self._emit.stop()
        self._capture.stop()
        self._env.stop()
        flash_attn_diagnostics.reset()

    def _arm(self, **env):
        os.environ.update({key: str(value) for key, value in env.items()})
        flash_attn_diagnostics.reset()

    def _log(self, **overrides):
        kwargs = {
            "phase": "operator",
            "stage": "inline",
            "tensors": {"cu_seqlens_q": torch.tensor([0, 1, 2], dtype=torch.int32)},
            "attributes": {"mask_mode": 0, "max_seqlen_q": 1},
            "layer_name": "model.layers.3.self_attn.attn",
            "signature": (1, 2),
        }
        kwargs.update(overrides)
        flash_attn_diagnostics.log_operator("flash_attn", **kwargs)

    def test_disabled_by_default(self):
        self.assertFalse(flash_attn_diagnostics.enabled())
        self._log()
        self.assertEqual(self.records, [])

    def test_record_carries_operand_values(self):
        self._arm(VLLM_ASCEND_FLASH_ATTN_DEBUG=1)
        self._log()

        self.assertEqual(len(self.records), 1)
        record = self.records[0]
        self.assertEqual(record["op"], "flash_attn")
        self.assertEqual(record["phase"], "operator")
        self.assertEqual(record["layer_name"], "model.layers.3.self_attn.attn")
        self.assertFalse(record["capturing"])
        self.assertEqual(record["attributes"], {"mask_mode": 0, "max_seqlen_q": 1})
        seqlens = record["tensors"]["cu_seqlens_q"]
        self.assertEqual(seqlens["shape"], [3])
        self.assertEqual(seqlens["dtype"], "torch.int32")
        self.assertEqual(seqlens["values"], [0, 1, 2])

    def test_absent_operands_are_recorded_as_none(self):
        self._arm(VLLM_ASCEND_FLASH_ATTN_DEBUG=1)
        self._log(tensors={"cu_seqlens_kv": None, "seqused_q": None})

        self.assertEqual(self.records[0]["tensors"], {"cu_seqlens_kv": None, "seqused_q": None})

    def test_values_truncate_to_the_cap(self):
        self._arm(VLLM_ASCEND_FLASH_ATTN_DEBUG=1, VLLM_ASCEND_FLASH_ATTN_DEBUG_MAX_VALUES=2)
        self._log()

        seqlens = self.records[0]["tensors"]["cu_seqlens_q"]
        self.assertEqual(seqlens["values"], [0, 1])
        self.assertEqual(seqlens["values_truncated_from"], 3)

    def test_zero_cap_keeps_shapes_only(self):
        self._arm(VLLM_ASCEND_FLASH_ATTN_DEBUG=1, VLLM_ASCEND_FLASH_ATTN_DEBUG_MAX_VALUES=0)
        self._log()

        seqlens = self.records[0]["tensors"]["cu_seqlens_q"]
        self.assertEqual(seqlens["shape"], [3])
        self.assertNotIn("values", seqlens)

    def test_device_values_withheld_while_capturing(self):
        # The rule that keeps a capture from being aborted by a host read.
        self.assertFalse(flash_attn_diagnostics._values_allowed(capturing=True, device_type="npu"))
        self.assertTrue(flash_attn_diagnostics._values_allowed(capturing=True, device_type="cpu"))
        self.assertTrue(flash_attn_diagnostics._values_allowed(capturing=False, device_type="npu"))

    def test_host_tensors_keep_values_while_capturing(self):
        # The metadata builder reads only CPU tensors, so a captured step still
        # reports the lengths it planned with.
        self._arm(VLLM_ASCEND_FLASH_ATTN_DEBUG=1)
        with mock.patch.object(flash_attn_diagnostics, "_capture_active", return_value=True):
            self._log()

        self.assertTrue(self.records[0]["capturing"])
        self.assertEqual(self.records[0]["tensors"]["cu_seqlens_q"]["values"], [0, 1, 2])

    def test_absent_forward_context_reads_as_not_capturing(self):
        # Startup profiling builds metadata outside a forward pass, where the
        # proxy over the forward context raises rather than answering.
        with (
            mock.patch.object(flash_attn_diagnostics, "_capture_active", self._real_capture_active),
            mock.patch.object(flash_attn_diagnostics, "is_forward_context_available", return_value=False),
        ):
            self.assertFalse(flash_attn_diagnostics._capture_active())

    def test_forward_context_capturing_flag_is_honoured(self):
        context = types.ModuleType("vllm_ascend.ascend_forward_context")
        context._EXTRA_CTX = types.SimpleNamespace(capturing=True)
        with (
            mock.patch.object(flash_attn_diagnostics, "_capture_active", self._real_capture_active),
            mock.patch.object(flash_attn_diagnostics, "is_forward_context_available", return_value=True),
            mock.patch.dict(sys.modules, {"vllm_ascend.ascend_forward_context": context}),
        ):
            self.assertTrue(flash_attn_diagnostics._capture_active())

    def test_absent_forward_context_keeps_diagnostics_alive(self):
        # Regression: this raised from the proxy, and the blanket handler then
        # switched the diagnostics off for the rest of the run.
        self._arm(VLLM_ASCEND_FLASH_ATTN_DEBUG=1)
        with (
            mock.patch.object(flash_attn_diagnostics, "_capture_active", self._real_capture_active),
            mock.patch.object(flash_attn_diagnostics, "is_forward_context_available", return_value=False),
        ):
            self._log()

        self.assertEqual(len(self.records), 1)
        self.assertTrue(flash_attn_diagnostics.enabled())

    def test_record_reports_whether_a_forward_context_was_set(self):
        self._arm(VLLM_ASCEND_FLASH_ATTN_DEBUG=-1)
        for available in (False, True):
            with mock.patch.object(flash_attn_diagnostics, "is_forward_context_available", return_value=available):
                self._log(signature=(available,))

        self.assertEqual([record["in_forward_context"] for record in self.records], [False, True])

    def test_budget_spends_one_slot_per_distinct_step_shape(self):
        self._arm(VLLM_ASCEND_FLASH_ATTN_DEBUG=2)
        self._log(signature=(1, 2))
        self._log(signature=(16, 2))
        self._log(signature=(32, 2))

        # Two shapes fit the budget; the third stays hidden.
        self.assertEqual(len(self.records), 2)

    def test_repeated_step_shape_is_not_reported_per_step(self):
        self._arm(VLLM_ASCEND_FLASH_ATTN_DEBUG=1)
        for _ in range(5):
            self._log(signature=(1, 2))

        # Decode repeats one shape for thousands of steps; one line is enough
        # and the remaining budget stays available for a different shape.
        self.assertEqual(len(self.records), 1)

    def test_negative_budget_reports_every_step(self):
        self._arm(VLLM_ASCEND_FLASH_ATTN_DEBUG=-1)
        for _ in range(5):
            self._log(signature=(1, 2))

        self.assertEqual(len(self.records), 5)

    def test_positive_budget_stays_quiet_through_prefill(self):
        # Profiling and warmup are prefill-shaped; counting them is what left
        # a real request with nothing to print.
        self._arm(VLLM_ASCEND_FLASH_ATTN_DEBUG=1)
        self._log(phase="step", decoding=False, signature=("prefill", 512, 512, 512, 1))
        self._log(phase="step", decoding=False, signature=("prefill", 512, 1024, 512, 1))

        self.assertEqual(self.records, [])

    def test_decode_after_prefill_is_reported_once_per_batch(self):
        self._arm(VLLM_ASCEND_FLASH_ATTN_DEBUG=1)
        self._log(phase="step", decoding=False, signature=("prefill", 1, 32, 32, 1))
        self._log(phase="step", decoding=True, signature=("decode", 1, 1, 1, 0))
        self._log(phase="step", decoding=True, signature=("decode", 1, 1, 1, 0))

        # One line for the batch, not one per decode step.
        self.assertEqual([record["decoding"] for record in self.records], [True])

    def test_next_request_gets_its_own_decode_record(self):
        # The second batch repeats the first one's shape, so a signature-only
        # budget would treat it as already reported and stay silent.
        self._arm(VLLM_ASCEND_FLASH_ATTN_DEBUG=1)
        for _ in range(2):
            self._log(phase="step", decoding=False, signature=("prefill", 1, 32, 32, 1))
            self._log(phase="step", decoding=True, signature=("decode", 1, 1, 1, 0))

        self.assertEqual(len(self.records), 2)

    def test_capture_does_not_spend_the_decode_budget(self):
        # Capture runs the body on dummy operands; reporting it would leave
        # the first real request invisible.
        self._arm(VLLM_ASCEND_FLASH_ATTN_DEBUG=1)
        with mock.patch.object(flash_attn_diagnostics, "_capture_active", return_value=True):
            self._log(phase="step", decoding=True, signature=("decode", 1, 1, 1, 0))

        self.assertEqual(self.records, [])

        self._log(phase="step", decoding=True, signature=("decode", 1, 1, 1, 0))
        self.assertEqual(len(self.records), 1)
        self.assertFalse(self.records[0]["capturing"])

    def test_unfiltered_call_sites_keep_reporting(self):
        # phase="operator" has no decode notion to gate on and must still
        # report, including while a graph is being captured.
        self._arm(VLLM_ASCEND_FLASH_ATTN_DEBUG=1)
        with mock.patch.object(flash_attn_diagnostics, "_capture_active", return_value=True):
            self._log(phase="operator")

        self.assertEqual(len(self.records), 1)
        self.assertIsNone(self.records[0]["decoding"])

    def test_selected_layer_answers_with_a_layer_the_filter_accepts(self):
        self._arm(VLLM_ASCEND_FLASH_ATTN_DEBUG=1, VLLM_ASCEND_FLASH_ATTN_DEBUG_LAYERS="3,7")
        names = [f"model.layers.{index}.self_attn.attn" for index in (0, 1, 3, 7)]

        self.assertEqual(flash_attn_diagnostics.selected_layer(names), names[2])
        self.assertIsNone(flash_attn_diagnostics.selected_layer(names[:2]))

    def test_unfiltered_selection_answers_with_the_first_layer(self):
        self._arm(VLLM_ASCEND_FLASH_ATTN_DEBUG=1)

        self.assertEqual(flash_attn_diagnostics.selected_layer(["a.0", "a.1"]), "a.0")
        self.assertIsNone(flash_attn_diagnostics.selected_layer([]))

    def test_layer_filter_matches_embedded_indices(self):
        self._arm(VLLM_ASCEND_FLASH_ATTN_DEBUG=1, VLLM_ASCEND_FLASH_ATTN_DEBUG_LAYERS="3,7")
        self._log(layer_name="model.layers.3.self_attn.attn")
        self._log(layer_name="model.layers.5.self_attn.attn")
        self._log(layer_name="model.layers.7.self_attn.attn")

        self.assertEqual([record["layer_name"] for record in self.records], [
            "model.layers.3.self_attn.attn",
            "model.layers.7.self_attn.attn",
        ])

    def test_invalid_layer_selection_raises(self):
        self._arm(VLLM_ASCEND_FLASH_ATTN_DEBUG=1, VLLM_ASCEND_FLASH_ATTN_DEBUG_LAYERS="3,x")
        with self.assertRaises(ValueError):
            flash_attn_diagnostics.enabled()

    def test_emit_failure_disables_diagnostics_instead_of_the_run(self):
        self._arm(VLLM_ASCEND_FLASH_ATTN_DEBUG=1)
        self._emit.stop()
        self._emit = mock.patch.object(flash_attn_diagnostics, "_emit", side_effect=RuntimeError("boom"))
        self._emit.start()

        self._log()
        self.assertFalse(flash_attn_diagnostics.enabled())
        self._log()

    def test_phases_budget_independently(self):
        self._arm(VLLM_ASCEND_FLASH_ATTN_DEBUG=1)
        self._log(phase="step", signature=(1, 2))
        self._log(phase="operator", signature=(1, 2))

        self.assertEqual([record["phase"] for record in self.records], ["step", "operator"])


if __name__ == "__main__":
    unittest.main()
