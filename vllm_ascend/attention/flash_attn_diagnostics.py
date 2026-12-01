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
"""Opt-in operand snapshots for the CANN ``flash_attn`` operators.

Debug aid for the flash_attn backend (``flash_attn_v1.py``): a record carries
the operands the operator is about to receive -- ``cu_seqlens_q``,
``cu_seqlens_kv``, ``seqused_q``, ``seqused_kv``, ``mask_mode``,
``max_seqlen_q``, ``max_seqlen_kv``, the layouts and the query / block-table /
paged-cache shapes -- so a disagreement can be read off a log line instead of
a kernel dump.

Two collection points, because they answer different questions:

* ``AscendFlashAttnMetadataBuilder.build`` is the per-step host entry. It runs
  for steps executed by ACL-graph replay as well, which is the only way to
  report decode at all: a replay re-executes the captured kernels and never
  re-enters the Python body of ``forward_impl``.
* ``AscendFlashAttnImpl.forward_impl`` reports the arguments as the operator's
  call site actually builds them, which is where a drifted local shows up.

What a positive budget reports is the **first decode step of every request
batch**, not the first N steps of the run. A run spends its opening steps on
profiling, warmup and capture, all of them prefill-shaped or dummy; counting
those would consume the budget before the first request is ever scheduled,
which is the failure this gate is shaped around. So a prefill step re-arms the
budget, a capture is skipped without spending it, and the decode step that
follows a request is the one that gets reported.

Cost model: reading NPU memory back to the host synchronises the stream. That
is illegal while a graph is being captured and ruinous for timing, so the gate
defaults to off, caps how many distinct step shapes it reports, and degrades to
shapes-only whenever a capture is in flight. Records for host-side (CPU)
tensors keep their values in every mode: reading those costs nothing.

Knobs, documented in ``vllm_ascend/envs.py``:
``VLLM_ASCEND_FLASH_ATTN_DEBUG`` (0 off, N > 0 the first N decode steps of
every request batch per layer, N < 0 every step), ``VLLM_ASCEND_FLASH_ATTN_DEBUG_LAYERS``,
``VLLM_ASCEND_FLASH_ATTN_DEBUG_MAX_VALUES`` and
``VLLM_ASCEND_FLASH_ATTN_DEBUG_FILE``.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Iterable
from functools import lru_cache
from typing import Any

import torch
from vllm.forward_context import is_forward_context_available
from vllm.logger import logger

from vllm_ascend import envs

TAG = "[FLASH_ATTN_DIAG]"

# One counter for the whole process: it makes a record's position in the log
# recoverable after a grep, and shows when two records came from the same step.
_index = 0
# Set when emitting raised, so a diagnostics bug can never take the model down
# more than once.
_broken = False
# (op, phase, layer_name) -> the step signatures already reported since the
# last re-arm. Keyed per layer so one layer's line cannot hide another's.
_seen: dict[tuple[str, str, str | None], set] = {}


@lru_cache(maxsize=1)
def _config() -> tuple[int, frozenset[int] | None, int, str | None]:
    """Resolve the knobs once: they are read on every layer of every step."""
    budget = envs.VLLM_ASCEND_FLASH_ATTN_DEBUG
    layers = _parse_selection(envs.VLLM_ASCEND_FLASH_ATTN_DEBUG_LAYERS, "VLLM_ASCEND_FLASH_ATTN_DEBUG_LAYERS")
    max_values = envs.VLLM_ASCEND_FLASH_ATTN_DEBUG_MAX_VALUES
    if max_values < 0:
        raise ValueError(f"VLLM_ASCEND_FLASH_ATTN_DEBUG_MAX_VALUES must be nonnegative, got {max_values}")
    return budget, layers, max_values, envs.VLLM_ASCEND_FLASH_ATTN_DEBUG_FILE or None


def _parse_selection(value: str, name: str) -> frozenset[int] | None:
    if value.strip().lower() == "all":
        return None
    try:
        selected = frozenset(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise ValueError(f"{name} must be 'all' or comma-separated integers") from error
    if not selected or min(selected) < 0:
        raise ValueError(f"{name} must contain nonnegative integers")
    return selected


@lru_cache(maxsize=256)
def _layer_indices(layer_name: str | None) -> frozenset[int]:
    """Every integer embedded in a layer name, e.g. ``model.layers.3.attn`` -> {3}."""
    if not layer_name:
        return frozenset()
    return frozenset(int(match) for match in re.findall(r"\d+", layer_name))


def enabled() -> bool:
    """Cheap gate for call sites, so a disabled run only pays the env lookup."""
    return not _broken and _config()[0] != 0


def _layer_selected(layer_name: str | None, layers: frozenset[int] | None) -> bool:
    if layers is None:
        return True
    return bool(layers & _layer_indices(layer_name))


def selected_layer(layer_names: Iterable[str | None]) -> str | None:
    """First of ``layer_names`` the filter accepts, or None when none is.

    A metadata builder serves a whole KV-cache group and reports one record
    for all of it, so it has to name a layer that passes
    ``VLLM_ASCEND_FLASH_ATTN_DEBUG_LAYERS``. Naming ``layer_names[0]``
    unconditionally would silently drop the record whenever that layer is not
    the selected one -- which is half of why a filtered run used to log
    nothing at all.
    """
    layers = _config()[1]
    for name in layer_names:
        if _layer_selected(name, layers):
            return name
    return None


def _capture_active() -> bool:
    """True while an ACL graph is being captured: no host read is legal then."""
    # ``_EXTRA_CTX`` is a proxy over the forward context: reading it outside a
    # forward pass raises instead of returning a default, and startup profiling
    # builds metadata exactly there. Ask whether the context exists first, the
    # same way lora_ops reads the flag.
    if is_forward_context_available():
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX

        if getattr(_EXTRA_CTX, "capturing", False):
            return True
    npu = getattr(torch, "npu", None)
    if npu is None:
        return False
    try:
        return bool(npu.is_current_stream_capturing())
    except Exception:
        return False


@lru_cache(maxsize=1)
def _identity() -> dict[str, Any]:
    identity: dict[str, Any] = {"pid": os.getpid(), "rank": None, "tp_rank": None}
    try:
        from vllm.distributed import get_tensor_model_parallel_rank

        identity["tp_rank"] = get_tensor_model_parallel_rank()
    except Exception:
        pass
    try:
        from vllm.distributed import get_world_group

        identity["rank"] = get_world_group().rank
    except Exception:
        pass
    if identity["rank"] is None:
        # Serving ranks set RANK; a single-process debug run falls back to 0.
        identity["rank"] = int(os.getenv("RANK", "0"))
    return identity


def _plain(value: Any) -> Any:
    """Convert to something ``json.dumps`` accepts without surprises."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, torch.Tensor):
        # Attributes never carry values: that is the tensors dict's job.
        return {"shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device)}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    return str(value)


def _values_allowed(capturing: bool, device_type: str) -> bool:
    """A host tensor is free to read even mid-capture; a device tensor is not.

    Reading one would sync the stream -- and inside a capture, abort it.
    """
    return not capturing or device_type == "cpu"


def _serialize(value: Any, max_values: int, capturing: bool) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, torch.Tensor):
        record: dict[str, Any] = {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "device": str(value.device),
        }
        if max_values and _values_allowed(capturing, value.device.type):
            flat = value.detach().reshape(-1)
            record["values"] = flat[:max_values].cpu().tolist()
            if flat.numel() > max_values:
                record["values_truncated_from"] = flat.numel()
        return record
    if isinstance(value, (list, tuple)):
        items = [_plain(item) for item in value[:max_values]] if max_values else []
        return {"values": items, "len": len(value)}
    return str(value)


def _emit(payload: dict[str, Any]) -> None:
    line = json.dumps(payload, allow_nan=False, default=str)
    logger.info("%s %s", TAG, line)
    path = _config()[3]
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def log_operator(
    op: str,
    *,
    phase: str,
    stage: str | None = None,
    tensors: dict[str, Any] | None = None,
    attributes: dict[str, Any] | None = None,
    layer_name: str | None = None,
    signature: tuple = (),
    decoding: bool | None = None,
) -> None:
    """Report one set of operator operands.

    ``phase`` names the collection point (``step`` or ``operator``) and
    ``signature`` the step shape it belongs to.

    ``decoding`` says whether the step is a pure decode, and drives the gate
    when a positive budget is set:

    * ``False`` marks a step that still carries prefill work. It opens a
      request batch, so it re-arms the budget and stays quiet itself: the
      thing worth reporting is the decode that follows.
    * ``True`` marks a decode step. While a graph is being captured it is
      skipped without spending budget, because a capture runs the body on
      dummy operands and would otherwise be the only thing ever reported.
    * ``None`` leaves the record ungated, for call sites that have no such
      notion.
    """
    global _broken, _index

    if _broken:
        return
    budget, layers, max_values, _ = _config()
    if budget == 0 or not _layer_selected(layer_name, layers):
        return
    key = (op, phase, layer_name)
    if decoding is False:
        # A new request batch starts here. Drop what the previous batch spent
        # so the decode line is not hidden behind a shape it already used --
        # decode repeats one shape for thousands of steps, so "already
        # reported" says nothing about whether this request was seen.
        _seen.pop(key, None)
        if budget > 0:
            return
    try:
        capturing = _capture_active()
        if budget > 0:
            if decoding and capturing:
                # Capture executes the body with dummy operands; spending the
                # budget here would leave the first real request silent.
                return
            reported = _seen.setdefault(key, set())
            step_key = (stage, signature)
            if step_key in reported:
                return
            if len(reported) >= budget:
                return
            reported.add(step_key)
        _index += 1
        _emit(
            {
                **_identity(),
                "phase": phase,
                "op": op,
                "stage": stage,
                "layer_name": layer_name,
                "capturing": capturing,
                "decoding": decoding,
                # Profiles and warmups build metadata outside a forward pass;
                # their steps are not inference and should be easy to tell
                # apart when reading the log.
                "in_forward_context": is_forward_context_available(),
                "call_index": _index,
                "monotonic_ns": time.monotonic_ns(),
                "attributes": {key: _plain(value) for key, value in (attributes or {}).items()},
                "tensors": {key: _serialize(value, max_values, capturing) for key, value in (tensors or {}).items()},
            }
        )
    except Exception:
        _broken = True
        logger.warning("%s disabled after an internal error", TAG, exc_info=True)


def reset() -> None:
    """Drop memoised configuration and counters (tests, or re-arming a run)."""
    global _broken, _index

    _broken = False
    _index = 0
    _seen.clear()
    _config.cache_clear()
    _identity.cache_clear()
    _layer_indices.cache_clear()
