#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
#

"""Direct NPU all-reduce on top of an existing process group.

Why this exists
---------------
``DeviceCommunicatorBase.all_reduce`` calls ``torch.distributed.all_reduce``
which reduces *in place* and returns the input tensor. Nothing notices in
eager mode, but two call sites care about the difference:

1. **NPU graph capture.** Inside a captured region the producer's output
   buffer is a *static* input of the graph. An in-place reduction rewrites
   that buffer on every replay, so the second replay starts from values that
   were already reduced instead of freshly computed ones. An out-of-place
   reduction (fresh receive buffer per call) keeps the producer's buffer
   read-only for the collective.
2. **Host-side dispatch cost.** For latency-bound messages (small hidden
   size, many layers), the ``torch.distributed`` dispatch layer around the
   collective is a measurable share of the per-call overhead. Issuing
   ``HcclAllReduce`` directly removes that layer.

Design
------
The process group (``ProcessGroupHCCL``) owns both the HCCL communicator and
its dedicated collective stream. This module *borrows* both through the
backend's Python accessors and never creates a second communicator (unlike
``pyhccl.PyHcclCommunicator``, which runs ``HcclCommInitRootInfo`` for weight
transfer). Staying in the same HCCL context keeps collective ordering
consistent with every other collective issued by the group, at zero extra
device memory and zero extra init handshake.

Size gating
-----------
The dispatch-cost win is real but it does **not** scale with the message: it
is a fixed host-side saving per call, while a large collective spends its time
on the wire. Measured on Qwen3.5-27B BF16 TP4 (A5, hidden 5120), the fast
path is a net win only for latency-bound traffic:

* decode -- 20 KiB x batch per all-reduce (0.02 MiB at B=1, 0.16 MiB at
  B=8, 0.63 MiB at B=32): **-5.5%** step time, P90 steadier.
* bulk prefill -- 21.6 MiB / 75.5 MiB per all-reduce: **+224%**, with
  269-343 ms AICPU stalls.

So the fast path is gated on the payload size *per call*
(:meth:`HcclOutOfPlaceAllReduce.should_use`): at or below ``max_bytes``
(default 1 MiB: 1.6x above the largest captured decode batch, 21x below the
smallest prefill chunk seen) the call is routed out of place; above it the
call falls back to ``torch.distributed.all_reduce``. One process serves both
phases, so this is the only way to keep the decode win without the prefill
regression. The budget must stay above ``20 KiB x tokens-per-decode-step``:
raising the captured batch sizes, or enabling multi-token decoding, moves
decode across the ceiling and silently gives the win back.

Why size is a *consistent* gate (and rank-local state is not)
-------------------------------------------------------------
A model all-reduce reduces identically shaped activations on every rank: an
all-reduce is only well-formed when the count is the same everywhere, so
``numel * element_size`` is the same integer on all ranks for a given call
and every rank takes the same branch in the same order. Rank-local state --
the NPU format, the device index, an allocation address, a stream id -- does
not have that property: the ranks would run different code paths (different
buffers, stream waits and event ordering) against the same collective. The
two branches are both ``HcclAllReduce`` on one communicator, so that is not
expected to hang, but it is not a property to build on either. Size keeps the
question from arising; :meth:`accepts` keeps its hardware checks only to
fall back safely on tensors the fast path cannot handle.

The decision is also replay-stable inside a captured graph: capture freezes
the shapes, so every replay of a given graph takes the same branch. Note the
consequence for :meth:`summary`: a captured call is counted once, at capture,
not once per replay.

Prefetch event sharing
----------------------
When ``share_allreduce_prefetch_event`` is set, :meth:`all_reduce` may be
called with a ``before_wait`` callback: the producer event is recorded once
and shared by the collective and prefetch streams instead of each stream
waiting on the producer separately. The receive buffer can stay in place
(``inplace=True``) for callers that only need the ordering, in which case the
payload ceiling is enforced by the caller with :meth:`within_size_budget`.

Safety nets
-----------
* Construction is best-effort: :meth:`HcclOutOfPlaceAllReduce.build` returns
  ``None`` on any failure (older torch_npu without the accessors, HCCL
  library missing, ...), so opting in can never break start-up.
* Eligibility is checked per call (:meth:`accepts` for hardware eligibility,
  :meth:`should_use` for the full decision): only contiguous FP16/BF16/FP32
  tensors in a base ACL format (ND/NCHW) *and* within the size budget take
  the fast path; everything else transparently falls back to the default
  in-place path and is accounted for in :meth:`summary`.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
import torch_npu
from vllm.logger import logger

from vllm_ascend.distributed.device_communicators.pyhccl_wrapper import (
    HCCLLibrary,
    aclrtStream_t,
    buffer_type,
    hcclComm_t,
    hcclDataTypeEnum,
    hcclRedOpTypeEnum,
)

# Model all-reduce is always a SUM over floating-point activations.
_FAST_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

# ACL base formats without physical padding: NCHW(0) and ND(2). Internal
# formats such as NZ(29) pad each row, so the logical ``numel`` no longer
# matches the physical element count HCCL would move.
_BASE_FORMAT_IDS = frozenset({0, 2})

_MIB = 1024 * 1024


def _payload_bytes(tensor: torch.Tensor) -> int:
    """Routing key: logical bytes of ``tensor`` (``numel * element_size``).

    Evaluated before the format probe, because the probe costs a host call
    into torch_npu and this multiply does not. For a contiguous base-format
    tensor -- the only kind ever routed -- the physical element count equals
    ``numel()``, so this is exactly the message size HCCL moves. For NZ/
    Fractal or non-contiguous inputs it would be off (NZ pads each row to 16
    elements), but those are rejected right after the size gate, so the value
    can only ever decide routing, never a transfer.
    """
    return tensor.numel() * tensor.element_size()


def format_bytes(num: int | None) -> str:
    """Human-readable byte count for logs (binary units)."""
    if num is None:
        return "unlimited"
    if num < _MIB:
        return f"{num / 1024:.1f} KiB"
    if num < _MIB * _MIB:
        return f"{num / _MIB:.2f} MiB"
    return f"{num / (_MIB * _MIB):.2f} GiB"


def _normalize_device(device: Any) -> torch.device:
    """Accept both ``torch.device`` and the plain int that
    ``NPUCommunicator`` stores in ``self.device``."""
    if isinstance(device, torch.device):
        return device
    return torch.device("npu", int(device))


def _tensor_in_base_format(tensor: torch.Tensor) -> bool:
    if tensor.layout != torch.strided or not tensor.is_contiguous():
        return False
    get_format = getattr(torch_npu, "get_npu_format", None)
    if get_format is None:
        # Ancient torch_npu: contiguous tensors are ND unless converted.
        return True
    try:
        return get_format(tensor) in _BASE_FORMAT_IDS
    except Exception:  # noqa: BLE001 - when unsure, stay on the default path
        return False


class HcclOutOfPlaceAllReduce:
    """Direct ``HcclAllReduce`` with an optional in-place receive buffer.

    The communicator handle and collective stream are borrowed from the
    process group; this object never destroys them.

    ``max_bytes`` bounds the payload the fast path accepts. ``None`` means
    "no ceiling" (the historical global-switch behaviour, useful for A/B);
    ``0`` means "route nothing". Anything above the ceiling -- and anything
    :meth:`accepts` rejects -- stays on the default in-place path.
    """

    def __init__(
        self,
        hccl_lib: HCCLLibrary,
        comm_handle: int,
        coll_stream: torch.npu.Stream,
        device: torch.device,
        max_bytes: int | None = _MIB,
        *,
        share_prefetch_event: bool = False,
    ) -> None:
        self._lib = hccl_lib
        self._comm = comm_handle
        self._coll_stream = coll_stream
        self.device = device
        self._max_bytes = max_bytes
        self._share_prefetch_event = share_prefetch_event

        # Routing telemetry. ~1 us of Python per call, which is why it is
        # only affordable off the replay path: decode all-reduces are issued
        # once at graph capture, so this runs per captured node there, and per
        # call only for eager (prefill) traffic. It is the only way to
        # confirm after the fact *which* payloads took the fast path, since
        # both phases run through the same communicator.
        self._routed_calls = 0
        self._routed_bytes = 0
        self._fallback_calls = 0
        self._fallback_bytes = 0
        # power-of-two byte bucket -> [calls, bytes], for both branches.
        self._routed_buckets: dict[int, list[int]] = {}
        self._fallback_buckets: dict[int, list[int]] = {}
        # First-call announcements, one per branch (see should_use).
        self._announced_routed = False
        self._announced_fallback = False

    @property
    def max_bytes(self) -> int | None:
        return self._max_bytes

    # ------------------------------------------------------------------ #
    # construction
    # ------------------------------------------------------------------ #
    @classmethod
    def build(
        cls,
        group: dist.ProcessGroup,
        device: Any,
        rank_in_group: int,
        max_bytes: int | None = _MIB,
        *,
        share_prefetch_event: bool = False,
    ) -> HcclOutOfPlaceAllReduce | None:
        """Create the fast path, or return ``None`` when unavailable.

        ``max_bytes`` is the per-call payload ceiling; see the class docstring.
        """

        device = _normalize_device(device)

        try:
            backend = group._get_backend(device)
        except Exception as exc:  # noqa: BLE001
            logger.warning_once("allreduce_outplace stays disabled: cannot get the HCCL backend (%s).", exc)
            return None

        required = ("get_hccl_comm_name", "get_hccl_comm")
        missing = [n for n in required if not callable(getattr(backend, n, None))]
        get_stream_id = getattr(backend, "get_coll_stream_id", None)
        if not callable(get_stream_id):
            get_stream_id = getattr(backend, "_get_stream_id", None)
        if missing or not callable(get_stream_id):
            logger.warning_once(
                "Direct HCCL all-reduce stays disabled: this torch_npu build lacks "
                "ProcessGroupHCCL accessors (missing: %s, stream accessor: %s).",
                tuple(missing) if missing else "none",
                "yes" if callable(get_stream_id) else "no",
            )
            return None

        try:
            hccl_lib = HCCLLibrary()
        except Exception as exc:  # noqa: BLE001
            logger.warning_once("allreduce_outplace stays disabled: cannot load libhccl (%s).", exc)
            return None

        try:
            with torch.npu.device(device):
                # ``get_hccl_comm_name`` first: calling ``get_hccl_comm``
                # directly may lazily init the communicator with default
                # options instead of the ones configured for this group.
                try:
                    backend.get_hccl_comm_name(rank_in_group, init_comm=True)
                except TypeError:
                    # Older torch_npu without the init_comm keyword.
                    backend.get_hccl_comm_name(rank_in_group)
                comm_handle = backend.get_hccl_comm(rank_in_group)

                try:
                    stream_id = int(get_stream_id(device))
                except TypeError:
                    # ``_get_stream_id`` takes no device argument.
                    stream_id = int(get_stream_id())
                if not comm_handle or stream_id < 0:
                    raise RuntimeError(f"empty HCCL handle ({comm_handle}) or stream id ({stream_id})")
                coll_stream = torch.npu.Stream(
                    stream_id=stream_id,
                    device_index=device.index,
                    device_type=torch.npu.current_stream(device).device_type,
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning_once("allreduce_outplace stays disabled: borrowing from the process group failed (%s).", exc)
            return None

        logger.info_once(
            "Direct NPU all-reduce is available for payloads <= %s "
            "(borrowed ProcessGroupHCCL communicator, dedicated collective stream%s); "
            "larger collectives stay on the default in-place path.",
            format_bytes(max_bytes),
            ", sharing the producer event with prefetch" if share_prefetch_event else "",
        )
        return cls(
            hccl_lib,
            comm_handle,
            coll_stream,
            device,
            max_bytes,
            share_prefetch_event=share_prefetch_event,
        )

    # ------------------------------------------------------------------ #
    # eligibility
    # ------------------------------------------------------------------ #
    def accepts(self, tensor: torch.Tensor) -> bool:
        """Hardware eligibility for ``tensor``, ignoring the size budget.

        The full hardware predicate, kept separate for diagnostics and tests;
        the hot path is :meth:`should_use`, which repeats the cheap half of
        this before the size gate. Deliberately looks at nothing rank-local
        (no device index for branching, no allocation address) beyond checking
        that the tensor lives on this rank's own device.
        """
        return (
            self._comm is not None
            and tensor.device == self.device
            and tensor.dtype in _FAST_DTYPES
            and _tensor_in_base_format(tensor)
        )

    def within_size_budget(self, tensor: torch.Tensor) -> bool:
        """Pure payload-size gate, without any hardware/NPU probe.

        Callers that have already run :meth:`accepts` (e.g. the prefetch
        path, whose eligibility is patched in tests on CPU) use this to
        apply the same per-call ceiling without re-probing the format.
        """
        if self._max_bytes is None:
            return True
        if self._max_bytes == 0:
            return False
        return _payload_bytes(tensor) <= self._max_bytes

    def should_use(self, tensor: torch.Tensor) -> bool:
        """Full routing decision: eligible *and* within ``max_bytes``.

        This is the single place the decision is made and accounted for, so
        call it once per collective and pass the result to :meth:`all_reduce`
        or to the default in-place path.

        The gate is rank-consistent: an all-reduce is only well-formed when
        the count is the same on every rank, so every rank of the group sees
        the same ``numel * element_size`` for the same call and all ranks take
        the same branch in the same order. Gating on rank-local state would
        not have that guarantee (see the module docstring).
        """
        # Cheap checks first (attribute reads), then the size gate, then the
        # format probe -- the probe is a host call into torch_npu and bulk
        # prefills, the payloads this gate exists to reject, never reach it.
        if not (self._comm is not None and tensor.device == self.device and tensor.dtype in _FAST_DTYPES):
            return False
        num_bytes = _payload_bytes(tensor)
        # ``0`` is the explicit "route nothing" value. Tested separately
        # because a zero-byte tensor would otherwise satisfy ``0 <= 0`` and
        # take a fast path the caller asked to disable.
        if self._max_bytes is not None and (self._max_bytes == 0 or num_bytes > self._max_bytes):
            self.note_fallback(num_bytes)
            if not self._announced_fallback:
                # One line at the first fallback answers "did the gate take
                # effect?" from the log, without waiting for teardown.
                self._announced_fallback = True
                logger.info(
                    "Out-of-place all-reduce: first in-place fallback at %s "
                    "(ceiling %s), using torch.distributed.all_reduce.",
                    format_bytes(num_bytes),
                    format_bytes(self._max_bytes),
                )
            return False
        if not _tensor_in_base_format(tensor):
            return False
        self._routed_calls += 1
        self._routed_bytes += num_bytes
        self._bucket(self._routed_buckets, num_bytes)
        if not self._announced_routed:
            self._announced_routed = True
            logger.info(
                "Out-of-place all-reduce: first routed call at %s (ceiling %s).",
                format_bytes(num_bytes),
                format_bytes(self._max_bytes),
            )
        return True

    def note_fallback(self, num_bytes: int) -> None:
        """Account for a call that stayed on the default in-place path."""
        self._fallback_calls += 1
        self._fallback_bytes += num_bytes
        self._bucket(self._fallback_buckets, num_bytes)

    @staticmethod
    def _bucket(table: dict[int, list[int]], num_bytes: int) -> None:
        # Highest set bit == power-of-two bucket; exact for the purpose of a
        # one-line histogram and free of division.
        exponent = max(0, int(num_bytes).bit_length() - 1)
        slot = table.setdefault(exponent, [0, 0])
        slot[0] += 1
        slot[1] += num_bytes

    @staticmethod
    def _format_histogram(table: dict[int, list[int]]) -> str:
        if not table:
            return "-"
        return " ".join(f"{format_bytes(2**exponent)}:{table[exponent][0]}" for exponent in sorted(table))

    def summary(self) -> str:
        """One-line routing report, empty string when nothing was observed.

        Counts are *issued* calls, not executions: a call inside a captured
        graph is counted once at capture and never again on replay, while an
        eager call (every prefill all-reduce) is counted every time. So the
        out-of-place count plateaus after capture and must be identical on
        all ranks of the group -- a difference means the ranks disagreed on
        a payload size.
        """
        if self._routed_calls == 0 and self._fallback_calls == 0:
            return ""
        limit = format_bytes(self._max_bytes)
        if self._max_bytes is not None:
            limit = f"{limit} ({self._max_bytes} B)"
        return (
            f"max_bytes={limit}"
            f" | out-of-place {self._routed_calls} calls / {format_bytes(self._routed_bytes)}"
            f" [{self._format_histogram(self._routed_buckets)}]"
            f" | in-place {self._fallback_calls} calls / {format_bytes(self._fallback_bytes)}"
            f" [{self._format_histogram(self._fallback_buckets)}]"
        )

    def log_summary(self) -> None:
        line = self.summary()
        if line:
            logger.info("Out-of-place all-reduce routing: %s", line)

    # ------------------------------------------------------------------ #
    # collective
    # ------------------------------------------------------------------ #
    def all_reduce(
        self,
        tensor: torch.Tensor,
        *,
        before_wait: Callable[[torch.npu.Event | None], None] | None = None,
        inplace: bool = False,
    ) -> torch.Tensor:
        """Reduce-sum across the group, preserving the requested buffer semantics.

        Out-of-place calls re-check the payload ceiling (one integer multiply)
        so a future refactor cannot silently route an oversized collective
        here, which is the exact regression the gate exists to prevent.
        In-place prefetch calls allocate no fresh buffer and are gated by the
        caller instead via :meth:`within_size_budget`.
        """
        if self._comm is None:
            raise RuntimeError("HcclOutOfPlaceAllReduce already shut down")

        num_bytes = _payload_bytes(tensor)
        if not inplace and self._max_bytes is not None and num_bytes > self._max_bytes:
            raise RuntimeError(
                f"all_reduce called with {format_bytes(num_bytes)}, above the "
                f"{format_bytes(self._max_bytes)} fast-path ceiling"
            )

        out = tensor if inplace else torch.empty_like(tensor)
        if tensor.numel() == 0:
            if before_wait is not None:
                before_wait(None)
            return out

        with torch.npu.device(self.device):
            compute_stream = torch.npu.current_stream(self.device)
            ready = None
            if compute_stream != self._coll_stream:
                if before_wait is not None and self._share_prefetch_event:
                    # Both streams start from the same producer boundary.
                    ready = compute_stream.record_event()
                    self._coll_stream.wait_event(ready)
                else:
                    self._coll_stream.wait_stream(compute_stream)
            # Pin both buffers against the caching allocator until the
            # collective stream is done with them.
            tensor.record_stream(self._coll_stream)
            if out is not tensor:
                out.record_stream(self._coll_stream)

            # Read ``npu_stream`` at call time, after the event/allocator
            # work above: the torch_npu getter drains the host task queue
            # before handing out the raw ACL stream, so a cached pointer
            # could let this call overtake queued producers.
            self._lib.hcclAllReduce(
                buffer_type(tensor.data_ptr()),
                buffer_type(out.data_ptr()),
                tensor.numel(),
                hcclDataTypeEnum.from_torch(tensor.dtype),
                hcclRedOpTypeEnum.hcclSum,
                hcclComm_t(self._comm),
                aclrtStream_t(self._coll_stream.npu_stream),
            )
            if compute_stream != self._coll_stream and before_wait is not None:
                # Keep the collective completion notification ahead of the
                # prefetch notification while sharing the producer event.
                collective_done = torch.npu.Event()
                collective_done.record(self._coll_stream)
                try:
                    before_wait(ready)
                finally:
                    compute_stream.wait_event(collective_done)
            else:
                try:
                    if before_wait is not None:
                        before_wait(ready)
                finally:
                    if compute_stream != self._coll_stream:
                        compute_stream.wait_stream(self._coll_stream)
        return out

    # ------------------------------------------------------------------ #
    # teardown
    # ------------------------------------------------------------------ #
    def shutdown(self) -> None:
        """Drop the borrowed handles (the process group owns their lifetime).

        Direct HCCL calls are not ``WorkHCCL`` objects, so nothing else
        tracks them: drain the collective stream before the owning process
        group tears the communicator down.
        """
        if self._comm is None:
            return
        try:
            with torch.npu.device(self.device):
                self._coll_stream.synchronize()
        except Exception:  # noqa: BLE001 - teardown must not raise
            pass
        # Logged here rather than per call: the numbers are only meaningful
        # over a whole run, and this is the last point the counters exist.
        # Can run at interpreter teardown, when the logging handlers may
        # already be gone: a missing report must never break shutdown.
        with contextlib.suppress(Exception):
            self.log_summary()
        self._comm = None
        self._coll_stream = None  # type: ignore[assignment]
