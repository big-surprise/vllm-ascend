#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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

from collections.abc import Callable

import torch
import torch.distributed as dist
from vllm.distributed.device_communicators.base_device_communicator import DeviceCommunicatorBase
from vllm.logger import logger


class _NpuAll2AllManager:
    """No-op all2all_manager for NPU. Used by vLLM main's fault-tolerance
    check (data_parallel_size > 1 and is_moe); NPU does not register a real
    one because it uses mc2 / all_gather for MoE communication.
    """

    @property
    def support_fault_tolerance(self) -> bool:
        return False

    def query_fault(self) -> torch.Tensor:
        return torch.zeros(1, dtype=torch.bool, device="cpu")

    def query_active_mask(self) -> torch.Tensor:
        return torch.zeros(1, dtype=torch.bool, device="cpu")


class NPUCommunicator(DeviceCommunicatorBase):
    def __init__(
        self,
        cpu_group: dist.ProcessGroup,
        device: torch.device | None = None,
        device_group: dist.ProcessGroup | None = None,
        unique_name: str = "",
        use_all2all: bool = False,
    ):
        super().__init__(
            cpu_group,
            device,
            device_group,
            unique_name,
            use_all2all=use_all2all,
        )
        self.device = torch.npu.current_device()
        self.ca_comm = None
        # vLLM #53576 reads this CUDA-only communicator during graph capture.
        # Keep the shared coordinator protocol available without enabling the
        # FlashInfer PCIe IPC backend on NPU.
        self.fi_pcie_ipc_ar_comm = None
        self.all2all_manager = _NpuAll2AllManager()

        # Opt-in direct all-reduce on the process group's borrowed
        # communicator/collective stream. See hccl_outplace_ar.py.
        #
        # ``allreduce_outplace`` switches the out-of-place routing on, but
        # ``allreduce_outplace_max_mb`` decides per call which payloads take
        # it: decode keeps the -5.5% dispatch win while bulk prefill stays on
        # the in-place path (where the fast path costs +224%).
        # ``share_allreduce_prefetch_event`` additionally lets the collective
        # and prefetch streams share the producer event.
        self._allreduce_outplace, max_bytes = _outplace_ar_settings()
        share_prefetch_event = _share_allreduce_prefetch_event_requested()
        self._direct_all_reduce = None
        if self.world_size > 1 and (self._allreduce_outplace or share_prefetch_event):
            # max_bytes == 0 means "route nothing": an explicit
            # allreduce_outplace on its own would only build a communicator
            # that never fires. Prefetch event sharing still needs it.
            if max_bytes != 0 or share_prefetch_event:
                from vllm_ascend.distributed.device_communicators.hccl_outplace_ar import (
                    HcclOutOfPlaceAllReduce,
                )

                # HCCL communicator lookup is indexed by the group-local rank,
                # not the global rank (they differ when the group is not world).
                self._direct_all_reduce = HcclOutOfPlaceAllReduce.build(
                    group=self.device_group,
                    device=self.device,
                    rank_in_group=self.rank_in_group,
                    max_bytes=max_bytes,
                    share_prefetch_event=share_prefetch_event,
                )

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        # Per-call routing keeps tensors outside the size budget -- and
        # unusual dtypes/layouts -- on the default in-place path instead of
        # failing the request.
        direct = self._direct_all_reduce
        if self._allreduce_outplace and direct is not None and direct.should_use(input_):
            return direct.all_reduce(input_)
        return super().all_reduce(input_)

    def all_reduce_with_prefetch(
        self, input_: torch.Tensor, launch_prefetch: Callable[[torch.npu.Event | None], None]
    ) -> torch.Tensor:
        """Notify the prefetch stream after HCCL launch but before its wait."""
        direct = self._direct_all_reduce
        if direct is not None and direct.accepts(input_) and direct.within_size_budget(input_):
            return direct.all_reduce(input_, before_wait=launch_prefetch, inplace=not self._allreduce_outplace)

        work = dist.all_reduce(input_, group=self.device_group, async_op=True)
        try:
            launch_prefetch(None)
        finally:
            work.wait()
        return input_

    def destroy(self) -> None:
        if self._direct_all_reduce is not None:
            self._direct_all_reduce.shutdown()
            self._direct_all_reduce = None
        super().destroy()


def _outplace_ar_settings() -> tuple[bool, int | None]:
    """Read ``(enabled, max_bytes)`` from ``--additional-config``.

    The only configuration surface for this feature:

        --additional-config '{"allreduce_outplace": true, "allreduce_outplace_max_mb": 1.0}'

    ``allreduce_outplace`` turns the path on; ``allreduce_outplace_max_mb``
    bounds the payload it accepts (0 = route nothing, negative = no ceiling).
    Returns ``(False, 0)`` when the Ascend config is not readable yet, because
    "unknown configuration" must never mean "enabled".
    """
    try:
        from vllm_ascend.ascend_config import get_ascend_config

        cfg = get_ascend_config()
        enabled = bool(cfg.allreduce_outplace)
        max_mb = float(cfg.allreduce_outplace_max_mb)
    except Exception as exc:  # noqa: BLE001
        # The Ascend config may not be initialised yet when the communicator
        # is constructed; stay on the default path in that case.
        logger.warning_once("allreduce_outplace stays disabled: Ascend config unreadable (%s).", exc)
        return False, 0

    # Negative means "no ceiling" (historical global-switch behaviour, used
    # for A/B runs); zero means "route nothing" and is handled by the caller.
    if max_mb < 0:
        return enabled, None
    return enabled, int(max_mb * 1024 * 1024)


def _share_allreduce_prefetch_event_requested() -> bool:
    """Read ``share_allreduce_prefetch_event`` defensively (unknown = off)."""
    try:
        from vllm_ascend.ascend_config import get_ascend_config

        return bool(get_ascend_config().share_allreduce_prefetch_event)
    except Exception as exc:  # noqa: BLE001
        logger.warning_once("Direct HCCL all-reduce stays disabled: Ascend config unreadable (%s).", exc)
        return False


def _direct_allreduce_options() -> tuple[bool, bool]:
    """Compatibility helper: ``(allreduce_outplace, share_prefetch_event)``."""
    enabled, _ = _outplace_ar_settings()
    return enabled, _share_allreduce_prefetch_event_requested()
