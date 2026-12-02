"""Launch the full-core Mix barrier before a MatMul consuming prefetched weights.

Static-kernel compilation is required for inclusion in the same Super Kernel.
"""

import ctypes
from pathlib import Path

import torch

from vllm_ascend import envs

BARRIER_PLACEHOLDER_ELEMENTS = 256
ACL_FLOAT16 = 1
ACL_BF16 = 27
ACL_FORMAT_ND = 2


def _load_boundary_op():
    for directory in envs.ASCEND_CUSTOM_OPP_PATH.split(":"):
        candidate = Path(directory) / "op_api/lib/libcust_opapi.so"
        if candidate.is_file():
            library = ctypes.CDLL(str(candidate))
            if getattr(library, "aclnnSyncAllBoundary", None) is not None:
                return library
    raise RuntimeError("Source the SyncAllBoundary custom OPP set_env.bash before enabling the switch")


def sync_all_boundary_before_matmul(output: torch.Tensor) -> None:
    """Launch a Mix (AIC + AIV) barrier on the current compute stream."""
    if output.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("SyncAllBoundary requires FP16 or BF16 MatMul input")
    # The kernel only performs SyncAll. Its required tensor argument is a
    # contiguous placeholder and the normalized values are untouched.
    probe = torch.empty(BARRIER_PLACEHOLDER_ELEMENTS, dtype=output.dtype, device=output.device)
    acl = ctypes.CDLL("libnnopbase.so")
    op = _load_boundary_op()
    acl.aclCreateTensor.restype = ctypes.c_void_p
    acl.aclCreateTensor.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_uint64,
        ctypes.c_void_p,
    ]
    acl.aclDestroyTensor.argtypes = [ctypes.c_void_p]
    op.aclnnSyncAllBoundaryGetWorkspaceSize.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    op.aclnnSyncAllBoundary.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]

    dimensions = (ctypes.c_int64 * 1)(BARRIER_PLACEHOLDER_ELEMENTS)
    strides = (ctypes.c_int64 * 1)(1)
    data_type = ACL_FLOAT16 if probe.dtype == torch.float16 else ACL_BF16
    acl_probe = acl.aclCreateTensor(
        dimensions,
        1,
        data_type,
        strides,
        0,
        ACL_FORMAT_ND,
        dimensions,
        1,
        ctypes.c_void_p(probe.data_ptr()),
    )
    if not acl_probe:
        raise RuntimeError("aclCreateTensor failed for SyncAllBoundary")
    acl_probe_output = acl.aclCreateTensor(
        dimensions,
        1,
        data_type,
        strides,
        0,
        ACL_FORMAT_ND,
        dimensions,
        1,
        ctypes.c_void_p(probe.data_ptr()),
    )
    if not acl_probe_output:
        acl.aclDestroyTensor(acl_probe)
        raise RuntimeError("aclCreateTensor failed for SyncAllBoundary output")
    try:
        workspace_size = ctypes.c_uint64()
        executor = ctypes.c_void_p()
        status = op.aclnnSyncAllBoundaryGetWorkspaceSize(
            acl_probe, acl_probe_output, ctypes.byref(workspace_size), ctypes.byref(executor)
        )
        if status:
            raise RuntimeError(f"aclnnSyncAllBoundaryGetWorkspaceSize failed: {status}")
        workspace = (
            torch.empty(workspace_size.value, dtype=torch.uint8, device=output.device)
            if workspace_size.value
            else None
        )
        status = op.aclnnSyncAllBoundary(
            ctypes.c_void_p(workspace.data_ptr()) if workspace is not None else None,
            workspace_size.value,
            executor,
            ctypes.c_void_p(torch.npu.current_stream().npu_stream),
        )
        if status:
            raise RuntimeError(f"aclnnSyncAllBoundary failed: {status}")
    finally:
        acl.aclDestroyTensor(acl_probe)
        acl.aclDestroyTensor(acl_probe_output)
