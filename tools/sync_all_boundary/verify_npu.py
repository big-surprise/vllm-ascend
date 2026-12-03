"""NPU verification for a barrier inside one runtime Super Kernel.

Run after sourcing CANN and the SyncAllBoundary OPP:
python tools/sync_all_boundary/verify_npu.py --device 2 --output-dir /tmp/sk_check
"""
import argparse
import json
from pathlib import Path

import torch
import torch_npu

from vllm_ascend.ops.sync_all_boundary import sync_all_boundary_before_matmul


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.npu.set_device(args.device)
    torch.manual_seed(42)
    device = f"npu:{args.device}"
    x = torch.randn((8, 5120), device=device, dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    scale = torch.ones(5120, device=device, dtype=torch.bfloat16)
    weight = torch.randn((1024, 5120), device=device, dtype=torch.bfloat16) * 0.01
    compute = torch.npu.current_stream()
    prefetch = torch.npu.Stream(device=args.device)

    def forward(x, insert_barrier):
        prefetch.wait_stream(compute)
        with torch.npu.stream(prefetch):
            torch_npu.npu_prefetch(weight, None, weight.numel() * weight.element_size(), 0)
        output, _, _ = torch_npu.npu_add_rms_norm(x, residual, scale, 1e-6)
        compute.wait_stream(prefetch)
        if insert_barrier:
            sync_all_boundary_before_matmul(output)
        return torch.nn.functional.linear(output, weight)

    reference = forward(x, False).cpu()
    from torch_npu.dynamo.npugraph_ex._acl_concrete_graph.static_kernel import compile_static_kernel

    build_dir = args.output_dir / "build"
    build_dir.mkdir(exist_ok=True)
    compile_static_kernel(
        lambda x: forward(x, True),
        x,
        config={
            "force_eager": True,
            "static_kernel_compile": True,
            "super_kernel_optimize": True,
            "super_kernel_optimize_options": {"aggressive_opt_strategies": {"task_breaker_bypass": 1}},
            "disable_static_kernel_compile_cache": True,
        },
        build_dir=str(build_dir),
    )
    for _ in range(3):
        forward(x, True)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        torch.npu.super_kernel_scope_begin("addnorm_syncall_matmul")
        output = forward(x, True)
        torch.npu.super_kernel_scope_end("addnorm_syncall_matmul")
    graph.debug_dump(str(args.output_dir / "before.json"))
    graph.super_kernel_optimize(
        optimize_options={"aggressive_opt_strategies": {"task_breaker_bypass": 1}},
        debug_options={},
    )
    graph.debug_dump(str(args.output_dir / "after.json"))
    for iteration in range(10):
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(output.cpu(), reference, rtol=0, atol=0)
    tasks = json.loads((args.output_dir / "after.json").read_text())
    kernels = [task["name"] for task in tasks if task.get("args", {}).get("Task Type", "").startswith("KERNEL")]
    assert kernels == ["sk_entry_mix12"], kernels
    print(json.dumps({"max_abs_error": 0.0, "replays": 10, "kernels": kernels}))
    print("Check native sk_fused_nodes.log: AddRmsNorm, SyncAllBoundary, MatMulV3 must share this scope.")


if __name__ == "__main__":
    main()
