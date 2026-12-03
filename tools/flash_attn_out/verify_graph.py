"""Compare allocating and out FlashAttn under static/super-kernel graph replay."""

import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path

import torch
import torch_npu


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--mode", choices=["graph", "static", "super", "prefetch"], required=True)
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(args.output_dir)
    root = Path(__file__).resolve().parents[2]
    tests = root / "tests/e2e/nightly/single_node/ops/singlecard_ops/test_flash_attn_out.py"
    spec = importlib.util.spec_from_file_location("flash_out_cases", tests)
    cases = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cases)
    torch.npu.set_device(0)
    torch.manual_seed(31203)
    c = cases.case(batch=2, length=2048)
    gate = torch.randn((2, 1536), dtype=torch.bfloat16, device="npu")
    weight = (torch.randn((5120, 1536)) * 0.01).to(torch.bfloat16).npu()
    compute = torch.npu.current_stream()
    prefetch = torch.npu.Stream()
    use_prefetch = args.mode == "prefetch"
    use_static = args.mode != "graph"
    use_super = args.mode in ("super", "prefetch")
    captures = []
    for direct in (False, True):
        label = "direct" if direct else "reference"

        def forward(q, direct=direct):
            if use_prefetch:
                prefetch.wait_stream(compute)
                with torch.npu.stream(prefetch):
                    torch_npu.npu_prefetch(weight, None, weight.numel() * weight.element_size(), 0)
            if direct:
                c["native"](q, c["k"], c["v"], output=c["out"], **c["kwargs"])
            else:
                c["out"].copy_(c["flash"](q, c["k"], c["v"], **c["kwargs"])[0])
            gated = c["out"].view(2, -1) * torch.sigmoid(gate)
            if use_prefetch:
                compute.wait_stream(prefetch)
            return gated, torch.nn.functional.linear(gated, weight)

        if use_static:
            from torch_npu.dynamo.npugraph_ex._acl_concrete_graph.static_kernel import compile_static_kernel

            build = args.output_dir / (label + "_build")
            build.mkdir(exist_ok=True)
            compile_static_kernel(
                forward,
                c["q"],
                config={
                    "force_eager": True,
                    "static_kernel_compile": True,
                    "super_kernel_optimize": use_super,
                    "super_kernel_optimize_options": {"aggressive_opt_strategies": {"task_breaker_bypass": 1}},
                    "disable_static_kernel_compile_cache": True,
                },
                build_dir=str(build),
            )
        for _ in range(3):
            forward(c["q"])
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            if use_super:
                torch.npu.super_kernel_scope_begin("flash_attn_gate_projection")
            outputs = forward(c["q"])
            if use_super:
                torch.npu.super_kernel_scope_end("flash_attn_gate_projection")
        if use_super:
            graph.super_kernel_optimize(
                optimize_options={"aggressive_opt_strategies": {"task_breaker_bypass": 1}}, debug_options={}
            )
        graph.debug_dump(str(args.output_dir / (label + "_graph.json")))
        captures.append((graph, outputs))
    for iteration in range(20):
        c["q"].copy_((torch.randn(c["q"].shape) * 0.2).to(c["q"].dtype).npu())
        gate.copy_(torch.randn(gate.shape).to(gate.dtype).npu())
        reference = None
        for graph, outputs in captures:
            graph.replay()
            torch.npu.synchronize()
            actual = [tensor.cpu() for tensor in outputs]
            if reference is None:
                reference = actual
            else:
                for value, expected in zip(actual, reference):
                    cases.assert_exact(value, expected)
                cases.assert_guards(c)
    if args.mode == "graph":
        for label, (graph, _) in zip(("reference", "direct"), captures):
            with torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(args.output_dir / label)),
                experimental_config=torch_npu.profiler._ExperimentalConfig(
                    profiler_level=torch_npu.profiler.ProfilerLevel.Level1
                ),
            ) as prof:
                for _ in range(8):
                    graph.replay()
                    torch.npu.synchronize()
                    prof.step()
    result = {
        "mode": args.mode,
        "sync_all": False,
        "replays_per_path": 20,
        "outputs": ["gate", "o_proj"],
        "bitwise_equal": True,
        "max_abs_error": 0.0,
    }
    (args.output_dir / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    del captures
    gc.collect()
    torch.npu.empty_cache()


if __name__ == "__main__":
    main()
