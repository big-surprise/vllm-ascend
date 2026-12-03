# A5 dense SwiGLU MLP

The optional A5 operator runs the gate/up projection, SwiGLU and the down projection in one Ascend C launch. It returns the local TP shard contribution. The Python model continues to own TP reduction and the next-layer prefetch.

For an A5 build, prepare the `ops-transformer` source tree with its `ops-tensor` and `opbase` dependencies. Keep it beside this repository, or set `-DOPS_TRANSFORMER_ROOT=/path/to/ops-transformer` when configuring CMake. The build installs the kernel library next to `vllm_ascend_C`. The code was verified with CANN 9.2.2 and ops-transformer revision `419502cfe`.

Set `"fusion_ops_swiglu_mlp": true` inside `additional_config.ascend_fusion_config` to enable the path for supported Qwen Dense BF16 layers. The switch defaults to false. The native kernel accepts batches with 1–63 local token rows. Larger batches use the existing CANN operations. Packed weights are prepared at load time, while the original weights serve the fallback.

On Ascend 950, the profiler reports the device kernel as `fused_swiglu_mlp`. It reads contiguous ND activations. Other input layouts use the ordinary projections. Decode gate/up prefetch targets the packed allocation. Dense sequence parallelism uses the ordinary MLP and skips packing.

The packed copy requires additional HBM. For Qwen3.6-27B with TP4 on a 32-Cube device, the padded gate/up and down weights add about 130 MiB per decoder layer per rank (8.1 GiB across 64 layers per rank).
