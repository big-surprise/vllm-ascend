# A5 dense SwiGLU MLP

The optional A5 operator runs the gate/up projection, SwiGLU and the down projection in one Ascend C launch. It returns the local TP shard contribution. The Python model continues to own TP reduction and the next-layer prefetch.

The regular A5 vLLM Ascend build includes this operator in its ACLNN custom-op
package. The build fetches the pinned kernel dependencies listed in
`op_host/dependencies.cmake`. Offline builds can stage those Git checkouts
under `csrc/third_party` or the package build's `--cann_3rd_lib_path`. Keep the
`ops-tensor` submodules at their recorded revisions. The package and operator
tests have been validated with CANN 9.2.0 and 9.2.2.

After installing the package, the model checks for its ACLNN entry points when
the fused path is enabled.

Set `"fusion_ops_swiglu_mlp": true` inside `additional_config.ascend_fusion_config` to enable the path for supported Qwen Dense BF16 layers. The switch defaults to false. The native kernel accepts batches with 1–63 local token rows. Larger batches use the existing CANN operations. Packed weights are prepared at load time, while the original weights serve the fallback.

On Ascend 950, the profiler reports the device kernel as `fused_swiglu_mlp`. It reads contiguous ND activations. Other input layouts use the ordinary projections. Decode gate/up prefetch targets the packed allocation. Dense sequence parallelism uses the ordinary MLP and skips packing.

The packed copy requires additional HBM. For Qwen3.6-27B with TP4 on a 32-Cube device, the padded gate/up and down weights add about 130 MiB per decoder layer per rank (8.1 GiB across 64 layers per rank).
