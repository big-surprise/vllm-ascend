# SyncAll before MatMul with weight prefetch

Set additional_config.weight_prefetch_config.sync_before_matmul to true.
The switch defaults to false. It only takes effect while weight prefetch is enabled.

Example additional config:

    {
      "ascend_compilation_config": {
        "enable_npugraph_ex": true,
        "enable_static_kernel": true,
        "enable_super_kernel": true
      },
      "weight_prefetch_config": {
        "enabled": true,
        "sync_before_matmul": true,
        "prefetch_ratio": {
          "attn": {"qkv": 1.0, "o": 1.0},
          "mlp": {"gate_up": 1.0, "down": 1.0}
        }
      }
    }

With the switch enabled, the existing prefetch stream join is followed by a
SyncAllBoundary node at every supported MatMul consumer:
- AddRmsNorm -> QKV and gate/up;
- attention gate, GDN gated norm, or fused Mega GDN output -> o/out projection;
- SwiGLU -> down projection.

SyncAllBoundary is a KERNEL_TYPE_MIX_AIC_1_2 kernel using all available Cube and
Vector cores. Both paths execute AscendC::SyncAll<false>(). Host tiling selects
batch scheduling. Static-kernel compilation allows it to become a suboperator
of the same runtime Super Kernel as its producer and consuming MatMul.
No MatMulV3 implementation was modified. An isolated eager launch cannot
synchronize unrelated kernels or streams.

The enabled switch also disables the three graph-wide debug_sync_all settings.
When false or omitted, this branch retains its original graph-wide debug
synchronization behavior. Restart to recapture graphs after changing the switch.

Build after sourcing CANN:

    bash tools/sync_all_boundary/build.sh

Install the resulting build_out/custom_opp_ubuntu_x86_64.run with --quiet and
--install-path=/your/isolated/opp. Source
/your/isolated/opp/vendors/targeted_syncall/bin/set_env.bash before model startup.

NPU verification (source CANN, the OPP, and use the repository environment):

    python tools/sync_all_boundary/verify_npu.py --device 2 --output-dir /tmp/sk_check

This verifies that a small prefetch/Norm/barrier/MatMul graph becomes one
sk_entry_mix12 and matches its eager reference for ten replays. Verify the native
sk_fused_nodes.log for the exact three-node sequence. Whole-model outcomes and
the initially incomplete Norm-only experiment are recorded in RESULT.md.
