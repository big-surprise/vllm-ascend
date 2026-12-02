# Super Kernel MatMul boundary synchronization: verified result

Verified on 2026-12-02 in qwen-184-030-lq, Conda qwen-new, Ascend 950PR,
CANN 9.2.0, Qwen3.5-27B BF16.

## Configuration

additional_config.weight_prefetch_config.sync_before_matmul = true
prefetch_ratio.attn.qkv = 1.0
prefetch_ratio.attn.o = 1.0
prefetch_ratio.mlp.gate_up = 1.0
prefetch_ratio.mlp.down = 1.0

The flag defaults to false. When enabled with weight prefetch, the new Mix
barrier replaces the branch's graph-wide debug_sync_all setting. False or
omitted preserves the branch's original graph-wide debug synchronization.
The old VLLM_ASCEND_PREFETCH_SYNC_ALL environment variable is no longer used.

## Implementation

- WeightPrefetchConfig reads sync_before_matmul with boolean validation.
- _finish_prefetch(stream, matmul_input) first preserves the existing stream
  wait, then launches SyncAllBoundary if the config flag is enabled.
- Covered consumers: QKV, gate/up, MLP down, ordinary attention o, GDN o,
  including the fused Mega GDN path that bypasses ordinary gated norm.
- SyncAllBoundary uses KERNEL_TYPE_MIX_AIC_1_2 and SyncAll<false>() on all
  28 Cube and 56 Vector cores. Static compilation makes it a suboperator of
  the runtime Super Kernel. The vendor MatMulV3 kernel source was not edited.
- The three graph configuration paths disable global debug_sync_all when
  the targeted switch is enabled. The old tuple typo in compiler_interface.py
  was corrected so the backend receives a dictionary.

Source files: vllm_ascend/ascend_config.py; utils.py;
ops/mlp_weight_prefetch.py; ops/mega_gdn_decode.py;
ops/sync_all_boundary.py; compilation/acl_graph.py;
compilation/compiler_interface.py; worker/v2/utils.py.
Operator source, build instructions and a standalone NPU verifier are under
tools/sync_all_boundary/.

## Validation

- 76 tests passed in tests/ut/ops/test_mlp_weight_prefetch.py, including switch
  parsing, enable/disable behavior, ratio/token gates and ordering at all paths.
- Native CANN dumps from both ranks and capture sizes 1 and 2 show 255 boundary
  nodes fused per graph, with global debug_sync_all=0. See
  all_boundaries_fusion_evidence.json and sk_meta/1916268, sk_meta/1916269.
- The final two-card run uses devices 2 and 4 with default communication mode
  (HCCL_OP_EXPANSION_MODE unset). All four prefetch ratios are 1.
- Four sequential plus four concurrent generation requests all match the
  single-card global-sync baseline exactly: 123+456=579, 17*19=323, counting
  1 through 10, and a coherent Chinese description of Beijing.
- This is an 8-request smoke test, not a full dataset accuracy benchmark.
  Results are in all_boundaries_results.json and all_boundaries_check.log.
- The experiment uses text-only input, max_model_len=8192,
  max_num_batched_tokens=4096, max_num_seqs=8, and capture sizes [1,2].

The previous Norm-only implementation had 127 barriers and did not fix accuracy
with all prefetches enabled. Turning o and down off passed the same smoke tests.
The full implementation now restores both prefetches and passes. The o-only
trial was superseded before accuracy testing, so o/down were not independently
isolated. An earlier unfused fallback caused by a full filesystem was detected
and excluded from fusion evidence.

## Running service and scripts

The verified service remains on http://127.0.0.1:31245 in the container,
model name qwen27-default-tp2; API PID 1916162, worker PIDs 1916268 and 1916269.
Start the validated configuration with 27B-tp2-default-all-boundaries.sh from
this directory after activating qwen-new. Its TMPDIR is on the shared drive.

The user script /mnt/share/l00938627/01_scripts/27B-tp4.sh now includes the new
JSON switch, sources the isolated SyncAllBoundary OPP, unsets CCU_SCHED, and
sets TMPDIR to the shared drive. It retains its original device selection,
port and model capacity settings, which differ from the isolated smoke test.
Its exact backup is listed in original_script_backup.txt.

The OPP is installed at:
/home/l00938627/targeted_sk_run/mix_opp/vendors/targeted_syncall

Changes remain uncommitted on codex/targeted-sk-sync-20261202, based on
94370df9d. implementation.patch includes tracked and new files;
implementation_files.tar.gz contains their complete contents.
Original user work remains in stash b1d0d5dba27cd0f4433f20cfc6c49997f8d1a000
and backup/pre-vasede-sync-20261202-030156.
