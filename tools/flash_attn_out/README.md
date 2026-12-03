# FlashAttn direct-output validation

The vLLM Ascend bridge calls the existing CANN `aclnnFlashAttn` with the
attention layer's preallocated output tensor. It preserves the original
TND/PA_BBND/TND layouts, dtype, mask, scale, lengths, and deterministic
configuration. No device kernel is changed.

The bridge is registered as a mutating operator with a Meta implementation.
It rejects overlapping output/input storage and invalid output shape, dtype,
device, or contiguity. The backend retains the allocating/copy path for an
older extension or an output buffer that needs a layout/dtype conversion.
There is no new environment variable or SyncAll operation.

Rebuild `vllm_ascend_C` after adding `csrc/flash_attn_out.cpp` (the top-level
CMake source glob includes it). Source CANN before loading the extension.
Restart the worker and recapture graphs before measuring the new path.

## Numerical and interface regression

Run the NPU regression after activating the matching Python environment:

```bash
python -m pytest -q --confcutdir=tests/e2e/nightly/single_node/ops/singlecard_ops \
  tests/e2e/nightly/single_node/ops/singlecard_ops/test_flash_attn_out.py
```

The tests compare output bytes with CANN's original allocating interface.
They cover BF16/FP16, decode and causal prefill, page boundaries and long KV
lengths, changing graph inputs/lengths/page tables, graph padding, nonzero
output offsets, guard rows, determinism, output contract fallbacks, and
operator mutation/FakeTensor registration. The installed CANN version only
supports head dimensions 64/128/256 for these cases.

## Graph and stream validation

```bash
python tools/flash_attn_out/verify_graph.py --mode graph --output-dir /path/to/graph
python tools/flash_attn_out/verify_graph.py --mode static --output-dir /path/to/static
python tools/flash_attn_out/verify_graph.py --mode super --output-dir /path/to/super
python tools/flash_attn_out/verify_graph.py --mode prefetch --output-dir /path/to/prefetch
```

The prefetch case uses static/super kernel compilation and a separate weight
prefetch stream joined before the output projection. It adds no SyncAll and
passes empty super-kernel debug options. Every case compares gate and
projection outputs byte for byte over 20 replays with changing inputs.
The graph case additionally profiles eight replays of each path: the old
path should show eight output `MEMCPY_ASYNC` tasks and the direct path zero.

`verify_model.py --output /path/to/model.json` compares a local Qwen3.5-27B
model on one NPU in eager mode. It checks every direct FlashAttn output
against the allocating interface and compares greedy tokens/top-5 logprobs
across the two complete runs. Set `VLLM_ENABLE_V1_MULTIPROCESSING=0` when
running it. This diagnostic is not a full TP2/TP4 graph-mode accuracy suite.
