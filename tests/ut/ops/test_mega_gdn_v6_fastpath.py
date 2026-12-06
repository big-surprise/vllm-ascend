# SPDX-License-Identifier: Apache-2.0
import importlib.util
import types
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
import vllm_ascend.ops.mega_gdn_decode as mega
from vllm_ascend.ascend_config import clear_ascend_config, get_ascend_config, init_ascend_config


def _init_cfg(*, b64_single: bool = True, v6_fastpath: bool = False, chunked: bool = False):
    vc = MagicMock()
    vc.additional_config = {
        "ascend_fusion_config": {
            "fusion_ops_mega_gdn_decode": True,
            "enable_mega_gdn_b64_single_launch": b64_single,
            "enable_mega_gdn_v6_fastpath": v6_fastpath,
            "fusion_ops_mega_gdn_chunked_batch": chunked,
            "mega_gdn_max_batch_size": 128,
        }
    }
    vc.model_config.is_deepseek_mla = False
    vc.model_config.dtype = torch.bfloat16
    vc.model_config.is_hybrid = True
    vc.model_config.use_mla = False
    vc.model_config.is_encoder_decoder = False
    vc.model_config.hf_text_config = types.SimpleNamespace()
    vc.parallel_config.enable_expert_parallel = False
    vc.parallel_config.tensor_parallel_size = 4
    vc.parallel_config.data_parallel_size = 1
    vc.parallel_config.prefill_context_parallel_size = 1
    vc.parallel_config.decode_context_parallel_size = 1
    vc.parallel_config.use_sequence_parallel_moe = False
    vc.scheduler_config = types.SimpleNamespace(max_num_seqs=64, max_num_batched_tokens=16384)
    vc.kv_transfer_config = None
    vc.speculative_config = None
    vc.compilation_config.cudagraph_mode = None
    vc.observability_config.cudagraph_metrics = False
    vc.quant_config = None
    clear_ascend_config()
    init_ascend_config(vc)


def _make_tp4_decode_fixture(batch: int, *, num_prefills: int = 0):
    nk, nv = 4, 12
    qkv_dim = (2 * nk + nv) * 128  # 2560
    z_dim = nv * 128  # 1536
    ba_cols = 2 * nv  # 24
    slots = 96
    conv = torch.zeros((slots, 3, qkv_dim), dtype=torch.bfloat16)
    ssm = torch.zeros((slots, nv, 128, 128), dtype=torch.float32)
    layer = types.SimpleNamespace(
        prefix="model.layers.0.linear_attn",
        num_spec=0,
        key_dim=2048,
        value_dim=6144,
        head_k_dim=128,
        head_v_dim=128,
        conv_kernel_size=4,
        conv1d=types.SimpleNamespace(bias=None),
        activation="silu",
        norm=types.SimpleNamespace(
            eps=1e-6,
            norm_before_gate=True,
            group_size=None,
            activation="silu",
            weight=torch.ones((128,), dtype=torch.bfloat16),
        ),
        num_k_heads=16,
        num_v_heads=48,
        tp_size=4,
        kv_cache=(conv, ssm),
        A_log=torch.zeros((nv,), dtype=torch.float32),
        _mega_gdn_dt_bias=torch.zeros((nv,), dtype=torch.float32),
        _mega_gdn_strided_ready=True,
        _mega_gdn_strided_batch_ready=True,
        _mega_gdn_v6_fastpath_ready=True,
        out_proj=types.SimpleNamespace(weight=torch.zeros((5120, 1536), dtype=torch.bfloat16)),
    )
    meta = types.SimpleNamespace(
        num_prefills=num_prefills,
        num_spec_decodes=0,
        spec_sequence_masks=None,
        num_decodes=batch if num_prefills == 0 else 0,
        num_actual_tokens=batch,
        non_spec_state_indices_tensor=torch.arange(1, batch + 1, dtype=torch.int32),
    )
    # Simulate _fused_ba_inputs: single [batch, 4120] buffer split into [batch, 4096] and [batch, 24]
    fused = torch.arange(batch * (qkv_dim + z_dim + ba_cols), dtype=torch.float32).to(torch.bfloat16)
    fused = fused.view(batch, qkv_dim + z_dim + ba_cols)
    qkvz, ba = fused.split([qkv_dim + z_dim, ba_cols], dim=-1)
    conv_w = torch.zeros((4, qkv_dim), dtype=torch.bfloat16)
    output = torch.zeros((batch, nv, 128), dtype=torch.bfloat16)
    return layer, meta, fused, qkvz, ba, conv_w, output


def test_v6_fastpath_default_false_preserves_r3_15arg_and_split(monkeypatch):
    try:
        _init_cfg(b64_single=True, v6_fastpath=False)
        assert get_ascend_config().ascend_fusion_config.enable_mega_gdn_v6_fastpath is False
        monkeypatch.setattr(mega, "is_950", lambda: True)
        monkeypatch.setattr(mega, "get_weight_prefetch_method", lambda: None)

        layer, meta, _, qkvz, ba, conv_w, output = _make_tp4_decode_fixture(36)
        calls = []

        def _fake_op(*args):
            calls.append(args)

        fake_ns = types.SimpleNamespace(mega_gdn_decode_strided_batch=_fake_op)
        def _cpu_split(qkvz_in, ba_in, qkv_d, z_d, hv_d):
            bh = ba_in.shape[-1] // 2
            return (
                qkvz_in[:, :qkv_d].contiguous(),
                qkvz_in[:, qkv_d : qkv_d + z_d].contiguous().view(qkvz_in.shape[0], -1, hv_d),
                ba_in[:, :bh].contiguous(),
                ba_in[:, bh:].contiguous(),
            )

        split_spy = Mock(side_effect=_cpu_split)
        monkeypatch.setattr(mega, "split_gdn_projection", split_spy)

        def _core(qkv, b, a, out, mega_z=None):
            assert mega.supports_mega_gdn_decode(layer, meta, qkv, mega_z, b, a, conv_w, out)
            mega.run_mega_gdn_decode(layer, meta, qkv, mega_z, b, a, conv_w, out)
            return True

        layer._forward_core = _core
        ctx = types.SimpleNamespace(
            no_compile_layers={layer.prefix: layer},
            attn_metadata={layer.prefix: meta},
        )
        monkeypatch.setattr(mega, "get_forward_context", lambda: ctx)
        with patch.object(torch.ops, "_C_ascend", fake_ns, create=True):
            mega.ascend_gdn_core_with_projection(qkvz, ba, output, layer.prefix)

        assert split_spy.call_count == 1
        assert len(calls) == 1
        assert len(calls[0]) == 15  # Exact R3 15-arg call when v6_fastpath=False
        assert calls[0][0].is_contiguous()
    finally:
        clear_ascend_config()


@pytest.mark.parametrize("batch", [1, 2, 16, 32, 36, 40, 64])
def test_v6_fastpath_skips_split_and_passes_zero_copy_strided_views(monkeypatch, batch):
    try:
        _init_cfg(b64_single=True, v6_fastpath=True)
        monkeypatch.setattr(mega, "is_950", lambda: True)
        monkeypatch.setattr(mega, "get_weight_prefetch_method", lambda: None)

        layer, meta, fused, qkvz, ba, conv_w, output = _make_tp4_decode_fixture(batch)
        calls = []

        def _fake_op(*args):
            calls.append(args)

        fake_ns = types.SimpleNamespace(mega_gdn_decode_strided_batch=_fake_op)
        split_spy = Mock(side_effect=AssertionError("split_gdn_projection must not run on v6 decode fastpath!"))
        monkeypatch.setattr(mega, "split_gdn_projection", split_spy)

        def _core(qkv, b, a, out, mega_z=None):
            assert mega.supports_mega_gdn_decode(layer, meta, qkv, mega_z, b, a, conv_w, out)
            mega.run_mega_gdn_decode(layer, meta, qkv, mega_z, b, a, conv_w, out)
            return True

        layer._forward_core = _core
        ctx = types.SimpleNamespace(
            no_compile_layers={layer.prefix: layer},
            attn_metadata={layer.prefix: meta},
        )
        monkeypatch.setattr(mega, "get_forward_context", lambda: ctx)
        with patch.object(torch.ops, "_C_ascend", fake_ns, create=True):
            mega.ascend_gdn_core_with_projection(qkvz, ba, output, layer.prefix)

        split_spy.assert_not_called()
        assert len(calls) == 1
        args = calls[0]
        assert len(args) == 16
        qkv_arg, z_arg, b_arg, a_arg = args[:4]
        enable_double_buf = args[15]
        assert enable_double_buf is (batch > 1)
        # Zero-copy storage aliasing directly into fused [batch, 4120] output!
        elem_sz = fused.element_size()
        assert qkv_arg.data_ptr() == fused.data_ptr()
        assert z_arg.data_ptr() == fused.data_ptr() + 2560 * elem_sz
        assert b_arg.data_ptr() == fused.data_ptr() + 4096 * elem_sz
        assert a_arg.data_ptr() == fused.data_ptr() + 4108 * elem_sz
        if batch > 1:
            assert qkv_arg.stride() == (4120, 1)
            assert z_arg.stride() == (4120, 128, 1)
            assert b_arg.stride() == (4120, 1)
            assert a_arg.stride() == (4120, 1)
        torch.testing.assert_close(qkv_arg, fused[:, :2560], rtol=0, atol=0)
        torch.testing.assert_close(z_arg, fused[:, 2560:4096].reshape(batch, 12, 128), rtol=0, atol=0)
        torch.testing.assert_close(b_arg, fused[:, 4096:4108], rtol=0, atol=0)
        torch.testing.assert_close(a_arg, fused[:, 4108:4120], rtol=0, atol=0)
    finally:
        clear_ascend_config()


def test_v6_fastpath_prefill_and_over_limit_fallback_to_split(monkeypatch):
    try:
        _init_cfg(b64_single=True, v6_fastpath=True, chunked=True)
        monkeypatch.setattr(mega, "is_950", lambda: True)
        monkeypatch.setattr(mega, "get_weight_prefetch_method", lambda: None)

        # 1) Prefill batch (num_prefills=1) must use split_gdn_projection
        layer_p, meta_p, _, qkvz_p, ba_p, _, out_p = _make_tp4_decode_fixture(16, num_prefills=1)
        split_called = []

        def _fake_split(qkvz, ba, qkv_d, z_d, hv_d):
            split_called.append(qkvz.shape[0])
            bh = ba.shape[-1] // 2
            return (
                qkvz[:, :qkv_d].contiguous(),
                qkvz[:, qkv_d : qkv_d + z_d].contiguous().view(qkvz.shape[0], -1, hv_d),
                ba[:, :bh].contiguous(),
                ba[:, bh:].contiguous(),
            )

        monkeypatch.setattr(mega, "split_gdn_projection", _fake_split)
        layer_p._forward_core = lambda *a, **kw: True
        ctx_p = types.SimpleNamespace(
            no_compile_layers={layer_p.prefix: layer_p},
            attn_metadata={layer_p.prefix: meta_p},
        )
        monkeypatch.setattr(mega, "get_forward_context", lambda: ctx_p)
        mega.ascend_gdn_core_with_projection(qkvz_p, ba_p, out_p, layer_p.prefix)
        assert split_called == [16]

        # 2) B=80 (> single_limit=64) must also use split_gdn_projection
        layer_80, meta_80, _, qkvz_80, ba_80, _, out_80 = _make_tp4_decode_fixture(80)
        layer_80._forward_core = lambda *a, **kw: True
        ctx_80 = types.SimpleNamespace(
            no_compile_layers={layer_80.prefix: layer_80},
            attn_metadata={layer_80.prefix: meta_80},
        )
        monkeypatch.setattr(mega, "get_forward_context", lambda: ctx_80)
        mega.ascend_gdn_core_with_projection(qkvz_80, ba_80, out_80, layer_80.prefix)
        assert split_called == [16, 80]
    finally:
        clear_ascend_config()


def test_phase3_strided_ab_compaction_and_phase4_double_buf_event_balance():
    """Verify exact Phase 3 strided a/b compaction & Phase 4 hardware event 1:1 pairing across B=2..64."""
    nv = 12
    aiv_cores = 56
    for batch in (2, 3, 17, 32, 36, 38, 40, 63, 64):
        fused = torch.arange(batch * 4120, dtype=torch.int32)
        a_strided = fused.as_strided((batch, nv), (4120, 1), 4108)
        b_strided = fused.as_strided((batch, nv), (4120, 1), 4096)
        a_flat_expected = a_strided.contiguous().view(-1)
        b_flat_expected = b_strided.contiguous().view(-1)

        total_heads = batch * nv
        heads_per_core = total_heads // aiv_cores
        extra = total_heads % aiv_cores

        for cid in range(aiv_cores):
            start = cid * heads_per_core + (cid if cid < extra else extra)
            count = heads_per_core + (1 if cid < extra else 0)
            if count == 0:
                continue
            # Mirror exact Phase 3 C++ segment gather
            first_b = start // nv
            last_b = (start + count - 1) // nv
            compacted_a, compacted_b = [], []
            for r in range(first_b, last_b + 1):
                seg_first = start if r == first_b else r * nv
                seg_last = (start + count) if r == last_b else (r + 1) * nv
                col_start = seg_first - r * nv
                seg_len = seg_last - seg_first
                assert 1 <= seg_len <= 64
                compacted_a.extend(a_strided[r, col_start : col_start + seg_len].tolist())
                compacted_b.extend(b_strided[r, col_start : col_start + seg_len].tolist())
            assert compacted_a == a_flat_expected[start : start + count].tolist()
            assert compacted_b == b_flat_expected[start : start + count].tolist()

            # Mirror exact Phase 4 DoubleBufSsmState hardware flag state machine under active/padded patterns
            for active_pat in (
                [True] * batch,
                [i < batch - 2 for i in range(batch)],
                [i % 2 == 0 for i in range(batch)],
            ):
                hw_flags = {}

                def _set(p1, p2, ev):
                    assert not hw_flags.get((p1, p2, ev), False), f"Double set_flag on {(p1, p2, ev)}!"
                    hw_flags[(p1, p2, ev)] = True

                def _wait(p1, p2, ev):
                    assert hw_flags.get((p1, p2, ev), False), f"Unmatched wait_flag on {(p1, p2, ev)}!"
                    hw_flags[(p1, p2, ev)] = False

                defer_norm = 1 < count <= 8
                m2_v = [False, False]
                st_m3 = [False, False]
                vz_v = [False, False]
                out_m3 = False
                zero_m3 = False

                def _prefetch(h_idx, slot_p):
                    if not active_pat[h_idx // nv]:
                        return
                    if st_m3[slot_p]:
                        _wait("MTE3", "MTE2", slot_p)
                        st_m3[slot_p] = False
                    if vz_v[slot_p]:
                        _wait("V", "MTE2", 4 + slot_p)
                        vz_v[slot_p] = False
                    _set("MTE2", "V", 2 + slot_p)
                    m2_v[slot_p] = True

                _prefetch(start, 0)
                for t in range(count):
                    h_idx = start + t
                    cur = t & 1
                    nxt = (t + 1) & 1
                    if not active_pat[h_idx // nv]:
                        if t + 1 < count:
                            _prefetch(h_idx + 1, nxt)
                        if not defer_norm:
                            if zero_m3:
                                _wait("MTE3", "V", 4)
                                zero_m3 = False
                            _set("V", "MTE3", 4)
                            _wait("V", "MTE3", 4)
                            _set("MTE3", "V", 4)
                            zero_m3 = True
                        continue
                    _set("MTE2", "V", 6)
                    _wait("MTE2", "V", 6)
                    _set("V", "MTE2", 6)
                    _wait("V", "MTE2", 6)
                    if m2_v[cur]:
                        _wait("MTE2", "V", 2 + cur)
                        m2_v[cur] = False
                    if t + 1 < count:
                        _prefetch(h_idx + 1, nxt)
                    _set("V", "MTE3", cur)
                    _wait("V", "MTE3", cur)
                    _set("MTE3", "MTE2", cur)
                    st_m3[cur] = True
                    if not defer_norm:
                        if out_m3:
                            _wait("MTE3", "V", 5)
                            out_m3 = False
                        _set("V", "MTE3", 5)
                        _wait("V", "MTE3", 5)
                        _set("MTE3", "V", 5)
                        out_m3 = True
                    _set("V", "MTE2", 4 + cur)
                    vz_v[cur] = True

                if m2_v[0]:
                    _wait("MTE2", "V", 2)
                if m2_v[1]:
                    _wait("MTE2", "V", 3)
                if st_m3[0]:
                    _wait("MTE3", "MTE2", 0)
                if st_m3[1]:
                    _wait("MTE3", "MTE2", 1)
                if vz_v[0]:
                    _wait("V", "MTE2", 4)
                if vz_v[1]:
                    _wait("V", "MTE2", 5)
                if out_m3:
                    _wait("MTE3", "V", 5)
                if zero_m3:
                    _wait("MTE3", "V", 4)

                assert all(not v for v in hw_flags.values()), f"Sticky hardware flags left: {hw_flags}"


def test_example_proxy_separates_prefill_http_from_kv_cache():
    repo_root = Path(__file__).resolve().parents[3]
    proxy_path = repo_root / "examples" / "disaggregated_prefill_v1" / "load_balance_proxy_server_example.py"
    spec = importlib.util.spec_from_file_location("example_proxy_v3", proxy_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sched = mod.SharedProxyScheduler(
        [("127.0.0.1", 18100), ("127.0.0.1", 18101), ("127.0.0.1", 18102), ("127.0.0.1", 18103)],
        [("127.0.0.1", 18200)],
    )
    picks = [sched.begin_request(10.0) for _ in range(4)]
    assert [p["port"] for p in picks] == [18100, 18101, 18102, 18103]
    k3 = mod.server_key("127.0.0.1", 18103)
    sched.prefillers[k3].active_kv_cache = 50.0
    sched.release_prefill_http(k3)
    assert sched.begin_request(10.0)["port"] == 18103
