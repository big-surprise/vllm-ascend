# SPDX-License-Identifier: Apache-2.0
"""Exact comparison with the installed CANN FlashAttn allocating interface."""

import gc

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention.flash_attn_v1 import get_flash_attn_ops
from vllm_ascend.ops.flash_attn import get_flash_attn_out_op


@pytest.fixture(autouse=True)
def npu_runtime():
    if not torch.npu.is_available():
        pytest.skip("NPU required")
    torch.npu.set_device(0)
    assert get_flash_attn_out_op() is not None
    torch.manual_seed(31203)
    yield
    torch.npu.synchronize()
    gc.collect()
    torch.npu.empty_cache()


def case(batch=1, head_dim=256, heads=6, kv_heads=1, length=129, dtype=torch.bfloat16, causal=False):
    flash, make_plan = get_flash_attn_ops()
    native = get_flash_attn_out_op()
    block_size = 128
    qlens = [1 + i % 3 if causal else 1 for i in range(batch)]
    lengths = [max(qlens[i], length - i * 3) for i in range(batch)]
    columns = (max(lengths) + block_size - 1) // block_size
    blocks = batch * columns + 3
    q = (torch.randn(sum(qlens), heads, head_dim) * 0.2).to(dtype).npu()
    k = (torch.randn(blocks, block_size, kv_heads, head_dim) * 0.2).to(dtype).npu()
    v = (torch.randn_like(k.cpu()) * 0.2).to(dtype).npu()
    table = torch.randperm(batch * columns, dtype=torch.int32).reshape(batch, columns).npu()
    cu = torch.tensor([0] + qlens, dtype=torch.int32).cumsum(0).to(torch.int32).npu()
    used = torch.tensor(lengths, dtype=torch.int32).npu()
    mask = torch.triu(torch.ones(2048, 2048, dtype=torch.int8), diagonal=1).npu() if causal else None
    plan_args = dict(
        cu_seqlens_q=cu,
        cu_seqlens_kv=None,
        seqused_q=None,
        seqused_kv=used,
        max_seqlen_q=max(qlens),
        max_seqlen_kv=-1,
        mask_mode=3 if causal else 0,
        win_left=-1,
        win_right=-1,
        layout_q="TND",
        layout_kv="PA_BBND",
        layout_out="TND",
    )
    plan = make_plan(heads, kv_heads, head_dim, **plan_args)
    kwargs = dict(
        plan_args,
        block_table=table,
        sinks=None,
        metadata=plan,
        softmax_scale=head_dim**-0.5,
        attn_mask=mask,
        return_softmax_lse=False,
    )
    # Nonzero storage offset and extra graph-padding rows must remain intact.
    backing = torch.full((q.size(0) + 3, heads, head_dim), -7, dtype=dtype, device="npu")
    out = backing[1 : 1 + q.size(0)]
    return dict(
        flash=flash,
        native=native,
        make_plan=make_plan,
        q=q,
        k=k,
        v=v,
        cu=cu,
        used=used,
        table=table,
        plan=plan,
        plan_args=plan_args,
        kwargs=kwargs,
        backing=backing,
        out=out,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        lengths=lengths,
        qlens=qlens,
    )


def assert_exact(actual, expected):
    a, b = actual.cpu(), expected.cpu()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    assert a.dtype == b.dtype
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), (
        (a.float() - b.float()).abs().max().item()
    )


def assert_guards(c):
    assert torch.all(c["backing"][0].cpu() == -7)
    assert torch.all(c["backing"][1 + c["q"].size(0) :].cpu() == -7)


CASES = [
    (1, 256, 6, 1, 1),
    (1, 256, 6, 1, 127),
    (1, 256, 6, 1, 128),
    (1, 256, 6, 1, 129),
    (2, 256, 12, 2, 2048),
    (4, 128, 12, 2, 4097),
    (8, 64, 6, 1, 1024),
    (3, 64, 6, 1, 257),
    (32, 256, 6, 1, 513),
    (1, 256, 6, 1, 32769),
]


@pytest.mark.parametrize("shape", CASES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_bitwise_output_and_guard_rows(shape, dtype):
    c = case(*shape, dtype=dtype)
    expected = c["flash"](c["q"], c["k"], c["v"], **c["kwargs"])[0]
    c["native"](c["q"], c["k"], c["v"], output=c["out"], **c["kwargs"])
    assert_exact(c["out"], expected)
    assert_guards(c)


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 32])
def test_causal_prefill(batch):
    c = case(batch=batch, causal=True, length=513)
    expected = c["flash"](c["q"], c["k"], c["v"], **c["kwargs"])[0]
    c["native"](c["q"], c["k"], c["v"], output=c["out"], **c["kwargs"])
    assert_exact(c["out"], expected)
    assert_guards(c)


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 32])
def test_graph_replay_refreshes_q_kv_lengths_and_page_table(batch):
    c = case(batch=batch, length=1024)

    def forward():
        c["plan"].copy_(c["make_plan"](c["heads"], c["kv_heads"], c["head_dim"], **c["plan_args"]))
        c["native"](c["q"], c["k"], c["v"], output=c["out"], **c["kwargs"])

    forward()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        forward()
    for iteration in range(8):
        c["q"].copy_((torch.randn(c["q"].shape) * 0.2).to(c["q"].dtype).npu())
        c["v"].mul_(0.99)
        c["used"].copy_(
            torch.tensor([1 + (iteration * 127 + i * 17) % 1024 for i in range(batch)], dtype=torch.int32).npu()
        )
        c["table"].copy_(c["table"].roll(1, dims=1))
        forward()
        expected = c["flash"](c["q"], c["k"], c["v"], **c["kwargs"])[0]
        c["out"].fill_(-7)
        graph.replay()
        torch.npu.synchronize()
        assert_exact(c["out"], expected)
        assert_guards(c)


def test_rejects_invalid_output_and_alias():
    c = case()
    bad_outputs = [
        c["q"],
        c["out"].float(),
        c["out"][:, :, :128],
        torch.empty((1, 256, 6), dtype=c["q"].dtype, device="npu").transpose(1, 2),
    ]
    for output in bad_outputs:
        with pytest.raises(RuntimeError):
            c["native"](c["q"], c["k"], c["v"], output=output, **c["kwargs"])


def test_schema_and_faketensor():
    c = case()
    args = (
        c["q"],
        c["k"],
        c["v"],
        c["out"],
        c["table"],
        c["cu"],
        c["used"],
        None,
        None,
        c["plan"],
        256**-0.5,
        0,
        -1,
        -1,
        1,
        -1,
    )
    torch.library.opcheck(
        torch.ops._C_ascend.flash_attn_out.default, args, test_utils=("test_schema", "test_faketensor")
    )


def test_deterministic_launch_matches_reference():
    previous = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        c = case(batch=2, length=4097)
        expected = c["flash"](c["q"], c["k"], c["v"], **c["kwargs"])[0]
        c["native"](c["q"], c["k"], c["v"], output=c["out"], **c["kwargs"])
        assert_exact(c["out"], expected)
    finally:
        torch.use_deterministic_algorithms(previous)


def test_graph_padding_query_boundaries():
    c = case(batch=4, length=256)
    c["plan_args"].update(max_seqlen_q=2, mask_mode=3)
    c["kwargs"].update(
        max_seqlen_q=2, mask_mode=3, attn_mask=torch.triu(torch.ones(2048, 2048, dtype=torch.int8), diagonal=1).npu()
    )

    def forward():
        c["plan"].copy_(c["make_plan"](c["heads"], c["kv_heads"], c["head_dim"], **c["plan_args"]))
        c["native"](c["q"], c["k"], c["v"], output=c["out"], **c["kwargs"])

    forward()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        forward()
    for boundaries in ([0, 1, 2, 2, 4], [0, 0, 1, 3, 4], [0, 1, 1, 2, 4]):
        c["cu"].copy_(torch.tensor(boundaries, dtype=torch.int32).npu())
        c["used"].copy_(torch.tensor([128, 129, 1, 2], dtype=torch.int32).npu())
        forward()
        expected = c["flash"](c["q"], c["k"], c["v"], **c["kwargs"])[0]
        c["out"].fill_(-7)
        graph.replay()
        torch.npu.synchronize()
        assert_exact(c["out"], expected)
        assert_guards(c)


@pytest.mark.parametrize("mode", ["direct", "old_extension", "strided_output", "output_dtype"])
def test_backend_output_contract(mode):
    from types import SimpleNamespace

    from vllm_ascend.attention.flash_attn_v1 import AscendFlashAttnImpl

    c = case(batch=2, length=257)
    impl = AscendFlashAttnImpl.__new__(AscendFlashAttnImpl)
    impl.num_heads = c["heads"]
    impl.head_size = c["head_dim"]
    impl.scale = c["head_dim"] ** -0.5
    impl.sinks = None
    impl.key_cache, impl.value_cache = c["k"], c["v"]
    impl._flash_attn_op = c["flash"]
    calls = []

    def direct(*args, **kwargs):
        calls.append(True)
        return c["native"](*args, **kwargs)

    impl._flash_attn_out_op = None if mode == "old_extension" else direct
    impl._flash_attn_step_lengths = lambda *_: (c["cu"], c["used"])
    impl._get_flash_attn_metadata = lambda *args, **kwargs: c["plan"]
    metadata = SimpleNamespace(
        causal=True,
        num_actual_tokens=2,
        num_reqs=2,
        max_query_len=1,
        query_start_loc_gpu=c["cu"],
        seq_lens_gpu=c["used"],
        block_tables=c["table"],
    )
    output = c["out"]
    if mode == "strided_output":
        output = torch.full((2, c["heads"], c["head_dim"] * 2), -7, dtype=c["q"].dtype, device="npu")[:, :, ::2]
    if mode == "output_dtype":
        output = c["out"].float()
    expected = c["flash"](c["q"], c["k"], c["v"], **c["kwargs"])[0].to(output.dtype)
    actual = impl.forward_impl(c["q"], None, None, (c["k"], c["v"]), metadata, output)
    assert actual is output
    assert_exact(actual, expected)
    assert bool(calls) == (mode == "direct")
