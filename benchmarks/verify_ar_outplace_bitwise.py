#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Bit-equality check: out-of-place AR fast path vs the default in-place path.

Why this exists
---------------
``NPUCommunicator.all_reduce`` has two branches:

* the default one calls ``super().all_reduce()`` ->
  ``torch.distributed.all_reduce``, which reduces **in place** and returns
  the same tensor;
* the fast path issues a direct ``HcclAllReduce`` into a **fresh** receive
  buffer on the process group's collective stream.

Both are SUM reductions of the same values, but nothing guarantees they
accumulate in the same order -- and a different order means a different last
bit. With bf16 activations one ULP is ~0.78% of the value (bf16 keeps 8
significant bits, so the spacing at 1.0 is 2**-7), which is exactly the scale
that can flip an argmax and change a generated token.

This script answers the question directly instead of inferring it from an
end-to-end score: for the same input tensor, are the two branches' outputs
bit-identical?

What it measures
----------------
1. **Bit equality** -- compares raw bit patterns (``view(torch.int16)``),
   not ``torch.equal``: ``torch.equal`` reports ``-0.0 == 0.0`` and
   ``NaN != NaN``, either of which would hide a real difference.
2. **The noise floor** -- each branch is run **twice** on the same input. If
   a branch disagrees with *itself* between two calls, then HCCL's reduction
   order is not stable and any cross-branch difference is expected rather
   than evidence of a precision bug. This control is what makes the
   comparison meaningful; without it, "the two differ" proves nothing.
3. **Accuracy against an exact reference** -- the true sum is computed in
   float64 on the host (all-gather of the per-rank inputs, added in double
   precision). Both branches are scored against it. If they differ but score
   the same, the difference is reordering, not lost precision.
4. **Routing** -- ``should_use`` is checked for every payload against the
   production ceiling (1 MiB), so the size gate is verified on real
   hardware too, not just in unit tests.

Order-sensitive data
---------------------
Random data alone hides reordering: summing four random floats in any order
usually gives the same result. Two datasets are used instead.

* ``wide`` -- values spread over 2**-8..2**8, where a reordered sum starts
  to disagree.
* ``cancel`` -- a float32 pattern whose exact sum is ``1 + 3*2**-24`` while
  a different accumulation order rounds to ``1.0``. The measured spread is
  2 ULP in the float32 bit space, and it only shows up when the ranks add in
  a different sequence, so it is a sensitive probe of the reduction order.

Usage (on a 950DT node with torch + torch_npu, 4 NPUs)
-------------------------------------------------------
    torchrun --nproc_per_node=4 benchmarks/verify_ar_outplace_bitwise.py

The script imports ``vllm_ascend`` for the real ``HcclOutOfPlaceAllReduce``,
so run it from a checkout where the plugin is importable -- the same
environment that serves the model.

Verdict lines
-------------
    BIT-IDENTICAL   every case matched bit for bit -> the fast path cannot
                    change any number, so it cannot change a generated token.
    EQUIVALENT      the branches differ but score the same against the
                    float64 reference -> reordering only, no precision loss.
    REGRESSION      the fast path is measurably less accurate than the
                    default path -> a real bug, roll back.

The exit code is 0 for BIT-IDENTICAL / EQUIVALENT and 1 for REGRESSION, so
this can gate a CI job.
"""

import argparse
import contextlib
import os
import sys

import torch

try:
    import torch.distributed as dist
    import torch_npu  # noqa: F401
except ImportError:  # cpu-check mode on a dev box
    dist = None

# Measured per-all-reduce payloads for Qwen3.5-27B BF16 TP4, as reported by
# the fast path itself in the profile of the switched-on run:
#   decode  AR = 20 KiB x batch
#   prefill AR = 10 KiB x tokens
KIB = 1024
MIB = 1024 * 1024

# (label, payload bytes) -- decode sizes and the two prefill chunk sizes.
CASES = [
    ("decode B=1", 20 * KIB),
    ("decode B=8", 160 * KIB),
    ("decode B=32", 640 * KIB),
    ("prefill 2210tok", 2210 * 10 * KIB),  # 21.58 MiB
    ("prefill 7736tok", 7736 * 10 * KIB),  # 75.54 MiB
]

# Production ceiling from --additional-config allreduce_outplace_max_mb=1.0.
PROD_CEILING = 1 * MIB

# How many leading elements are compared against the float64 reference. The
# reduction is elementwise, so a slice is a valid sample of the accumulation
# behaviour -- and it keeps the host-side reference cheap for 75 MiB payloads.
REF_ELEMS = 4096

# Elements at the head of the "cancel" dataset (float32 only).
CANCEL_ELEMS = 64

# Stored mantissa bits per dtype (the implicit leading bit is not counted).
# The ULP at magnitude v is 2**(floor(log2(v)) - mantissa), so bf16 keeps 8
# significant bits (spacing 2**-7 at 1.0), fp16 keeps 11 (2**-10) and fp32
# keeps 24 (2**-23).
_MANTISSA_BITS = {
    torch.bfloat16: 7,
    torch.float16: 10,
    torch.float32: 23,
}

# How many ULPs of slack the accuracy comparison allows. A correctly rounded
# sum of 4 values is within 0.5 ULP of the exact result, but the two
# branches accumulate in different orders, so intermediate sums round
# differently: the observed spread is up to ~1.5 ULP (measured: one order
# lands on 0.5 ULP, another on 1.5 ULP, for the same exact sum). Two ULPs of
# slack covers that spread with room to spare, while a real loss of
# precision -- a wrong dtype or a truncated buffer -- would be off by orders
# of magnitude, not by ULPs.
_ULP_TOLERANCE = 2.0


def _make_input(numel, dtype, rank, device, kind):
    """Per-rank input; each rank contributes different values.

    Every rank derives its own data from its own seed, so no communication is
    needed to build the input and the ranks genuinely disagree -- a dataset
    where all ranks hold the same values would make the sum trivial and hide
    any ordering effect.
    """
    gen = torch.Generator(device="cpu").manual_seed(0xC0FFEE + rank)
    if kind == "wide":
        vals = torch.randn(numel, generator=gen, dtype=torch.float32)
        expo = torch.randint(-8, 8, (numel,), generator=gen, dtype=torch.float32)
        vals = vals * torch.pow(2.0, expo)
    else:  # "cancel"
        vals = torch.randn(numel, generator=gen, dtype=torch.float32) * 1e-3
        if rank == 0:
            vals[:CANCEL_ELEMS] = 1.0
        else:
            vals[:CANCEL_ELEMS] = 2.0**-24
    return vals.to(dtype).to(device)


def _bit_view(t):
    """Raw bit pattern, so -0.0/0.0 and NaN differences stay visible."""
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    if t.dtype in (torch.float16, torch.bfloat16):
        return t.view(torch.int16)
    raise ValueError(t.dtype)


def _bit_diff_count(a, b):
    """Number of elements whose bit patterns differ."""
    return int((_bit_view(a) != _bit_view(b)).sum().item())


def _ulp_gap(a, b):
    """(max ULP distance, sign-flip count) between two results.

    The ULP distance is measured in the *native* dtype's bit space, so for
    bf16 one ULP is ~0.78% of the value -- the number that decides whether an
    argmax can flip. Bit patterns of same-sign floats are monotonic as
    integers, so the integer difference is the ULP distance; a sign
    difference is counted separately because it is not an ULP step.
    """
    ba, bb = _bit_view(a), _bit_view(b)
    # A negative float has its sign bit set, so the two's-complement integer
    # view of it is negative -- the same test works for int16 and int32.
    sign_a = ba < 0
    sign_b = bb < 0
    flips = int((sign_a != sign_b).sum().item())
    # Compare only the same-sign pairs, where the integer order matches the
    # numeric order.
    same = sign_a == sign_b
    if not bool(same.any()):
        return 0, flips
    gap = (ba[same].long() - bb[same].long()).abs()
    return int(gap.max().item()), flips


def _reference_sum(slice_npu, world):
    """Exact (float64, host) sum of one element across all ranks.

    The collective computes an elementwise sum, so gathering the same slice
    from every rank and adding it in double precision on the host gives the
    mathematically correct answer to score both branches against.

    The gathered slices are returned as well: the ULP metric needs the
    magnitude of the *inputs*, not just of the result, to tell a rounding
    difference apart from a loss of precision.
    """
    gathered = [torch.empty_like(slice_npu) for _ in range(world)]
    dist.all_gather(gathered, slice_npu)
    acc = torch.zeros(slice_npu.numel(), dtype=torch.float64)
    for t in gathered:
        acc += t.cpu().double()
    return acc, gathered


def _all_ranks_agree(tensor, world):
    """Do all ranks hold bit-identical values in ``tensor``?

    An all-reduce must leave the same result on every rank. This is checked
    exactly -- not with a fingerprint -- by taking the MIN and the MAX of the
    bit patterns across the group: they are equal if and only if every rank
    holds the same bits.

    int32 is used on purpose: vllm_ascend patches ``torch.distributed.
    all_reduce`` for int64 into an all_gather+sum, which would defeat a
    MIN/MAX comparison.
    """
    bits = _bit_view(tensor).reshape(-1).to(torch.int32)
    lo = bits.clone()
    hi = bits.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    return bool(torch.equal(lo, hi))


def _err_in_ulps(result, ref, inputs, dtype):
    """Max error of ``result`` against ``ref``, in ULPs of ``dtype``.

    ``result`` is the reduced tensor (device, native dtype); ``ref`` is the
    float64 host reference; ``inputs`` holds the per-rank values that were
    summed.

    The ULP of a float at magnitude ``v`` is ``2**(floor(log2(|v|)) -
    mantissa_bits)``. The subtle part is *which* magnitude: the error of a
    summation is set by the magnitude of the intermediate partial sums, not
    by the magnitude of the final result. When the sum cancels
    catastrophically -- a wide-dynamic-range dataset can cancel a value of
    44.8 down to 0.083 -- the exact result is tiny while the accumulated
    rounding error stays at the scale of the inputs. Normalising by the
    *result* magnitude would then divide by a tiny denominator and report a
    huge ULP count for what is ordinary rounding: measured offline, a
    correctly rounded sum scored 32 ULP that way, and a mere change of
    summation order pushed it to 160 ULP, which the verdict rule would have
    mistaken for a REGRESSION.

    So the scale is ``max(|ref|, max|input|)`` per element: the magnitude the
    accumulation actually worked at. A correctly rounded sum then scores
    within ~1 ULP, and a pure reordering stays below the tolerance.
    """
    mantissa = _MANTISSA_BITS[dtype]
    got = result.float().cpu().double()
    diff = (got - ref).abs()
    # The accumulation scale: the largest magnitude that was actually added.
    # ``inputs`` is a list of per-rank slices of the same element range.
    scale = ref.abs().clone()
    for t in inputs:
        scale = torch.maximum(scale, t.cpu().double().abs())
    expo = torch.floor(torch.log2(scale.clamp_min(1e-300)))
    ulp = torch.pow(2.0, expo - mantissa)
    return float((diff / ulp).max().item())


def _global_max(flag, device):
    """MAX of a python bool across the group -> a rank-wide verdict."""
    t = torch.tensor([1.0 if flag else 0.0], dtype=torch.float32, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item() > 0.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtypes", default="bfloat16,float32", help="comma separated dtypes to test")
    parser.add_argument("--skip-prefill", action="store_true", help="only test the decode-sized payloads")
    args = parser.parse_args()

    if dist is None:
        print("torch_npu not available; this check must run on an NPU node.")
        return 1

    try:
        from vllm_ascend.distributed.device_communicators.hccl_outplace_ar import (
            HcclOutOfPlaceAllReduce,
            format_bytes,
        )
    except ImportError as exc:
        print(
            f"cannot import vllm_ascend ({exc}); run this from a checkout "
            "where the plugin is importable (the env that serves the model)."
        )
        return 1

    dist.init_process_group(backend="hccl")
    rank = int(os.environ.get("RANK", 0))
    world = dist.get_world_size()
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    group = dist.group.WORLD
    group_rank = dist.get_rank(group)

    if rank == 0:
        print(f"world={world} device={device}")
        print("comparing: default in-place torch.distributed.all_reduce vs out-of-place HcclOutOfPlaceAllReduce\n")

    # One handle on the process group's borrowed HCCL communicator. The
    # ceiling is lifted temporarily for the prefill payloads: in production
    # the 1 MiB ceiling keeps those on the default path, but the point here
    # is to compare the two *branches* on the same data, so the big payload
    # has to be pushed through the fast path once. (Building a second
    # instance would call get_hccl_comm_name(init_comm=True) twice, which
    # this script does not want to rely on being idempotent.)
    ar = HcclOutOfPlaceAllReduce.build(group=group, device=device, rank_in_group=group_rank, max_bytes=PROD_CEILING)
    if ar is None:
        print("fast path could not be built (HCCL accessors missing?) -- nothing to compare.")
        dist.destroy_process_group()
        return 1

    @contextlib.contextmanager
    def no_ceiling():
        """Temporarily lift the size ceiling."""
        saved = ar._max_bytes
        ar._max_bytes = None
        try:
            yield
        finally:
            ar._max_bytes = saved

    dtypes = [getattr(torch, d) for d in args.dtypes.split(",")]
    cases = [c for c in CASES if not args.skip_prefill or "prefill" not in c[0]]

    all_identical = True
    any_regression = False
    any_unstable = False
    cross_rank_bad = False

    for dtype in dtypes:
        for kind in ("wide", "cancel"):
            if kind == "cancel" and dtype != torch.float32:
                continue  # 2**-24 is not representable in bf16/fp16
            for label, nbytes in cases:
                itemsize = torch.tensor([], dtype=dtype).element_size()
                numel = nbytes // itemsize

                x = _make_input(numel, dtype, rank, device, kind)

                # --- routing decision on real hardware ---
                # Asked first, on a throwaway copy: should_use() accounts for
                # the call, so asking it on the tensor that is about to be
                # reduced would double-count it in the routing telemetry.
                # The decision itself depends only on dtype/size/layout, so
                # the copy decides exactly as the real tensor would.
                routed = ar.should_use(x.clone())
                expect_routed = nbytes <= PROD_CEILING

                # --- default path, run twice: the noise floor ---
                # The default path reduces *in place*, so the tensor handed
                # to it comes back changed; ``x`` is never reduced and
                # therefore serves as the pristine reference.
                a_in = x.clone()
                dist.all_reduce(a_in)
                torch.npu.synchronize()
                a1 = a_in
                a2 = x.clone()
                dist.all_reduce(a2)
                torch.npu.synchronize()
                # --- fast path, run twice ---
                # The fast path is out-of-place: the input must come back
                # untouched, and a fresh tensor carries the result.
                b_in = x.clone()
                with no_ceiling():
                    b1 = ar.all_reduce(b_in)
                    torch.npu.synchronize()
                    b2 = ar.all_reduce(x.clone())
                    torch.npu.synchronize()

                # Mutation semantics differ between the branches and both
                # matter: the default path leaves the caller's tensor
                # reduced, the fast path leaves it pristine and hands back a
                # new one. Upstream uses the return value, so both are
                # correct -- but a future change could silently flip one of
                # them, so assert the contract here.
                default_mutated = not bool(torch.equal(_bit_view(a_in), _bit_view(x)))
                fast_mutated = not bool(torch.equal(_bit_view(b_in), _bit_view(x)))

                same_default = not _bit_diff_count(a1, a2)
                same_fast = not _bit_diff_count(b1, b2)
                ndiff = _bit_diff_count(a1, b1)
                identical = ndiff == 0
                max_ulp, sign_flips = _ulp_gap(a1, b1)

                # --- accuracy against the float64 reference ---
                n = min(REF_ELEMS, numel)
                ref, ref_inputs = _reference_sum(x[:n].float(), world)

                # Error measured in ULPs of the dtype, at the magnitude the
                # accumulation actually worked at (see _err_in_ulps). This is
                # scale-free and immune to the near-zero blow-up a plain
                # relative error suffers from: an element whose sum almost
                # cancels has a meaningless relative error, but a perfectly
                # well-defined ULP distance. A correctly rounded result is
                # within 0.5 ULP of the exact sum, so both branches should
                # land within a small ULP count.
                err_default = _err_in_ulps(a1[:n], ref, ref_inputs, dtype)
                err_fast = _err_in_ulps(b1[:n], ref, ref_inputs, dtype)

                all_identical = all_identical and identical
                if not (same_default and same_fast):
                    any_unstable = True

                # Cross-rank agreement: an all-reduce must produce the SAME
                # value on every rank. If the two branches disagree across
                # ranks, the group is not actually reducing -- the result
                # would depend on which rank you asked, which is a
                # correctness bug far worse than a last-bit difference.
                if not _all_ranks_agree(a1, world):
                    any_regression = True
                    cross_rank_bad = True
                if not _all_ranks_agree(b1, world):
                    any_regression = True
                    cross_rank_bad = True
                # A regression is the fast path being less accurate than the
                # default path. Both errors are already in ULPs, so the
                # tolerance is a plain ULP count: a reordering can move the
                # result by one ULP (each branch is within half a ULP of the
                # exact sum and they round to different neighbours), and one
                # more ULP of slack covers that. A real loss of precision --
                # a wrong dtype, a truncated buffer -- would be off by
                # orders of magnitude, not by ULPs.
                if err_fast > err_default + _ULP_TOLERANCE:
                    any_regression = True
                if routed != expect_routed:
                    any_regression = True
                # The fast path is out-of-place by contract: it must NOT
                # modify its input. If it did, the caller's tensor would
                # already hold a reduced value and any later use of the
                # original would be wrong.
                if fast_mutated:
                    any_regression = True
                # And the default path is in-place by contract.
                if not default_mutated:
                    any_regression = True

                if rank == 0:
                    tag = "same" if identical else f"DIFF({ndiff})"
                    print(
                        f"  {str(dtype):<16} {kind:<7} {label:<16} "
                        f"{format_bytes(nbytes):>12}  {tag:<14} "
                        f"ulp<={max_ulp} flips={sign_flips} "
                        f"noise[def x2]={'ok' if same_default else 'UNSTABLE':<8} "
                        f"noise[fast x2]={'ok' if same_fast else 'UNSTABLE':<8} "
                        f"ulp_err def={err_default:.2f} fast={err_fast:.2f} "
                        f"routed={routed} (expect {expect_routed}) "
                        f"inplace[def={default_mutated} fast={fast_mutated}]"
                    )

    # The verdict must hold on every rank, not just rank 0: a per-rank
    # difference in the result is itself a finding.
    if _global_max(not all_identical, device):
        all_identical = False
    if _global_max(any_regression, device):
        any_regression = True
    if _global_max(any_unstable, device):
        any_unstable = True
    if _global_max(cross_rank_bad, device):
        cross_rank_bad = True

    if rank == 0:
        print()
        if any_unstable:
            print(
                "  WARNING: a branch did not reproduce its own result "
                "across two consecutive calls. HCCL's reduction order is "
                "not stable for these payloads, so a cross-branch "
                "difference is NOT evidence of a precision bug."
            )
        if cross_rank_bad:
            print(
                "  ERROR: the ranks do NOT agree on the reduced value. An "
                "all-reduce must return the same bits everywhere; this is a "
                "correctness bug, not a precision nuance."
            )
        if any_regression:
            print(
                "\nVERDICT: REGRESSION -- the fast path is measurably less "
                "accurate than the default path, or the size gate routed "
                "the wrong way. Roll back."
            )
        elif all_identical:
            print(
                "\nVERDICT: BIT-IDENTICAL -- both branches produced the "
                "exact same bits for every payload tested, on every rank. "
                "The fast path cannot change any number, so it cannot "
                "change a generated token."
            )
        else:
            print(
                "\nVERDICT: EQUIVALENT -- the branches differ in the last "
                "bit(s) but score the same against the float64 reference, "
                "i.e. the difference is reduction order, not lost "
                "precision. Expect no systematic accuracy change."
            )

    dist.destroy_process_group()
    return 1 if any_regression else 0


if __name__ == "__main__":
    sys.exit(main())
