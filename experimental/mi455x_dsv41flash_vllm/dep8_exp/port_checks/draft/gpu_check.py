#!/usr/bin/env python3
"""GPU check of the gfx1250 draft-step port (one MI455X GPU, no server).

Part A  ops/swa_decode_meta.launch (what VLLM_DSV41_GFX1250_DRAFT_META=1 records
        in the DSpark FULL graph, and what VLLM_DSV41_GFX1250_DECODE_META=1 builds
        with) against the vLLM ops it replaces, on the same random batches:
        the DSpark draft block (5 rows a request, non-causal) and the target's
        causal decode rows. The results must be IDENTICAL (integers). Then the
        time of both.
Part B  the draft MoE's grouped GEMMs through aiter.fused_moe (16 experts of
        hidden 5120, intermediate 2304, MXFP4 weights, FP8 activations) with
        AITER's default tile (no row for 16 experts) and with the rows
        VLLM_DSV41_GFX1250_DRAFT_MOE_CONFIG=1 registers, on the same inputs:
        cosine / max error between the two, and the time of both.

It must run with the patched vLLM (gpu_check.sh applies the patches).
Prints one `RESULT <part> PASS|FAIL ...` line a part and `ALL PASS` at the end.
"""

import os
import sys
import time

import torch

DEV = torch.device("cuda:0")
WINDOW = 128  # sliding_window
N_SPEC = 5  # dspark_block_size
BLOCK_SIZE = int(os.environ.get("BLOCK_SIZE", "64"))
HIDDEN, INTER = 5120, 2304
ok_all = True


def result(part: str, ok: bool, text: str) -> None:
    global ok_all
    ok_all &= ok
    print(f"RESULT {part} {'PASS' if ok else 'FAIL'} {text}", flush=True)


def timed(fn, reps=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1e6


# --------------------------------------------------------------------- part A
def part_a() -> None:
    from vllm.models.deepseek_v41.amd.ops import swa_decode_meta as sdm
    from vllm.v1.attention.backends.mla import sparse_swa
    from vllm.v1.attention.backends.mla.sparse_swa import get_dspark_swa_index_width
    from vllm.v1.attention.ops.metadata import compute_token_to_req_indices
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        build_ragged_indices_from_dense,
    )

    nc_width = get_dspark_swa_index_width(WINDOW, N_SPEC)
    max_tokens = 4096
    max_reqs = 1024
    gen = torch.Generator().manual_seed(0)

    def batch(num_reqs: int, q: int, pad_rows: int):
        """`num_reqs` requests of `q` rows each; the last `pad_rows` rows are
        padding (slot -1), as a graph-padded batch has."""
        n = num_reqs * q
        prefix = torch.randint(0, 3000, (num_reqs,), generator=gen)
        prefix[0] = 0  # a request at its first token
        if num_reqs > 1:
            prefix[1] = WINDOW - 1
        seq_lens = (prefix + q).to(torch.int32)
        qsl = (torch.arange(num_reqs + 1) * q).to(torch.int32)
        blocks = int(seq_lens.max()) // BLOCK_SIZE + 1
        table = torch.randperm(num_reqs * blocks, generator=gen).view(num_reqs, blocks)
        slot = torch.arange(n, dtype=torch.int64)  # any slot >= 0 is "valid"
        if pad_rows:
            slot[n - pad_rows :] = -1
        replay = torch.zeros(max_reqs + 1, dtype=torch.int32)
        return (
            n,
            seq_lens.to(DEV),
            qsl.to(DEV),
            table.to(torch.int32).to(DEV),
            slot.to(DEV),
            replay.to(DEV),
        )

    def buffers(width: int):
        return dict(
            indices=torch.full((max_tokens, 1, width), -7, dtype=torch.int32, device=DEV),
            lens=torch.full((max_tokens,), -7, dtype=torch.int32, device=DEV),
            valid=torch.zeros(max_tokens, dtype=torch.bool, device=DEV),
            t2r=torch.zeros(max_tokens, dtype=torch.int32, device=DEV),
            ragged=torch.full((max_tokens * width,), -7, dtype=torch.int32, device=DEV),
            indptr=torch.full((max_tokens + 1,), -7, dtype=torch.int32, device=DEV),
            counts=torch.zeros(max_tokens, dtype=torch.int32, device=DEV),
        )

    def reference(b, n, seq_lens, qsl, table, slot, replay, noncausal, width):
        valid = b["valid"][:n]
        torch.ge(slot, 0, out=valid)
        compute_token_to_req_indices(qsl, b["t2r"], n, n)
        b["lens"][n:] = 0
        if noncausal:
            sparse_swa._COMPUTE_DSPARK_NONCAUSAL_SWA_INDICES_KERNEL(
                b["indices"], b["lens"], WINDOW, width, qsl, seq_lens, b["t2r"],
                valid, table, BLOCK_SIZE, num_tokens=n, token_offset=0,
            )  # fmt: skip
        else:
            sparse_swa._COMPUTE_SWA_INDICES_AND_LENS_KERNEL(
                b["indices"], b["lens"], WINDOW, width, b["lens"], b["lens"], qsl,
                seq_lens, b["t2r"], valid, table, BLOCK_SIZE, replay,
                num_tokens=n, token_offset=0,
            )  # fmt: skip
        ragged, indptr = build_ragged_indices_from_dense(
            b["indices"][:n].reshape(n, width), b["lens"][:n]
        )
        return ragged, indptr

    def fused(b, n, seq_lens, qsl, table, slot, replay, noncausal):
        compute_token_to_req_indices(qsl, b["t2r"], n, n)
        sdm.launch(
            slot, b["valid"][:n], b["indices"], b["lens"], b["ragged"], b["indptr"],
            b["counts"], qsl, seq_lens, b["t2r"], table, replay, n, WINDOW,
            BLOCK_SIZE, noncausal=noncausal,
        )  # fmt: skip

    cases = []
    for reqs in (1, 2, 6, 7, 13, 32, 33, 64, 128):
        cases.append(("draft", reqs, N_SPEC, True, nc_width))
    for reqs in (1, 5, 8, 9, 32, 33, 100, 128):
        cases.append(("target", reqs, 1, False, WINDOW))
    bad = 0
    times = {}
    for name, reqs, q, noncausal, width in cases:
        for pad in (0, q if reqs > 1 else 0):
            n, seq_lens, qsl, table, slot, replay = batch(reqs, q, pad)
            ref, new = buffers(width), buffers(width)
            ragged, indptr = reference(
                ref, n, seq_lens, qsl, table, slot, replay, noncausal, width
            )
            fused(new, n, seq_lens, qsl, table, slot, replay, noncausal)
            torch.cuda.synchronize()
            nnz = int(indptr[-1])
            lens = ref["lens"][:n]
            cols = torch.arange(width, device=DEV)[None, :]
            inside = cols < lens[:, None]
            checks = {
                "is_valid": torch.equal(ref["valid"][:n], new["valid"][:n]),
                "lens": torch.equal(ref["lens"], new["lens"]),
                # rows are compared inside their length, where the kernels read
                "indices": torch.equal(
                    torch.where(inside, ref["indices"][:n, 0], -1),
                    torch.where(inside, new["indices"][:n, 0], -1),
                ),
                "indptr": torch.equal(indptr, new["indptr"][: n + 1]),
                "ragged": torch.equal(ragged[:nnz], new["ragged"][:nnz]),
            }
            wrong = [k for k, v in checks.items() if not v]
            if wrong:
                bad += 1
                print(f"  A {name} reqs={reqs} rows={n} pad={pad}: DIFFERENT {wrong}")
            if pad == 0 and reqs in (32, 128):
                t_ref = timed(
                    lambda: reference(
                        ref, n, seq_lens, qsl, table, slot, replay, noncausal, width
                    )
                )
                t_new = timed(
                    lambda: fused(new, n, seq_lens, qsl, table, slot, replay, noncausal)
                )
                times[(name, reqs)] = (t_ref, t_new)
    for (name, reqs), (t_ref, t_new) in times.items():
        print(
            f"  A time {name} reqs={reqs}: vLLM ops {t_ref:.0f} us, "
            f"swa_decode_meta {t_new:.0f} us (eager, host + launch, one SWA group)"
        )
    result("A", bad == 0, f"{len(cases) * 2 - bad}/{len(cases) * 2} batches identical")


# --------------------------------------------------------------------- part B
def part_b() -> None:
    import aiter
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe
    from aiter.ops.flydsl import grouped_moe_gfx1250 as grouped
    from aiter.ops.flydsl.moe_common import GateMode
    from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

    from vllm.models.deepseek_v41.amd import gfx1250_draft

    experts, topk = 16, 3
    fp4, e8m0 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
    gen = torch.Generator(device=DEV).manual_seed(1)

    def rand_fp4(e, rows, cols):
        w = torch.randint(0, 256, (e, rows, cols // 2), dtype=torch.uint8,
                          device=DEV, generator=gen)  # fmt: skip
        s = torch.randint(118, 124, (e, rows, cols // 32), dtype=torch.uint8,
                          device=DEV, generator=gen)  # fmt: skip
        return w, s

    w13, w13_s = rand_fp4(experts, 2 * INTER, HIDDEN)
    w2, w2_s = rand_fp4(experts, HIDDEN, INTER)
    w13_s = w13_s.view(e8m0).view(-1, w13_s.shape[-1])
    w2_s = w2_s.view(e8m0).view(-1, w2_s.shape[-1])
    # AiterFlydslMxfp4Experts.prepare_mxfp4_weights
    w13 = moe_shuffle_weight(w13.view(fp4), experts, is_guinterleave=True, gate_up=True)
    w2 = moe_shuffle_weight(w2.view(fp4), experts, is_guinterleave=False, gate_up=False)
    w13_s = moe_shuffle_scale(w13_s, experts, is_guinterleave=True, gate_up=True)
    w2_s = moe_shuffle_scale(w2_s, experts, is_guinterleave=False, gate_up=False)
    w13.is_shuffled = True
    w2.is_shuffled = True

    def call(x, weights, ids):
        # AiterFlydslMxfp4Experts.apply for SiLU (FP8 activations, a8w4)
        return fused_moe(
            x, w13, w2, weights, ids, None, ActivationType.Silu, QuantType.per_1x32,
            False, w13_s, w2_s, None, None,
            dtype=torch.bfloat16, hidden_pad=0, intermediate_pad=0,
            swiglu_limit=0.0, gate_mode=GateMode.INTERLEAVE.value,
            quant_dtype_a=torch.float8_e4m3fn,
        )  # fmt: skip

    token_counts = [int(t) for t in os.environ.get("TOKENS", "40,150,640,2560,8192").split(",")]
    inputs = {}
    for m in token_counts:
        x = (torch.randn(m, HIDDEN, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
        ids = torch.stack(
            [torch.randperm(experts, device=DEV, generator=gen)[:topk] for _ in range(m)]
        ).to(torch.int32)
        weights = torch.rand(m, topk, device=DEV, generator=gen).to(torch.float32)
        inputs[m] = (x, weights, ids)

    def lookup(m):
        return grouped._find_grouped_config(
            token_num=grouped._get_padded_m(m), split_m=None, model_dim=HIDDEN,
            inter_dim=INTER, experts=experts, topk=topk,
            activation=ActivationType.Silu, dtype=torch.bfloat16,
            q_dtype_a=torch.float8_e4m3fn, q_dtype_w=fp4,
            quant_type=QuantType.per_1x32, ep_fused=False,
        )  # fmt: skip

    assert all(lookup(m) is None for m in token_counts), "AITER already has 16-expert rows"
    base, base_us = {}, {}
    for m, args in inputs.items():
        base[m] = call(*args).float().clone()
        base_us[m] = timed(lambda: call(*args), reps=30)

    os.environ[gfx1250_draft.DRAFT_MOE_CONFIG] = "1"
    added = gfx1250_draft.register_draft_moe_rows(experts, HIDDEN, INTER)
    print(f"  B registered {added} rows (aiter {getattr(aiter, '__version__', '?')})")
    ok = added > 0
    for m, args in inputs.items():
        row = lookup(m)
        if row is None:
            ok = False
            print(f"  B tokens={m}: no row after registration")
            continue
        out = call(*args).float()
        us = timed(lambda: call(*args), reps=30)
        finite = bool(torch.isfinite(out).all()) and bool(torch.isfinite(base[m]).all())
        cos = torch.nn.functional.cosine_similarity(
            out.flatten(), base[m].flatten(), dim=0
        ).item()
        err = (out - base[m]).abs().max().item()
        scale = base[m].abs().max().item()
        # The tile changes the order the products are summed in, not the
        # values: the two agree to bf16 rounding.
        good = finite and cos > 0.9999 and err <= 0.02 * max(scale, 1e-6)
        ok &= good
        print(
            f"  B tokens={m}: tile {row['tile_m']}x{row['tile_n']}x{row['tile_k']} "
            f"cos={cos:.6f} max_err={err:.4g} (max |out| {scale:.4g}) "
            f"default {base_us[m]:.0f} us, registered {us:.0f} us "
            f"({base_us[m] / us:.2f}x) {'ok' if good else 'DIFFERENT'}"
        )
    result("B", ok, "the registered rows compute what the default tile computes")


if __name__ == "__main__":
    parts = os.environ.get("PARTS", "A,B").split(",")
    print(f"device {torch.cuda.get_device_name(0)}", flush=True)
    for name, fn in (("A", part_a), ("B", part_b)):
        if name not in parts:
            continue
        try:
            fn()
        except Exception as err:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            result(name, False, f"raised {type(err).__name__}: {err}")
    print("ALL PASS" if ok_all else "SOME FAILED", flush=True)
    sys.exit(0 if ok_all else 1)
