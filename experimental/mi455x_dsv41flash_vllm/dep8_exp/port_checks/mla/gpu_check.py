"""GPU check of the gfx1250 sparse MLA switches (port-mla), at DeepSeek-V4.1-Flash's shapes
(64 heads, head dim 512 = 448 + 64 RoPE, window 128, top-k 512), on synthetic caches. One GPU,
no server. Run through gpu_check.sh.

What it compares (every comparison prints one CHECK line; TIME lines are informational):
  decode, rows 1 / 32 / 256 and a ragged batch of 32:
    A  today: the single-pass Triton kernel over V4 (584 B) records, bf16 Q
    B  VLLM_DSV41_GFX1250_MLA_SPLITK=1: split-K partial + reduce, with and without the fused
       inverse RoPE                                   -> against A and against a torch reference
    C  VLLM_DSV41_GFX1250_MLA_AITER=1: aiter OPUS mla_sparse_prefill_v41 over V4.1 (528 B)
       records, MXFP8 Q                               -> against a torch reference computed from
       the same quantized Q and records (tight), and against A (loose: different quantization)
  prefill, one chunk of 8192 tokens:
    D  today: Triton attention over the gathered bf16 keys
    E  VLLM_DSV41_GFX1250_MLA_PREFILL_OPUS=1: aiter OPUS a16w16 over the same keys -> against D
    F  VLLM_DSV41_GFX1250_MLA_AITER=1: OPUS v41 in place                -> as C
  the writers of the V4.1 record on this build (the C++ sliding-window insert and the Triton
  compressed insert) against the V4 record of the same rows.

The last line is "RESULT: PASS" or "RESULT: FAIL (...)".
"""
import os
import time
import traceback

import torch

DEV = "cuda"
H, D, NOPE, ROPE, WINDOW, TOPK = 64, 512, 448, 64, 128, 512
SCALE = 1.0 / (D**0.5)
BS = 32  # records a block in both caches
COMP_BLOCKS, SWA_BLOCKS = 2048, 1024
PC, PS = COMP_BLOCKS * BS, SWA_BLOCKS * BS
DECODE_ROWS = [int(x) for x in os.environ.get("ROWS", "1,32,256").split(",")]
PREFILL_TOKENS = int(os.environ.get("PREFILL", 8192))
REPS = int(os.environ.get("REPS", 10))
# a kernel against the torch reference of its own inputs: bf16 output rounding and the order of
# the fp32 sums are all that differ
TIGHT_COS, TIGHT_REL = 0.9999, 0.02
# two quantizations of the same rows (bf16 Q + V4 records against MXFP8 Q + V4.1 records)
LOOSE_COS = 0.98

import vllm._custom_ops  # noqa: F401,E402  (loads torch.ops._C)
from vllm.models.deepseek_v41.amd import gfx1250_mla as g  # noqa: E402
from vllm.models.deepseek_v41.common.ops.cache_utils import (  # noqa: E402
    dequantize_and_gather_k_cache,
    quantize_and_insert_k_cache,
)
from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (  # noqa: E402
    rope_quant_insert,
)
from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops  # noqa: E402

results: list[tuple[str, bool]] = []


def sync():
    torch.cuda.synchronize()


def check(name, got, want, cos_min, rel_max=None):
    got, want = got.float().flatten(), want.float().flatten()
    finite = bool(torch.isfinite(got).all())
    cos = float(torch.nn.functional.cosine_similarity(got, want, dim=0))
    err = float((got - want).abs().max())
    rel = err / max(float(want.abs().max()), 1e-30)
    ok = finite and cos >= cos_min and (rel_max is None or rel <= rel_max)
    limit = f"cos>={cos_min}" + ("" if rel_max is None else f" rel<={rel_max}")
    print(
        f"CHECK {name}: cos={cos:.6f} max_abs_err={err:.4g} rel={rel:.4g} "
        f"finite={finite} [{limit}] {'PASS' if ok else 'FAIL'}",
        flush=True,
    )
    results.append((name, ok))
    return ok


def section(name, fn):
    try:
        fn()
    except Exception:
        print(f"CHECK {name}: raised FAIL", flush=True)
        traceback.print_exc()
        results.append((name, False))


def timed(name, fn, reps=REPS):
    for _ in range(2):
        fn()
    sync()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    sync()
    ms = (time.perf_counter() - t) * 1e3 / reps
    print(f"TIME  {name}: {ms:.3f} ms", flush=True)
    return ms


# ---- synthetic caches --------------------------------------------------------

gen = torch.Generator(device=DEV).manual_seed(1234)


def randn(*shape):
    return torch.randn(shape, device=DEV, generator=gen)


k_comp = randn(PC, D).to(torch.bfloat16)
k_swa = randn(PS, D).to(torch.bfloat16)
sink = (randn(H) * 0.5).float().contiguous()
cos_sin = torch.cat((torch.cos(a := randn(4096, ROPE // 2) * 3), torch.sin(a)), dim=1)
cos_sin = cos_sin.float().contiguous()

# V4 (584 B): a block's data rows, then its scale rows; contiguous blocks
comp4 = torch.zeros((COMP_BLOCKS, BS, 584), dtype=torch.uint8, device=DEV)
swa4 = torch.zeros((SWA_BLOCKS, BS, 584), dtype=torch.uint8, device=DEV)
# V4.1 (528 B), laid out as vLLM lays a cache group out: one buffer of physical blocks, each
# holding the sliding-window page, the compressed page and 4 records of other pages
BLOCK41 = (BS + BS + 4) * g.RECORD
buf41 = torch.zeros((COMP_BLOCKS * BLOCK41,), dtype=torch.uint8, device=DEV)
swa41 = torch.as_strided(buf41, (SWA_BLOCKS, BS, g.RECORD), (BLOCK41, g.RECORD, 1), 0)
comp41 = torch.as_strided(
    buf41, (COMP_BLOCKS, BS, g.RECORD), (BLOCK41, g.RECORD, 1), BS * g.RECORD
)

slots_c = torch.arange(PC, device=DEV, dtype=torch.int64)
slots_s = torch.arange(PS, device=DEV, dtype=torch.int64)
quantize_and_insert_k_cache(k_comp, comp4, slots_c, BS, bytes_per_token=584)
quantize_and_insert_k_cache(k_swa, swa4, slots_s, BS, bytes_per_token=584)
quantize_and_insert_k_cache(k_comp, comp41, slots_c, BS, bytes_per_token=528)
quantize_and_insert_k_cache(k_swa, swa41, slots_s, BS, bytes_per_token=528)
sync()


def gather(cache, rows, blocks):
    """Every record of `cache` as bf16 rows, through vLLM's gather kernel."""
    out = torch.zeros((1, rows, D), dtype=torch.bfloat16, device=DEV)
    dequantize_and_gather_k_cache(
        out,
        cache,
        seq_lens=torch.tensor([rows], dtype=torch.int32, device=DEV),
        gather_lens=None,
        block_table=torch.arange(blocks, dtype=torch.int32, device=DEV)[None],
        block_size=BS,
        offset=0,
        use_fnuz=False,
        max_gather_len=rows,
    )
    return out[0]


rows4_c, rows4_s = gather(comp4, PC, COMP_BLOCKS), gather(swa4, PS, SWA_BLOCKS)
rows41_c = g.dequantize_records(comp41.reshape(PC, g.RECORD))
rows41_s = g.dequantize_records(swa41.reshape(PS, g.RECORD))


def caches():
    check("V4 records hold the rows (448 e4m3 + 64 bf16)", rows4_c, k_comp, 0.999)
    check("V4.1 records hold the rows (512 e4m3)", rows41_c, k_comp, 0.999)
    # vLLM's V4.1 gather kernel against this module's decode of the same bytes
    check(
        "V4.1 gather kernel == dequantize_records",
        gather(comp41, PC, COMP_BLOCKS),
        rows41_c,
        TIGHT_COS,
        1e-3,
    )
    p = g.planes(comp41)
    rows = g.slots_to_rows(slots_c.to(torch.int32), p)
    want = g.slots_to_rows_reference(slots_c.to(torch.int32), p)
    ok = bool((rows == want).all()) and p.block_rows == BS + BS + 4
    print(f"CHECK slots -> rows kernel == reference: {'PASS' if ok else 'FAIL'}")
    results.append(("slots -> rows", ok))
    data = p.data.view(torch.uint8)[rows.long()]
    ok = bool((data == comp41.reshape(PC, g.RECORD)[:, :D]).all())
    print(f"CHECK the data plane addresses every record: {'PASS' if ok else 'FAIL'}")
    results.append(("data plane", ok))


section("caches", caches)

# ---- reference ---------------------------------------------------------------


def reference(q32, rows_c, topk, topk_len, rows_s, swa, swa_len):
    """fp32 sparse attention with the sink in the denominator; lists are dense
    [T, K] with a length a row."""
    out = torch.empty(q32.shape, dtype=torch.float32, device=DEV)
    step = 32
    for s in range(0, q32.shape[0], step):
        e = min(s + step, q32.shape[0])
        keys = torch.cat((rows_c[topk[s:e].clamp_min(0)], rows_s[swa[s:e].clamp_min(0)]), 1)
        live = torch.cat(
            (
                torch.arange(topk.shape[1], device=DEV)[None] < topk_len[s:e, None],
                torch.arange(swa.shape[1], device=DEV)[None] < swa_len[s:e, None],
            ),
            1,
        )
        logits = torch.einsum("thd,tkd->thk", q32[s:e], keys.float()) * SCALE
        logits = logits.masked_fill(~live[:, None, :], float("-inf"))
        m = torch.maximum(logits.amax(-1), sink[None])
        w = torch.exp(logits - m[..., None])
        denom = w.sum(-1) + torch.exp(sink[None] - m)
        out[s:e] = torch.einsum("thk,tkd->thd", w, keys.float()) / denom[..., None]
    return out


def lists(num, ragged):
    topk = torch.randint(0, PC, (num, TOPK), device=DEV, generator=gen, dtype=torch.int32)
    swa = torch.randint(0, PS, (num, WINDOW), device=DEV, generator=gen, dtype=torch.int32)
    if ragged:
        topk_len = torch.randint(0, TOPK + 1, (num,), device=DEV, generator=gen)
        swa_len = torch.randint(1, WINDOW + 1, (num,), device=DEV, generator=gen)
        topk_len[0], swa_len[0] = 0, 1  # the shortest row a request can have
    else:
        topk_len = torch.full((num,), TOPK, device=DEV)
        swa_len = torch.full((num,), WINDOW, device=DEV)
    topk_len, swa_len = topk_len.to(torch.int32), swa_len.to(torch.int32)

    def pack(dense, lens):
        live = torch.arange(dense.shape[1], device=DEV)[None] < lens[:, None]
        indptr = torch.zeros(num + 1, dtype=torch.int32, device=DEV)
        indptr[1:] = torch.cumsum(lens, 0)
        dense = torch.where(live, dense, torch.full_like(dense, -1))
        return dense, dense[live].contiguous(), indptr

    topk, topk_flat, topk_ptr = pack(topk, topk_len)
    swa, swa_flat, swa_ptr = pack(swa, swa_len)
    return topk, topk_len, topk_flat, topk_ptr, swa, swa_len, swa_flat, swa_ptr


def rotate(o, positions):
    o = o.clone()
    ops.rocm_inverse_rope_rows_(o, positions, cos_sin, ROPE)
    return o


def decode_v4(q, L, splitk, positions=None):
    """`rocm_sparse_attn_decode` as the layer calls it; returns the output and how many rows
    came back rotated."""
    topk, topk_len, topk_flat, topk_ptr, swa, swa_len, swa_flat, swa_ptr = L
    ops._GFX1250_MLA_SPLITK = splitk
    out = torch.empty(q.shape, dtype=torch.bfloat16, device=DEV)
    rotated = ops.rocm_sparse_attn_decode(
        q=q,
        kv_cache=comp4,
        swa_k_cache=swa4,
        swa_only=False,
        topk_indices=None,
        topk_lens=topk_len,
        swa_indices=swa,
        swa_lens=swa_len,
        swa_ragged_indices=swa_flat,
        swa_ragged_indptr=swa_ptr,
        topk_ragged_indices=topk_flat,
        topk_ragged_indptr=topk_ptr,
        attn_sink=sink,
        scale=SCALE,
        head_dim=D,
        nope_head_dim=NOPE,
        rope_head_dim=ROPE,
        output=out,
        inv_rope_positions=positions,
        inv_rope_cos_sin_cache=None if positions is None else cos_sin,
    )
    ops._GFX1250_MLA_SPLITK = False
    return out, rotated


def opus_v41(q, L):
    _, _, topk_flat, topk_ptr, _, _, swa_flat, swa_ptr = L
    out = torch.empty(q.shape, dtype=torch.bfloat16, device=DEV)
    g.sparse_mla(q, out, swa41, swa_flat, swa_ptr, comp41, topk_flat, topk_ptr, sink, SCALE)
    return out


def q_as_the_kernel_reads_it(q):
    data, scale = g.quantize_q(q)
    want_scaled, want_bits = g.quantize_q_reference(q)
    ok = bool((scale == want_bits).all()) and bool(
        (data.view(torch.uint8) == want_scaled.to(torch.float8_e4m3fn).view(torch.uint8)).all()
    )
    print(f"CHECK MXFP8 Q kernel == reference ({q.shape[0]} rows): {'PASS' if ok else 'FAIL'}")
    results.append(("MXFP8 Q", ok))
    return data.float() * torch.exp2(scale.float() - 127.0).repeat_interleave(32, dim=-1)


def decode(num, ragged):
    tag = f"decode {num} rows" + (" ragged" if ragged else "")
    q = randn(num, H, D).to(torch.bfloat16)
    positions = torch.randint(0, 4096, (num,), device=DEV, generator=gen)
    L = lists(num, ragged)
    topk, topk_len, _, _, swa, swa_len, _, _ = L
    os.environ[g.ENV_CHECK] = "1"

    a, rot = decode_v4(q, L, splitk=False)
    assert rot == 0, rot
    ref4 = reference(q.float(), rows4_c, topk.long(), topk_len, rows4_s, swa.long(), swa_len)
    check(f"{tag}: A today's kernel vs reference", a, ref4, TIGHT_COS, TIGHT_REL)

    b, rot = decode_v4(q, L, splitk=True)
    assert rot == 0, rot
    check(f"{tag}: B split-K vs reference", b, ref4, TIGHT_COS, TIGHT_REL)
    check(f"{tag}: B split-K vs A", b, a, TIGHT_COS, TIGHT_REL)
    b_rot, rot = decode_v4(q, L, splitk=True, positions=positions)
    assert rot == num, rot
    check(f"{tag}: B split-K + fused inverse RoPE vs rotate(A)", b_rot, rotate(a, positions),
          TIGHT_COS, TIGHT_REL)

    c = opus_v41(q, L)
    ref41 = reference(q_as_the_kernel_reads_it(q), rows41_c, topk.long(), topk_len,
                      rows41_s, swa.long(), swa_len)
    check(f"{tag}: C OPUS v41 vs reference", c, ref41, TIGHT_COS, TIGHT_REL)
    check(f"{tag}: C OPUS v41 vs A (other quantization)", c, a, LOOSE_COS)
    check(f"{tag}: quantization alone, reference v41 vs reference v4", ref41, ref4, LOOSE_COS)
    os.environ[g.ENV_CHECK] = "0"
    if ragged:
        return

    out = torch.empty_like(a)

    def today():
        o, _ = decode_v4(q, L, splitk=False)
        ops.rocm_inverse_rope_rows_(o, positions, cos_sin, ROPE)

    def splitk():
        decode_v4(q, L, splitk=True, positions=positions)

    def opus():
        o = opus_v41(q, L)
        ops.rocm_inverse_rope_rows_(o, positions, cos_sin, ROPE)

    from aiter.ops.mla_sparse_prefill import mla_sparse_prefill_v41

    qd, qs = g.quantize_q(q)
    pc, ps = g.planes(comp41), g.planes(swa41)
    rc, rs = g.slots_to_rows(L[2], pc), g.slots_to_rows(L[6], ps)

    def opus_kernel():
        mla_sparse_prefill_v41(qd, qs, pc.data, pc.scale, rc, L[3], ps.data, ps.scale, rs, L[7],
                               sink, SCALE, out=out)

    t_a = timed(f"{tag}: A today (single pass, copy, inverse RoPE)", today)
    t_b = timed(f"{tag}: B split-K with the fused inverse RoPE", splitk)
    t_c = timed(f"{tag}: C OPUS v41 (Q quant, kernel, inverse RoPE)", opus)
    t_k = timed(f"{tag}: C OPUS v41 kernel alone", opus_kernel)
    print(f"TIME  {tag}: A/B = {t_a / t_b:.2f}x, A/C = {t_a / t_c:.2f}x "
          f"(C kernel alone {t_k:.3f} ms)", flush=True)


def prefill(num):
    tag = f"prefill {num} tokens"
    q = randn(num, H, D).to(torch.bfloat16)
    L = lists(num, False)
    topk, topk_len, _, _, swa, swa_len, _, _ = L
    # the gathered workspace of one request: its compressed rows, then its window rows
    kv = torch.cat((rows4_c, rows4_s), 0).contiguous()
    dense = torch.cat((topk, swa + PC), 1).contiguous()
    lens = torch.full((num,), TOPK + WINDOW, dtype=torch.int32, device=DEV)

    def attention(opus):
        ops._GFX1250_MLA_PREFILL_OPUS = opus
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=DEV)
        ops.rocm_sparse_attn_prefill(
            q=q, kv=kv.view(-1, 1, D), indices=dense, topk_length=lens, scale=SCALE,
            head_dim=D, nope_head_dim=NOPE, rope_head_dim=ROPE, attn_sink=sink, output=out,
        )
        ops._GFX1250_MLA_PREFILL_OPUS = False
        return out

    d = attention(False)
    ref4 = reference(q.float(), rows4_c, topk.long(), topk_len, rows4_s, swa.long(), swa_len)
    check(f"{tag}: D today's Triton attention vs reference", d, ref4, TIGHT_COS, TIGHT_REL)
    e = attention(True)
    check(f"{tag}: E OPUS a16w16 vs reference", e, ref4, TIGHT_COS, TIGHT_REL)
    check(f"{tag}: E OPUS a16w16 vs D", e, d, TIGHT_COS, TIGHT_REL)
    f = opus_v41(q, L)
    ref41 = reference(q_as_the_kernel_reads_it(q), rows41_c, topk.long(), topk_len,
                      rows41_s, swa.long(), swa_len)
    check(f"{tag}: F OPUS v41 in place vs reference", f, ref41, TIGHT_COS, TIGHT_REL)
    check(f"{tag}: F OPUS v41 in place vs D (other quantization)", f, d, LOOSE_COS)

    reps = max(3, REPS // 3)
    t_g = timed(f"{tag}: gather of {PC + PS} V4 records to bf16 (today, every layer)",
                lambda: (gather(comp4, PC, COMP_BLOCKS), gather(swa4, PS, SWA_BLOCKS)), reps)
    t_d = timed(f"{tag}: D Triton attention", lambda: attention(False), reps)
    t_e = timed(f"{tag}: E OPUS a16w16 attention", lambda: attention(True), reps)
    t_f = timed(f"{tag}: F OPUS v41 in place (Q quant + kernel, no gather)",
                lambda: opus_v41(q, L), reps)
    print(f"TIME  {tag}: D/E = {t_d / t_e:.2f}x, (gather + D)/F = {(t_g + t_d) / t_f:.2f}x; "
          f"the gather is {(PC + PS) / t_g:.0f} records/ms and grows with the context",
          flush=True)


def writers():
    """The V4.1 record as this build's writers produce it, against their V4 record."""
    num = 4096
    kv = randn(num, D).to(torch.bfloat16)
    positions = torch.randint(0, 4096, (num,), device=DEV, generator=gen)
    slots = torch.randperm(PS, device=DEV, generator=gen)[:num]

    def swa_insert(cache, mxfp8, table):
        cache.zero_()
        torch.ops._C.fused_deepseek_v4_kv_rope_insert(
            kv, cache, slots, positions, table, BS, None, mxfp8
        )
        sync()

    done = False
    for table in (cos_sin, cos_sin.to(torch.bfloat16)):
        try:
            v4 = torch.zeros_like(swa4)
            swa_insert(v4, False, table)
            v41 = torch.as_strided(torch.zeros_like(buf41), swa41.shape, swa41.stride(), 0)
            swa_insert(v41, True, table)
            done = True
            break
        except Exception as e:  # the op's dtype of the table is not known here
            print(f"      (fused_deepseek_v4_kv_rope_insert with a {table.dtype} table: {e})")
    if not done:
        raise RuntimeError("fused_deepseek_v4_kv_rope_insert took neither table dtype")
    got4 = gather(v4, PS, SWA_BLOCKS)[slots]
    got41 = g.dequantize_records(v41.reshape(PS, g.RECORD))[slots]
    check("C++ sliding-window insert: V4.1 record vs V4 record", got41, got4, 0.999)
    check("C++ sliding-window insert: NoPE dims are the input", got41[:, :NOPE], kv[:, :NOPE],
          0.999)

    # compressed insert (Triton), ratio 1: every position publishes
    cslots = torch.randperm(PC, device=DEV, generator=gen)[:num]
    c4, c41 = torch.zeros_like(comp4), torch.as_strided(
        torch.zeros_like(buf41), comp41.shape, comp41.stride(), BS * g.RECORD
    )
    table = cos_sin
    rope_quant_insert(kv.contiguous(), positions, table, c4, cslots, 1)
    rope_quant_insert(kv.contiguous(), positions, table, c41, cslots, 1)
    sync()
    got4 = gather(c4, PC, COMP_BLOCKS)[cslots]
    got41 = g.dequantize_records(c41.reshape(PC, g.RECORD))[cslots]
    check("Triton compressed insert: V4.1 record vs V4 record", got41, got4, 0.999)


print(f"device {torch.cuda.get_device_name(0)}; rows {DECODE_ROWS}; prefill {PREFILL_TOKENS}; "
      f"V4.1 block stride {BLOCK41} B = {BLOCK41 // g.RECORD} records", flush=True)
for n in DECODE_ROWS:
    section(f"decode {n} rows", lambda n=n: decode(n, False))
section("decode 32 rows ragged", lambda: decode(32, True))
section(f"prefill {PREFILL_TOKENS} tokens", lambda: prefill(PREFILL_TOKENS))
section("writers", writers)

failed = [name for name, ok in results if not ok]
print(f"{len(results) - len(failed)} of {len(results)} checks passed")
print("RESULT: PASS" if not failed else "RESULT: FAIL (" + "; ".join(failed) + ")")
