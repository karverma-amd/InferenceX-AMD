"""GPU check of the gfx1250 scorers of the natural MXFP4 indexer K cache (rocm_gfx1250_mxfp4_indexer, the switches
VLLM_DSV41_GFX1250_INDEXER_NATIVE and VLLM_DSV41_GFX1250_INDEXER_CANDIDATES) against vLLM's regular path on the same
random cache, queries and weights, at DeepSeek-V4.1-Flash's index shapes (32 heads of 128, top 512, 2048 candidate
blocks of 8 keys, --max-model-len 1048576, --block-size 64, 6 rows a request). One GPU, no server, no model weights:
`./gpu_check.sh` runs it in the image over the port's tree.

Per (rows, context) and kind of index layer it prints the logits' error against the regular path's and against a
float64 reference, the overlap of the two top-512 index sets, and the time of both paths. Kinds:
  full/2      layers 2, 8, 14: every key of the context, compress ratio 2 (32-key blocks)
  full/1+src  layer 20: every key, ratio 1 (64-key blocks), and the candidate blocks it publishes
  consumer    layers 24..36: the top-512 within the candidate blocks (regular: dense logits masked to them)
  prefill     a prefill chunk's rows of a consumer layer (regular: K gather, aiter's FP8 MQA logits, mask)

Environment: ROWS=1,32,256  CTX=4096,65536,524288 (tokens)  REPS=5  PREFILL=1  AITER_TOPK=0 (1: also time aiter's
top_k_per_row_decode on the same logits, informational)  DRY=1 (CPU, Triton's interpreter, tiny shapes: only checks
that this script runs; the regular path is then a torch reference).
"""
import os
import sys
import time
import types

DRY = os.environ.get("DRY", "0") == "1"
if DRY:
    os.environ["TRITON_INTERPRET"] = "1"
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

from vllm.v1.attention.ops import rocm_gfx1250_mxfp4_indexer as idx  # noqa: E402

# The check calls the port's code as the server would with both switches on.
idx.NATIVE = idx.CANDIDATES = idx.ACTIVE = True

H, D, KEYB = 32, 128, 68
TOPK = int(os.environ.get("TOPK", 16 if DRY else 512))
CAND = int(os.environ.get("CAND", 16 if DRY else 2048))
CAND_BLOCK = 8
GROUP = 6  # 1 + num_speculative_tokens
idx._GROUP_ROWS = GROUP  # what check_config sets at the server's startup
idx.PREFILL_MIN_KEYS = 0  # every prefill chunk on the candidate kernel: the TIME lines say from which context it pays
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", 4096 if DRY else 1048576))
BLOCK_SIZE = 64
ROWS = [int(x) for x in os.environ.get("ROWS", "1,7" if DRY else "1,32,256").split(",")]
CTX = [int(x) for x in os.environ.get("CTX", "640,2048" if DRY else "4096,65536,524288").split(",")]
REPS = int(os.environ.get("REPS", 1 if DRY else 5))
PREFILL = os.environ.get("PREFILL", "1") == "1"
AITER_TOPK = os.environ.get("AITER_TOPK", "0") == "1"
# Tolerances (see the report): the two paths compute the same sum in fp32 in different orders.
LOGIT_TOL = 1e-4  # max relative error of a logit, new against regular and each against float64
OVERLAP_MIN = 0.99  # a row's top-512 sets share at least this fraction ...
OVERLAP_MEAN = 0.999  # ... and all rows this on average
TIE_TOL = 1e-4  # an index only one path selects scores within this (relative) of the k-th score

dev = torch.device("cpu" if DRY else "cuda:0")
ok_all = True
_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64, device=dev)
NEG_INF = float("-inf")


def check(name, cond, detail=""):
    global ok_all
    ok_all &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (": " + detail if detail else ""), flush=True)


def sync():
    if not DRY:
        torch.cuda.synchronize()


def timed(fn):
    """ms a call: two warm calls (the first compiles), then REPS."""
    fn()
    fn()
    sync()
    t0 = time.perf_counter()
    for _ in range(REPS):
        fn()
    sync()
    return (time.perf_counter() - t0) * 1e3 / REPS


# ---- the regular path's pieces (GPU), or a torch reference of each (DRY) --------------------------------------------
if DRY:
    def workspace(rows, width):
        return torch.empty((rows, width), dtype=torch.float32)

    idx._decode_workspace = workspace
    idx._cus = lambda: 4
    CUS = 4

    def topk_decode(logits, lens, out, k):
        out.fill_(-1)
        for r in range(logits.shape[0]):
            n = int(lens[r])
            if n > 0:
                take = min(k, n)
                out[r, :take] = logits[r, :n].topk(take).indices.to(torch.int32)

    idx._top_k_rows = topk_decode

    def topk_prefill(logits, ks, ke, out, k):
        out.fill_(-1)
        for r in range(logits.shape[0]):
            a, b = int(ks[r]), int(ke[r])
            if b > a:
                take = min(k, b - a)
                out[r, :take] = logits[r, a:b].topk(take).indices.to(torch.int32)

    def select_candidates(logits, ks, ke, out):
        out.fill_(-1)
        for r in range(logits.shape[0]):
            a, b = (0 if ks is None else int(ks[r])), int(ke[r])
            nb = -(-(b - a) // CAND_BLOCK)
            if nb <= 0:
                continue
            row = torch.full((nb * CAND_BLOCK,), NEG_INF)
            row[: b - a] = logits[r, a:b]
            score = row.view(nb, CAND_BLOCK).max(1).values
            score[nb - 1] = float("inf")
            take = min(out.shape[1], nb)
            out[r, :take] = score.topk(take).indices.to(torch.int32)

    def mask_candidates(logits, ks, ke, cands, decode):
        for r in range(logits.shape[0]):
            a, b = (0 if ks is None else int(ks[r])), int(ke[r])
            keep = torch.zeros(logits.shape[1], dtype=torch.bool)
            for c in cands[r].tolist():
                if c >= 0:
                    keep[a + c * CAND_BLOCK : a + c * CAND_BLOCK + CAND_BLOCK] = True
            keep[b:] = False
            logits[r, ~keep] = NEG_INF

    # decode_rows imports the candidate source's selection from the layer module, which needs a GPU to import.
    _layer = types.ModuleType("vllm.model_executor.layers.sparse_attn_indexer")
    _layer._select_candidate_blocks = lambda lg, ks, ke, k, block, out, rep: select_candidates(lg, ks, ke, out)
    sys.modules[_layer.__name__] = _layer
else:
    import vllm._custom_ops  # noqa: F401  (loads torch.ops._C)
    from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
        apply_candidate_mask,
        select_candidate_blocks,
    )
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as R
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(dev)
    workspace = R._decode_logits_workspace
    CUS = R._decode_cu_count()

    def topk_decode(logits, lens, out, k):
        torch.ops._C.top_k_per_row_decode(logits, 1, lens, out, logits.shape[0], logits.stride(0), logits.stride(1), k)

    def topk_prefill(logits, ks, ke, out, k):
        torch.ops._C.top_k_per_row_prefill(logits, ks, ke, out, logits.shape[0], logits.stride(0), logits.stride(1), k)

    def select_candidates(logits, ks, ke, out):
        select_candidate_blocks(logits, ks, ke, out.shape[1], CAND_BLOCK, out)

    def mask_candidates(logits, ks, ke, cands, decode):
        if decode:
            R._apply_candidate_mask_strided(logits, None, ke, cands, CAND_BLOCK, 1)
        else:
            apply_candidate_mask(logits, ks, ke, cands, CAND_BLOCK)


# ---- a cache and its rows -------------------------------------------------------------------------------------------
def make_cache(num_blocks, block_keys, pad=4 * 901):
    """The index page as vLLM hands it: a slice of a larger physical block. Random values, scales near 1."""
    stride = block_keys * KEYB + pad
    big = torch.empty((num_blocks, stride), dtype=torch.uint8, device=dev)
    g = torch.Generator(device=dev).manual_seed(1234 + num_blocks)
    big.random_(0, 256, generator=g)
    lo, hi = block_keys * (D // 2), block_keys * KEYB
    big[:, lo:hi] = torch.randint(121, 131, (num_blocks, hi - lo), dtype=torch.uint8, device=dev, generator=g)
    return big[:, :hi].view(num_blocks, block_keys, KEYB)


def decode_keys(cache, pages, count):
    """[count, D] float64: the first `count` keys of a request whose blocks are `pages`, decoded by hand."""
    n = cache.shape[1]
    need = -(-count // n)
    blocks = cache[pages[:need].long()].reshape(need, -1)
    vals = blocks[:, : n * D // 2].reshape(-1, D // 2)[:count]
    codes = blocks[:, n * D // 2 :].reshape(-1, D // 32)[:count]
    nib = torch.stack([vals & 0xF, vals >> 4], -1).reshape(count, D).long()
    v = _E2M1[nib & 7] * torch.where((nib & 8) != 0, -1.0, 1.0)
    return v * torch.pow(2.0, codes.double() - 127.0).repeat_interleave(32, dim=-1)


def ref_logits(cache, pages, count, q, w):
    """float64 [count]: sum_h relu(q[h] . k) w[h] over a request's first `count` keys."""
    k = decode_keys(cache, pages, count)
    return (torch.relu(k @ q.float().double().T) * w.double()).sum(1)


def decode_scene(rows, keys, block_keys):
    """`rows` decode rows, GROUP a request (its verified token and its drafts: lengths keys - 5 .. keys), each
    request on its own blocks; one block-table row a query row, as the flattened decode path builds them."""
    reqs = -(-rows // GROUP)
    per_req = -(-keys // block_keys)
    num_blocks = reqs * per_req + 16
    cache = make_cache(num_blocks, block_keys)
    g = torch.Generator(device="cpu").manual_seed(rows * 7919 + keys)
    perm = torch.randperm(num_blocks, generator=g)[: reqs * per_req].view(reqs, per_req)
    table = torch.zeros((reqs, per_req + 2), dtype=torch.int32)
    table[:, :per_req] = perm.to(torch.int32)
    row_req = torch.arange(rows) // GROUP
    lens = (keys - (GROUP - 1) + torch.arange(rows) % GROUP).clamp_(min=0).to(torch.int32)
    q = (torch.randn(rows, H, D, generator=g) * 2).to(torch.float8_e4m3fn)
    w = torch.rand(rows, H, generator=g) + 0.05
    return cache, table[row_req].contiguous().to(dev), lens.to(dev), q.to(dev), w.to(dev)


def metadata(lens, bt):
    return types.SimpleNamespace(
        seq_lens=lens.unsqueeze(-1), block_table=bt, requires_padding=False,  # [rows, 1], as the builder leaves it
        decode_lens=torch.ones(lens.shape[0], dtype=torch.int32, device=dev),
    )


def regular_dense(q, cache, w, lens, bt, width):
    """The regular path's decode logits: rocm_mxfp4_paged_mqa_logits_triton (FP8 queries over keys decoded to bf16),
    -inf over the whole width first."""
    if DRY:
        out = torch.full((q.shape[0], width), NEG_INF)
        for r in range(q.shape[0]):
            n = int(lens[r])
            if n:
                out[r, :n] = ref_logits(cache, bt[r], n, q[r], w[r]).float()
        return out
    return R.rocm_fp8_paged_mqa_logits(
        q.unsqueeze(1), cache.unsqueeze(-2), w, lens, bt, None, max_model_len=width,
        cache_layout=R.INDEXER_K_LAYOUT_MXFP4,
    )


def rel(a, b):
    return ((a.double() - b.double()).abs() / (b.double().abs() + 1e-3)).max().item() if a.numel() else 0.0


def compare_sets(name, got, want, scores, kth_rows=None):
    """`got`, `want` [rows, TOPK] int32 (-1 padded); `scores(r, indices)`: the regular path's logits of row r at
    those positions. Overlap of the sets, and how far below the k-th score an index only one path took is."""
    worst_overlap, total, worst_tie, exact = 1.0, 0.0, 0.0, 0
    rows = got.shape[0]
    for r in range(rows):
        a = got[r][got[r] >= 0]
        b = want[r][want[r] >= 0]
        if a.numel() != a.unique().numel():
            check(f"{name}: row {r} selects an index twice", False)
            return
        sa, sb = set(a.tolist()), set(b.tolist())
        inter = len(sa & sb)
        overlap = inter / max(len(sb), 1) if sb else float(not sa)
        if len(sa) != len(sb):
            overlap = min(overlap, inter / max(len(sa), len(sb)))
        worst_overlap = min(worst_overlap, overlap)
        total += overlap
        exact += sa == sb
        diff = sorted(sa ^ sb)
        if diff and sb:
            kth = scores(r, b).min().double()
            d = scores(r, torch.tensor(diff, device=got.device)).double()
            worst_tie = max(worst_tie, ((kth - d).abs() / (kth.abs() + 1e-3)).max().item())
    mean = total / max(rows, 1)
    check(
        f"{name}: top-{TOPK} index sets",
        worst_overlap >= OVERLAP_MIN and mean >= OVERLAP_MEAN and worst_tie <= TIE_TOL,
        f"{exact}/{rows} rows identical, overlap min {worst_overlap:.4f} mean {mean:.5f}, "
        f"an index only one path took is within {worst_tie:.1e} (relative) of the k-th score",
    )


def full_layer(rows, ctx, ratio, publish):
    """A layer that scores every key of the context; `publish`: it is the candidate source too."""
    block_keys, keys, width = BLOCK_SIZE // ratio, ctx // ratio, MAX_MODEL_LEN // ratio
    name = f"rows {rows} ctx {ctx} full/{ratio}" + ("+src" if publish else "")
    cache, bt, lens, q, w = decode_scene(rows, keys, block_keys)
    span = int(lens.max()) + 1
    old_top = torch.empty((rows, TOPK), dtype=torch.int32, device=dev)
    new_buf = torch.full((rows, TOPK), -1, dtype=torch.int32, device=dev)
    cands = torch.full((rows, CAND), -1, dtype=torch.int32, device=dev)

    logits = regular_dense(q, cache, w, lens, bt, width)
    old = logits[:, :span].clone()
    topk_decode(logits, lens, old_top, TOPK)
    old_cands = None
    if publish:
        old_cands = torch.full((rows, CAND), -1, dtype=torch.int32, device=dev)
        select_candidates(logits, None, lens, old_cands)

    out = workspace(rows, width)
    out[:, : min(width, span + 2 * 64)].fill_(7.0)
    idx.native_paged_logits(q, cache, w, lens, bt, out, group=GROUP, cus=CUS)
    sync()
    new = out[:, :span].clone()
    worst = max(rel(new[r, : int(lens[r])], old[r, : int(lens[r])]) for r in range(rows))
    tile = idx.dense_tile_keys(block_keys)
    tail = untouched = True
    for r in range(rows):
        g0 = r // GROUP * GROUP
        end = min((int(lens[g0 : g0 + GROUP].max()) // tile + 1) * tile, width)  # past the group's longest row's tile
        tail &= bool(torch.isneginf(out[r, int(lens[r]) : end]).all())
        untouched &= bool((out[r, end : min(width, span + 2 * 64)] == 7.0).all())
    check(f"{name}: logits against the regular path's", worst < LOGIT_TOL, f"max rel err {worst:.2e}")
    check(f"{name}: -inf from each row's length through its group's tile, nothing written past it", tail and untouched)
    # Both against float64 on a few rows' first keys.
    e_old = e_new = 0.0
    for r in sorted({0, rows // 2, rows - 1}):
        n = min(int(lens[r]), 8192)
        if n:
            ref = ref_logits(cache, bt[r], n, q[r], w[r])
            e_old, e_new = max(e_old, rel(old[r, :n], ref)), max(e_new, rel(new[r, :n], ref))
    check(f"{name}: logits against a float64 reference", e_new < LOGIT_TOL,
          f"max rel err new {e_new:.2e}, regular {e_old:.2e}")

    md = metadata(lens, bt)
    assert idx.decode_rows(q, cache, w, md, rows, new_buf, TOPK, width, cands if publish else None,
                           CAND_BLOCK if publish else 0, publish)
    sync()
    compare_sets(name, new_buf, old_top, lambda r, i: old[r, i.long()])
    if publish:
        same = sum(set(cands[r].tolist()) == set(old_cands[r].tolist()) for r in range(rows))
        share = min(
            len(set(cands[r].tolist()) & set(old_cands[r].tolist())) / max(len(set(old_cands[r].tolist())), 1)
            for r in range(rows)
        )
        check(f"{name}: candidate blocks", share >= OVERLAP_MIN, f"{same}/{rows} rows identical, min overlap {share:.4f}")

    t_old_s = timed(lambda: regular_dense(q, cache, w, lens, bt, width))
    t_new_s = timed(lambda: idx.native_paged_logits(q, cache, w, lens, bt, workspace(rows, width), group=GROUP, cus=CUS))
    t_new_1 = timed(lambda: idx.native_paged_logits(q, cache, w, lens, bt, workspace(rows, width), group=1, cus=CUS))

    def old_layer():
        lg = regular_dense(q, cache, w, lens, bt, width)
        if publish:
            select_candidates(lg, None, lens, old_cands)
        topk_decode(lg, lens, old_top, TOPK)

    t_old = timed(old_layer)
    t_new = timed(lambda: idx.decode_rows(q, cache, w, md, rows, new_buf, TOPK, width, cands if publish else None,
                                          CAND_BLOCK if publish else 0, publish))
    print(f"TIME {name}: scorer regular {t_old_s:.3f} ms, native {t_new_s:.3f} ms ({t_old_s / t_new_s:.1f}x; "
          f"one row a tile {t_new_1:.3f} ms); layer (scorer, selection) regular {t_old:.3f} ms, new {t_new:.3f} ms "
          f"({t_old / t_new:.1f}x)", flush=True)
    if AITER_TOPK and not DRY:
        try:
            from aiter.ops.topk import top_k_per_row_decode as aiter_topk

            lg = regular_dense(q, cache, w, lens, bt, width)
            a_top = torch.empty_like(old_top)
            run = lambda: aiter_topk(lg, 1, lens, a_top, rows, lg.stride(0), lg.stride(1), k=TOPK)  # noqa: E731
            t_a = timed(run)
            t_v = timed(lambda: topk_decode(lg, lens, old_top, TOPK))
            same = sum(set(a_top[r].tolist()) == set(old_top[r].tolist()) for r in range(rows))
            print(f"INFO {name}: top-k alone vLLM {t_v:.3f} ms, aiter {t_a:.3f} ms, {same}/{rows} rows identical")
        except Exception as e:  # informational only
            print(f"INFO {name}: aiter top_k_per_row_decode did not run: {type(e).__name__}: {str(e)[:200]}")
    return cache, bt, lens, q, w, old, cands if publish else None


def consumer_layer(rows, ctx, scene):
    """A candidate consumer on the layer-20 scene: the regular path masks the dense logits to the candidate blocks."""
    cache, bt, lens, q0, w0, _, cands = scene
    name = f"rows {rows} ctx {ctx} consumer"
    width = MAX_MODEL_LEN
    g = torch.Generator(device="cpu").manual_seed(rows + ctx)
    q = (torch.randn(rows, H, D, generator=g) * 2).to(torch.float8_e4m3fn).to(dev)  # another layer's queries
    w = (torch.rand(rows, H, generator=g) + 0.05).to(dev)
    span = int(lens.max()) + 1
    old_top = torch.empty((rows, TOPK), dtype=torch.int32, device=dev)
    new_buf = torch.full((rows, TOPK), -1, dtype=torch.int32, device=dev)

    def old_layer():
        lg = regular_dense(q, cache, w, lens, bt, width)
        mask_candidates(lg, None, lens, cands, True)
        topk_decode(lg, lens, old_top, TOPK)
        return lg

    old = regular_dense(q, cache, w, lens, bt, width)[:, :span].clone()  # unmasked: the scores to compare with
    old_layer()
    compact = torch.empty((rows, CAND * CAND_BLOCK), dtype=torch.float32, device=dev)
    idx.candidate_logits(q, cache, w, lens, bt, cands, CAND_BLOCK, compact)
    sync()
    slots = torch.arange(CAND * CAND_BLOCK, device=dev)
    worst, shape_ok = 0.0, True
    for r in range(rows):
        c = cands[r].long().repeat_interleave(CAND_BLOCK)
        pos = c * CAND_BLOCK + slots % CAND_BLOCK
        live = (c >= 0) & (pos < int(lens[r]))
        shape_ok &= bool(torch.isneginf(compact[r][~live]).all())
        if live.any():
            worst = max(worst, rel(compact[r][live], old[r, pos[live]]))
    check(f"{name}: candidate logits against the regular path's at the same keys", worst < LOGIT_TOL and shape_ok,
          f"max rel err {worst:.2e}; -inf where a slot is no key: {shape_ok}")
    md = metadata(lens, bt)
    assert idx.decode_rows(q, cache, w, md, rows, new_buf, TOPK, width, cands, CAND_BLOCK, False)
    sync()
    compare_sets(name, new_buf, old_top, lambda r, i: old[r, i.long()])
    t_old = timed(old_layer)
    t_new = timed(lambda: idx.decode_rows(q, cache, w, md, rows, new_buf, TOPK, width, cands, CAND_BLOCK, False))
    t_new_s = timed(lambda: idx.candidate_logits(q, cache, w, lens, bt, cands, CAND_BLOCK, compact))
    print(f"TIME {name}: layer (scorer, mask, selection) regular {t_old:.3f} ms, new {t_new:.3f} ms "
          f"({t_old / t_new:.1f}x; its scorer {t_new_s:.3f} ms)", flush=True)


def prefill_consumer(rows, ctx):
    """A prefill chunk of a consumer layer: `rows` query rows over two requests (contexts ctx and ctx / 8 keys)."""
    name = f"prefill rows {rows} ctx {ctx} consumer"
    n = BLOCK_SIZE
    req_keys = [ctx, max(ctx // 8, 2 * rows)]
    per = [-(-k // n) for k in req_keys]
    cache = make_cache(sum(per) + 16, n)
    g = torch.Generator(device="cpu").manual_seed(ctx + 31 * rows)
    perm = torch.randperm(sum(per) + 16, generator=g).to(torch.int32)
    table = torch.zeros((2, max(per) + 1), dtype=torch.int32)
    table[0, : per[0]], table[1, : per[1]] = perm[: per[0]], perm[per[0] : per[0] + per[1]]
    table = table.to(dev)
    half = rows // 2
    row_req = torch.tensor([0] * half + [1] * (rows - half))
    cu = torch.tensor([0, req_keys[0], sum(req_keys)], dtype=torch.int32)
    # Each request's last rows: row i of m sees keys - (m - 1 - i).
    vis = torch.cat([req_keys[0] - (half - 1) + torch.arange(half),
                     req_keys[1] - (rows - half - 1) + torch.arange(rows - half)]).to(torch.int32)
    ks = cu[row_req].to(dev)
    ke = (cu[row_req] + vis).to(dev)
    cu = cu.to(dev)
    q = (torch.randn(rows, H, D, generator=g) * 2).to(torch.float8_e4m3fn).to(dev)
    w = (torch.rand(rows, H, generator=g) + 0.05).to(dev)
    total = sum(req_keys)

    def regular_logits():
        if DRY:
            out = torch.full((rows, total), NEG_INF)
            for r in range(rows):
                a, b = int(ks[r]), int(ke[r])
                out[r, a:b] = ref_logits(cache, table[int(row_req[r])], b - a, q[r], w[r]).float()
            return out
        tok2seq = torch.repeat_interleave(torch.arange(2, dtype=torch.int32, device=dev),
                                          torch.tensor(req_keys, device=dev))
        k_fp8 = torch.zeros(total, D, dtype=torch.float8_e4m3fn, device=dev)
        k_scale = torch.zeros(total, 4, dtype=torch.uint8, device=dev)
        R.cp_gather_indexer_k_quant_cache_triton(cache, k_fp8, k_scale, table, cu, tok2seq,
                                                 cache_layout=R.INDEXER_K_LAYOUT_MXFP4)
        return R.rocm_fp8_mqa_logits(q, (k_fp8, k_scale.view(torch.float32)), w, ks, ke)

    cands = torch.full((rows, CAND), -1, dtype=torch.int32, device=dev)
    old = regular_logits()
    select_candidates(old, ks, ke, cands)  # the candidate source's choice, from this layer's own scores
    old_top = torch.empty((rows, TOPK), dtype=torch.int32, device=dev)

    def old_layer():
        lg = regular_logits()
        mask_candidates(lg, ks, ke, cands, False)
        topk_prefill(lg, ks, ke, old_top, TOPK)

    old_layer()
    chunk = types.SimpleNamespace(
        token_start=0, token_end=rows, block_table=table, cu_seq_lens=cu, cu_seqlen_ks=ks, cu_seqlen_ke=ke,
        num_reqs=2, max_seqlen_k=max(req_keys), pcp_deinterleave_idx=None, local_cu_seq_lens=cu,
    )
    meta = types.SimpleNamespace(chunks=[chunk], shardq_gather_indices=None)
    assert idx.prefill_candidates(meta, cands, False)
    new_buf = torch.full((rows, TOPK), -1, dtype=torch.int32, device=dev)
    budget = 512 << 20

    def new_layer():
        assert idx.prefill_candidate_chunk(q, cache, w, chunk, new_buf, TOPK, cands, CAND_BLOCK, budget)

    new_layer()
    sync()
    # The regular path's top-k is relative to the row's request, as the new one's.
    compare_sets(name, new_buf, old_top, lambda r, i: old[r, int(ks[r]) + i.long()])
    t_old, t_new = timed(old_layer), timed(new_layer)
    print(f"TIME {name}: layer (K gather, scorer, mask, selection) regular {t_old:.3f} ms, new {t_new:.3f} ms "
          f"({t_old / t_new:.1f}x)", flush=True)


print(f"gfx1250 MXFP4 indexer check: rows {ROWS}, contexts {CTX} tokens, top {TOPK}, {CAND} candidate blocks of "
      f"{CAND_BLOCK}, max_model_len {MAX_MODEL_LEN}, {CUS} CUs, {'DRY (CPU interpreter)' if DRY else torch.cuda.get_device_name(0)}",
      flush=True)
for ctx in CTX:
    for rows in ROWS:
        try:
            full_layer(rows, ctx, 2, False)
            scene = full_layer(rows, ctx, 1, True)
            consumer_layer(rows, ctx, scene)
            del scene
        except Exception as e:
            import traceback

            traceback.print_exc()
            check(f"rows {rows} ctx {ctx}: ran", False, f"{type(e).__name__}: {str(e)[:300]}")
        if not DRY:
            torch.cuda.empty_cache()
if PREFILL:
    for ctx in CTX[1:] or CTX:
        try:
            prefill_consumer(8 if DRY else 256, ctx)
        except Exception as e:
            import traceback

            traceback.print_exc()
            check(f"prefill ctx {ctx}: ran", False, f"{type(e).__name__}: {str(e)[:300]}")
        if not DRY:
            torch.cuda.empty_cache()
print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
