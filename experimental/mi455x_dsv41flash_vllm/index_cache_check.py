"""GPU checks of the MXFP4 indexer K cache's vLLM side on gfx1250 (patches_tp8_next 0022 and 0023), each against
a torch reference: aiter's natural-order store against the addresses and bytes the step kernel's codec gives
(records.py), the MXFP4 -> FP8 prefill gather, aiter's FP8 MQA logits over the gathered keys, and the paged MXFP4
decode logits. One GPU, about half a minute: `./index_cache_check.sh` runs it in the image with the patches applied.
"""
import numpy as np
import torch

from vllm.models.deepseek_v41.amd.mono.gfx1250 import records as REC
from vllm.v1.attention.ops import rocm_aiter_mla_sparse as R
from vllm.v1.attention.ops.rocm_paged_mxfp4_indexer import rocm_natural_mxfp4_indexer_k_store
from vllm.v1.worker.workspace import init_workspace_manager

dev = torch.device("cuda:0")
init_workspace_manager(dev)
torch.manual_seed(0)
rng = np.random.default_rng(0)
D, H, KEYB = 128, 32, 68
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (": " + detail if detail else ""), flush=True)


def make_cache(num_blocks, block_size, pad):
    """A strided cache as vLLM hands it: the index page is a slice of a larger physical block."""
    stride = block_size * KEYB + pad
    big = torch.randint(0, 255, (num_blocks, stride), dtype=torch.uint8, device=dev)
    return big, big[:, : block_size * KEYB].view(num_blocks, block_size, KEYB)


def read_key(big, block_size, slot):
    blk, p = divmod(slot, block_size)
    row = big[blk].cpu().numpy()
    return row[p * 64 : p * 64 + 64], row[block_size * 64 + p * 4 : block_size * 64 + p * 4 + 4]


def put_key(big, block_size, slot, payload, scale):
    blk, p = divmod(slot, block_size)
    big[blk, p * 64 : p * 64 + 64] = torch.from_numpy(payload).to(dev)
    big[blk, block_size * 64 + p * 4 : block_size * 64 + p * 4 + 4] = torch.from_numpy(scale).to(dev)


# ---- 1. the store -----------------------------------------------------------------------------------------------
def ref_key(k_pre, pos, cos_sin, w, eps, ratio):
    k = k_pre.float()
    k = (k * torch.rsqrt((k * k).mean(-1, keepdim=True) + eps) * w.float()).to(torch.bfloat16).float()
    even, odd = k[:, 0::2], k[:, 1::2]
    cs = cos_sin[(pos // ratio) * ratio].float()
    cos, sin = torch.ones_like(even), torch.zeros_like(even)
    cos[:, 32:], sin[:, 32:] = cs[:, :32], cs[:, 32:]
    ne = (even * cos - odd * sin).to(torch.bfloat16).float()
    no = (odd * cos + even * sin).to(torch.bfloat16).float()
    return torch.stack([ne, no], -1).reshape(-1, D)


for ratio, block_size in ((2, 32), (1, 64)):
    T, num_blocks = 512, 40
    big, cache = make_cache(num_blocks, block_size, pad=1234 * 4)
    before = big.clone()
    k_pre = (torch.randn(T, D, device=dev) * 3).to(torch.bfloat16)
    pos = torch.arange(1000, 1000 + T, device=dev, dtype=torch.int64)
    cos_sin = torch.cat([torch.cos(torch.rand(4096, 32)), torch.sin(torch.rand(4096, 32))], 1).to(dev)
    w = (torch.rand(D, device=dev) + 0.5).to(torch.bfloat16)
    perm = rng.permutation(num_blocks)
    # token t's key (its group's) goes to the request's key index pos // ratio, through a shuffled block table
    kidx = (pos.cpu().numpy() // ratio) - (1000 // ratio)
    slots = perm[kidx // block_size] * block_size + kidx % block_size
    slots_t = torch.from_numpy(slots).to(dev)
    slots_t[5] = -1  # a skipped token
    rocm_natural_mxfp4_indexer_k_store(k_pre, pos, cos_sin, w, 1e-6, cache, slots_t, ratio)
    torch.cuda.synchronize()
    ref = ref_key(k_pre, pos, cos_sin, w, 1e-6, ratio).cpu().numpy()
    worst, same, n = 0.0, 0, 0
    for t in range(T):
        if (int(pos[t]) + 1) % ratio or t == 5:
            continue
        payload, scale = read_key(big, block_size, int(slots[t]))
        dec = REC.decode_index_fp4(payload, scale)
        step = np.repeat(np.exp2(scale.astype(np.float64) - 127), 32)
        worst = max(worst, float(np.max(np.abs(dec - ref[t]) / step)))
        p2, s2 = REC.encode_index_fp4(ref[t])
        same += int(np.array_equal(p2, payload) and np.array_equal(s2, scale))
        n += 1
    touched = int((big != before).any(dim=1).sum())
    check(f"store ratio {ratio} block {block_size}: the keys decode at the step kernel's offsets", worst <= 1.0,
          f"max |decoded - reference| {worst:.3f} group steps over {n} keys; {same} of {n} byte-equal to records.encode_index_fp4")
    check(f"store ratio {ratio}: byte-equal keys", same >= 0.98 * n, f"{same}/{n}")
    pad_ok = bool((big[:, block_size * KEYB :] == before[:, block_size * KEYB :]).all())
    check(f"store ratio {ratio}: nothing written outside the index page", pad_ok, f"{touched} blocks touched")


# ---- a cache of known keys --------------------------------------------------------------------------------------
def known_cache(lens, block_size, num_blocks, pad):
    big, cache = make_cache(num_blocks, block_size, pad)
    width = max((n + block_size - 1) // block_size for n in lens) + 2
    table = np.full((len(lens), width), -1, np.int32)
    free = list(rng.permutation(num_blocks))
    keys = []
    for b, n in enumerate(lens):
        kb = np.empty((n, D), np.float32)
        for i in range(n):
            if i % block_size == 0:
                table[b, i // block_size] = free.pop()
            # groups of different magnitude, some zero values
            key = (rng.standard_normal(D) * np.repeat(np.exp2(rng.integers(-3, 4, 4)), 32)).astype(np.float32)
            key[rng.random(D) < 0.05] = 0.0
            payload, scale = REC.encode_index_fp4(key)
            put_key(big, block_size, int(table[b, i // block_size]) * block_size + i % block_size, payload, scale)
            kb[i] = REC.decode_index_fp4(payload, scale)
        keys.append(kb)
    return big, cache, torch.from_numpy(table).to(dev), keys


def ref_logits(q, keys, w):
    """[M, N]: sum_h relu(q[m, h] . k[n]) w[m, h]."""
    k = torch.from_numpy(keys).to(dev).double()
    s = torch.einsum("mhd,nd->mhn", q.double(), k).relu()
    return (s * w.double()[:, :, None]).sum(1)


# ---- 2. the prefill gather, 4. aiter's FP8 logits over it --------------------------------------------------------
for block_size in (32, 64):
    lens = [700, 1, 333]
    big, cache, table, keys = known_cache(lens, block_size, num_blocks=64, pad=4 * 777)
    T = sum(lens)
    cu = torch.tensor(np.concatenate([[0], np.cumsum(lens)]), dtype=torch.int32, device=dev)
    tok2seq = torch.from_numpy(np.repeat(np.arange(len(lens)), lens).astype(np.int32)).to(dev)
    k_fp8 = torch.zeros(T, D, dtype=torch.float8_e4m3fn, device=dev)
    k_scale = torch.zeros(T, 4, dtype=torch.uint8, device=dev)
    R.cp_gather_indexer_k_quant_cache_triton(cache, k_fp8, k_scale, table, cu, tok2seq, cache_layout=R.INDEXER_K_LAYOUT_MXFP4)
    torch.cuda.synchronize()
    got = (k_fp8.float() * k_scale.view(torch.float32)).cpu().numpy()
    want = np.concatenate(keys)
    check(f"gather block {block_size}: FP8 key x scale == the MXFP4 key, exactly", np.array_equal(got, want),
          f"{T} keys, max |diff| {np.max(np.abs(got - want)):.3g}")
    sc = k_scale.view(torch.float32).cpu().numpy().reshape(-1)
    check(f"gather block {block_size}: power-of-two scales", bool(np.all(np.exp2(np.round(np.log2(sc))) == sc)))

    M = 48
    q = (torch.randn(M, H, D, device=dev) * 2).to(torch.float8_e4m3fn)
    w = torch.rand(M, H, device=dev, dtype=torch.float32)
    # rows of request 0 (keys [0, 700)) and request 2 (keys [701, 1034)), causal windows
    ks = torch.tensor([0] * 24 + [701] * 24, dtype=torch.int32, device=dev)
    ke = torch.tensor([700 - 23 + i for i in range(24)] + [1034 - 23 + i for i in range(24)], dtype=torch.int32, device=dev)
    logits = R.rocm_fp8_mqa_logits(q, (k_fp8, k_scale.view(torch.float32)), w, ks, ke)
    torch.cuda.synchronize()
    ref = ref_logits(q.float(), want, w)
    worst = 0.0
    for m in range(M):
        a, b = int(ks[m]), int(ke[m])
        worst = max(worst, float(((logits[m, a:b].double() - ref[m, a:b]).abs() / (ref[m, a:b].abs() + 1e-3)).max()))
    check(f"prefill block {block_size}: aiter's FP8 MQA logits over the gathered keys", worst < 2e-3, f"max rel err {worst:.2e}")

# ---- 3. the paged decode logits ---------------------------------------------------------------------------------
for block_size, next_n, per_row in ((32, 6, False), (64, 6, True), (64, 1, False)):
    lens = [1500, 37, 640]
    big, cache, table, keys = known_cache(lens, block_size, num_blocks=128, pad=4 * 901)
    B, max_len = len(lens), 2048
    q = (torch.randn(B, next_n, H, D, device=dev) * 2).to(torch.float8_e4m3fn)
    w = torch.rand(B * next_n, H, device=dev, dtype=torch.float32)
    if per_row:
        ctx = torch.tensor([[max(n - next_n + j + 1, 0) for j in range(next_n)] for n in lens], dtype=torch.int32, device=dev)
    else:
        ctx = torch.tensor(lens, dtype=torch.int32, device=dev)
    logits = R.rocm_fp8_paged_mqa_logits(q, cache.unsqueeze(-2), w, ctx, table, None, max_model_len=max_len,
                                         cache_layout=R.INDEXER_K_LAYOUT_MXFP4)
    torch.cuda.synchronize()
    worst, inf_ok = 0.0, True
    for b in range(B):
        ref = ref_logits(q[b].float(), keys[b], w[b * next_n : (b + 1) * next_n])
        for j in range(next_n):
            n = max(lens[b] - next_n + j + 1, 0)
            row = logits[b * next_n + j]
            if n:
                worst = max(worst, float(((row[:n].double() - ref[j, :n]).abs() / (ref[j, :n].abs() + 1e-3)).max()))
            inf_ok &= bool(torch.isneginf(row[n:]).all())
    check(f"decode block {block_size} next_n {next_n} {'per-row' if per_row else 'per-request'} lengths", worst < 1e-4,
          f"max rel err {worst:.2e}")
    check(f"decode block {block_size} next_n {next_n}: -inf past each row's length", inf_ok)

print("ALL PASS" if ok else "SOME FAILED")
