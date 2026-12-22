"""GPU check of the round-2 MegaMoE switches (gfx1250), one process a GPU under torchrun, no server.

aiter's MegaMoEGfx1250 over cco communicators, at DeepSeek-V4.1-Flash's shapes, the way vLLM's patched
`_forward_gfx1250` drives it, against (a) aiter's fused_moe over all the experts on one GPU and (b) the
existing call (one arena, no shared rows) on the same inputs:

  base         the existing call, against fused_moe over all experts            (the reference of the rest)
  shared_add   VLLM_MEGA_MOE_SHARED_ADD: the combine adds the shared rows        == base + shared
  shared_ready the same with the shared rows produced on a side stream           == shared_add
  prefetch     VLLM_MEGA_MOE_PLAN_PREFETCH: the plan launched ahead of the call  == base
  small arena  VLLM_MEGA_MOE_DECODE_MAX_TOKENS: a SMALL-token arena              == base   (steps <= SMALL)
  split        VLLM_MEGA_MOE_MAX_TOKENS: the step as several calls in the SMALL
               arena, laid out by vLLM's plan_step from the group's counts       == base   (steps > SMALL)
  wire         VLLM_MEGA_MOE_COMBINE_WIRE=CWIRE (fp4|fp8), when CWIRE is set     ~= base   (lossy: cosine)

The ranks send different numbers of tokens (rank r: N, N/2, 1, N, ... tokens), so a split has ranks with no
rows left. Then per-call timings of each variant at each N (median of REPS, the call plus a synchronize).

Environment: N (16,150,1024)  MAXTOK (16384)  SMALL (256)  REPS (20)  CWIRE ()  HIDDEN/INTER/EXPERTS/TOPK
(5120/2304/384/6; the draft MoE is EXPERTS=128 TOPK=3)  SWIGLU (10)  AITER_MEGA_S1F (aiter's: 1 unless 0)
DRY=1: no GPU, print the calls each rank would make and stop.
Output: one "check ..." line a variant and N ending in PASS or FAIL, "time ..." lines, then "done: all
passed" or "done: N failed".
"""
import os, sys, time, traceback

rank = int(os.environ.get("RANK", 0)); world = int(os.environ.get("WORLD_SIZE", 1))
H = int(os.environ.get("HIDDEN", 5120)); I = int(os.environ.get("INTER", 2304))
E = int(os.environ.get("EXPERTS", 384)); K = int(os.environ.get("TOPK", 6))
CAP = int(os.environ.get("MAXTOK", 16384)); SMALL = int(os.environ.get("SMALL", 256))
NS = [int(x) for x in os.environ.get("N", "16,150,1024").split(",")]
REPS = int(os.environ.get("REPS", 20)); CWIRE = os.environ.get("CWIRE", "")
DRY = os.environ.get("DRY") == "1"
S1F = os.environ.get("AITER_MEGA_S1F", "1") != "0"
EPR = E // world

from vllm.models.deepseek_v4.amd import mega_moe_gfx1250 as mm  # the patched file, mounted by gpu_check.sh

SETTINGS = mm.MegaMoESettings(True, True, "fp4", True, max_tokens=SMALL)


def tokens_of(n):
    """What each rank sends in a step of N: N, N/2, 1, N, ..."""
    return [(n, max(1, n // 2), 1, n)[r % 4] for r in range(world)]


if DRY:
    for n in NS:
        toks = tokens_of(n)
        for r in range(world):
            one = mm.plan_step(toks, r, toks[r], 1, CAP, mm.MegaMoESettings(True, True, "fp4", True))
            cut = mm.plan_step(toks, r, toks[r], 1, SMALL, SETTINGS)
            print(f"n={n} rank {r} tokens {toks[r]}: one arena {one}; SMALL arena {len(cut)} call(s) "
                  f"{[(c.start, c.stop, c.bound) for c in cut]}")
    sys.exit(0)

import torch, torch.distributed as dist

torch.cuda.set_device(rank % torch.cuda.device_count())
dist.init_process_group("gloo")
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import fused_moe
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import (CombineKind, DispatchKind, ExpertComputeConfig,
                                                       MegaMoEGeometry, MegaMoEGfx1250, MegaMoERecipe)
from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight
from mori.cco import Communicator


def weights(first, count):
    """Experts [first, first + count): random MXFP4 values and scales, the same on every rank, shuffled as
    vLLM's AiterFlydslMxfp4Experts shuffles them."""
    w13 = torch.empty(count, 2 * I, H // 2, dtype=torch.uint8, device="cuda")
    w2 = torch.empty(count, H, I // 2, dtype=torch.uint8, device="cuda")
    s13 = torch.empty(count, 2 * I, H // 32, dtype=torch.uint8, device="cuda")
    s2 = torch.empty(count, H, I // 32, dtype=torch.uint8, device="cuda")
    for i in range(count):
        g = torch.Generator(device="cuda").manual_seed(7919 * (first + i) + 1)
        w13[i] = torch.randint(0, 256, w13[i].shape, dtype=torch.uint8, device="cuda", generator=g)
        w2[i] = torch.randint(0, 256, w2[i].shape, dtype=torch.uint8, device="cuda", generator=g)
        s13[i] = torch.randint(119, 122, s13[i].shape, dtype=torch.uint8, device="cuda", generator=g)
        s2[i] = torch.randint(119, 122, s2[i].shape, dtype=torch.uint8, device="cuda", generator=g)
    fp4, e8 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
    return (moe_shuffle_weight(w13.view(fp4), count, is_guinterleave=True, gate_up=True),
            moe_shuffle_weight(w2.view(fp4), count, is_guinterleave=False, gate_up=False),
            moe_shuffle_scale(s13.view(e8).view(-1, H // 32), count, is_guinterleave=True, gate_up=True),
            moe_shuffle_scale(s2.view(e8).view(-1, I // 32), count, is_guinterleave=False, gate_up=False))


compute = ExpertComputeConfig(activation=ActivationType.Silu, gate_mode=GateMode.INTERLEAVE.value,
                              quant_type=QuantType.per_1x32, swiglu_limit=float(os.environ.get("SWIGLU", 10)))


def build(tokens, wires=("bf16",)):
    """A MegaMoE of `tokens` a rank on a communicator of its own, as vLLM opens one window an arena."""
    recipe = MegaMoERecipe(dispatch=DispatchKind.COMPACT, combine=CombineKind.FUSED_SCATTER, dispatch_wire="fp4",
                           combine_wires=wires, compute=compute)
    geometry = MegaMoEGeometry(rank=rank, world_size=world, model_dim=H, inter_dim=I, experts=E, topk=K,
                               max_tokens_per_rank=tokens)
    if S1F:
        mm.check_s1f_plan_fits(recipe, geometry)  # what vLLM does before it builds; raises the same on every rank
    vmm = MegaMoEGfx1250.required_vmm_bytes(recipe, geometry) + (2 << 20)
    vals = [Communicator.get_unique_id() if rank == 0 else None]
    dist.broadcast_object_list(vals, src=0)
    comm = Communicator.init(world, rank, vals[0], per_rank_vmm=vmm)
    comm.barrier()
    mega = MegaMoEGfx1250.from_recipe(recipe, geometry, communicator=comm)
    comm.barrier()
    if rank == 0:
        print(f"built arena {tokens} tokens a rank, combine wires {wires}, {vmm / 2**30:.2f} GiB a rank", flush=True)
    return mega


if rank == 0:
    props = torch.cuda.get_device_properties(0)
    print(f"gpu_check world={world} H={H} I={I} E={E} K={K} MAXTOK={CAP} SMALL={SMALL} N={NS} "
          f"AITER_MEGA_S1F={os.environ.get('AITER_MEGA_S1F', '1')} "
          f"shared_memory_per_block={getattr(props, 'shared_memory_per_block', None)} "
          f"plan LDS limit used={mm.plan_lds_limit()}", flush=True)
big = build(CAP)
small = build(SMALL)
wired = build(CAP, ("bf16", CWIRE)) if CWIRE else None
w1, w2, w1s, w2s = weights(rank * EPR, EPR)
kw = dict(w1=w1, w2=w2, w1_scale=w1s, w2_scale=w2s)
if rank == 0:
    r1, r2, r1s, r2s = weights(0, E)
aux = torch.cuda.Stream()
e0, e1 = torch.cuda.Event(), torch.cuda.Event()
fails = 0


def sync():
    torch.cuda.synchronize(); dist.barrier()


def report(name, n, got, want, exact=True, cos_min=None):
    """rank 0: got against want; PASS on equality (exact), within the reference tolerance, or on the cosine."""
    global fails
    if rank != 0:
        return
    got, want = got.float(), want.float()
    d = (got - want).abs(); d[~torch.isfinite(d)] = 1e9
    cos = torch.nn.functional.cosine_similarity(got.flatten(), want.flatten(), dim=0).item()
    same = bool(torch.equal(got, want))
    tol = 0.02 * want.abs().mean().item() + 0.02 * want.abs()
    wrong = int((d > 4 * tol).any(1).sum())
    ok = same if exact else (cos >= cos_min if cos_min is not None else wrong == 0)
    fails += not ok
    print(f"check {name} n={n}: bit-identical {same} cos {cos:.6f} max err {d.max().item():.4f} "
          f"(mean abs {want.abs().mean().item():.3f}) wrong rows {wrong} {'PASS' if ok else 'FAIL'}", flush=True)


def call(mega, chunk, x, w, ids, shared=None, ready=None, wire=None):
    extra = {}
    if shared is not None: extra["shared_add"] = shared
    if ready is not None: extra["shared_ready"] = ready
    if wire is not None: extra["combine_wire"] = wire
    return mega(x, w, ids, recv_token_bound=chunk.bound, **kw, **extra)


def split_call(chunks, x, w, ids, shared):
    """vLLM's `_forward_gfx1250` for a step of several calls, in the SMALL arena."""
    out = x.new_empty(x.shape)
    for c in chunks:
        if c.start == c.stop:
            call(small, c, x.new_zeros((1, H)), w.new_zeros((1, K)),
                 torch.arange(K, dtype=torch.int32, device="cuda")[None])
        else:
            out[c.start:c.stop].copy_(call(small, c, x[c.start:c.stop], w[c.start:c.stop], ids[c.start:c.stop],
                                           None if shared is None else shared[c.start:c.stop]))
    return out


def timed(fn):
    ts = []
    for _ in range(REPS):
        dist.barrier()
        t = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    dist.barrier()
    return sorted(ts)[len(ts) // 2] * 1e6


for n0 in NS:
    toks = tokens_of(n0); n = toks[rank]
    try:
        g = torch.Generator(device="cuda").manual_seed(rank * 1000 + n0)
        x = torch.randn(n, H, device="cuda", dtype=torch.bfloat16, generator=g)
        ids = torch.stack([torch.randperm(E, device="cuda", generator=g)[:K] for _ in range(n)]).to(torch.int32)
        w = torch.rand(n, K, device="cuda", dtype=torch.float32, generator=g)
        shared = torch.randn(n, H, device="cuda", dtype=torch.bfloat16, generator=g)
        (one,) = mm.plan_step(toks, rank, n, 1, CAP, mm.MegaMoESettings(True, True, "fp4", True))
        cut = mm.plan_step(toks, rank, n, 1, SMALL, SETTINGS)
        if rank == 0:
            ref = fused_moe(x, r1, r2, w, ids, activation=compute.activation, gate_mode=compute.gate_mode,
                            quant_type=compute.quant_type, w1_scale=r1s, w2_scale=r2s, dtype=dtypes.bf16,
                            swiglu_limit=compute.swiglu_limit, quant_dtype_a=dtypes.fp4x2).float()
            torch.cuda.synchronize()
            print(f"n={n0}: tokens a rank {toks}, bound {one.bound}, SMALL arena calls {len(cut)}", flush=True)
        dist.barrier()
        base = call(big, one, x, w, ids).clone(); sync()
        report("base vs fused_moe over all experts", n0, base, ref if rank == 0 else base, exact=False)
        # the shared expert's rows in the combine
        y = call(big, one, x, w, ids, shared).clone(); sync()
        report("shared_add vs base + shared", n0, y, base + shared, exact=False)
        e0.record()
        with torch.cuda.stream(aux):
            e0.wait(); side = shared * 1.0; e1.record()
        y2 = call(big, one, x, w, ids, side, e1).clone(); sync()
        report("shared_ready (side stream) vs shared_add", n0, y2, y)
        # the plan ahead of the call (vLLM refuses the switch with S1F on: skipped here too)
        if not S1F:
            big.prefetch_compact_plan(ids, one.bound)
            y = call(big, one, x, w, ids).clone(); sync()
            report("prefetch vs base", n0, y, base)
        if len(cut) == 1:
            y = call(small, cut[0], x, w, ids).clone(); sync()
            report(f"small arena ({SMALL}) vs base", n0, y, base, exact=False)
            y = call(small, cut[0], x, w, ids, shared).clone(); sync()
            report(f"small arena ({SMALL}) shared_add vs base + shared", n0, y, base + shared, exact=False)
        else:
            y = split_call(cut, x, w, ids, None); sync()
            report(f"split into {len(cut)} calls vs base", n0, y, base, exact=False)
            y = split_call(cut, x, w, ids, shared); sync()
            report(f"split into {len(cut)} calls shared_add vs base + shared", n0, y, base + shared, exact=False)
        if wired is not None:
            y = call(wired, one, x, w, ids, wire=CWIRE).clone(); sync()
            report(f"combine wire {CWIRE} vs base (lossy)", n0, y, base, exact=False, cos_min=0.98)
            y = call(wired, one, x, w, ids).clone(); sync()
            report(f"combine wire built, bf16 step vs base", n0, y, base)

        def plain_add(): return call(big, one, x, w, ids) + shared
        def ahead(): big.prefetch_compact_plan(ids, one.bound); return call(big, one, x, w, ids, shared)
        t = {"base": timed(lambda: call(big, one, x, w, ids)), "base + add": timed(plain_add),
             "shared_add": timed(lambda: call(big, one, x, w, ids, shared))}
        if not S1F:
            t["prefetch + shared_add"] = timed(ahead)
        if len(cut) == 1:
            t[f"small arena ({SMALL}) shared_add"] = timed(lambda: call(small, cut[0], x, w, ids, shared))
        else:
            t[f"split into {len(cut)} calls shared_add"] = timed(lambda: split_call(cut, x, w, ids, shared))
        if wired is not None:
            t[f"wire {CWIRE}"] = timed(lambda: call(wired, one, x, w, ids, wire=CWIRE))
        if rank == 0:
            print(f"time n={n0} (us a call, median of {REPS}): " + ", ".join(f"{k} {v:.0f}" for k, v in t.items()),
                  flush=True)
    except Exception as e:  # noqa: BLE001
        fails += 1
        print(f"rank {rank} n={n0}: FAILED: {str(e)[:400]}", flush=True)
        traceback.print_exc()
        break
if rank == 0:
    print("done: all passed" if not fails else f"done: {fails} failed", flush=True)
os._exit(1 if fails else 0)
