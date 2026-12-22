"""aiter's MegaMoEGfx1250 over a cco communicator, one process a GPU (torchrun), against aiter's fused_moe
over all the experts on one GPU (no expert parallel) with the same weights and activation format.

TIME=1 (this copy's addition; without it the script is the correctness check it was): no reference, no comparison;
for each token count a rank of N (default 6,48,150,192,512,1024) the median time of mega() over ITERS calls (30),
each followed by torch.cuda.synchronize and a barrier, for each receive bound of BOUNDS (default all four):
  none         recv_token_bound=None: the GEMM grids cover the whole arena (VLLM_MEGA_MOE_RECV_BOUND=0)
  exact        the group's token count, the same value every call (VLLM_MEGA_MOE_RECV_BOUND=1 on a steady step)
  exact-fresh  a bound aiter has not seen before on every call (the count + the call's number): what
               VLLM_MEGA_MOE_RECV_BOUND=1 costs when the step's rows change every step (aiter looks its tiles up
               by the bound and keeps the answer per value)
  coarse       exact-fresh's counts rounded up to four significant bits (VLLM_MEGA_MOE_RECV_BOUND_COARSE=1)
It prints one table: microseconds, rank 0's median and the slowest rank's. SELFTEST=1 runs the table code on fake
timings on a CPU and exits."""
import os, statistics, time, traceback

TIME = os.environ.get("TIME", "0") == "1"
ITERS = int(os.environ.get("ITERS", 30))
BOUND_MODES = [m for m in os.environ.get("BOUNDS", "none,exact,exact-fresh,coarse").split(",") if m]
KNOWN_MODES = ("none", "exact", "exact-fresh", "coarse")


def coarse_bound(bound):
    """vllm.models.deepseek_v4.amd.mega_moe_gfx1250.coarse_bound: the smallest count of at most four
    significant bits that is not below `bound`."""
    shift = bound.bit_length() - 4
    if shift <= 0:
        return bound
    return ((bound + (1 << shift) - 1) >> shift) << shift


def bound_for(mode, total, call, arena):
    """The recv_token_bound of one timed call: None is the full arena. Every rank computes the same value."""
    if mode == "none":
        return None
    if mode == "exact":
        bound = total
    elif mode == "exact-fresh":
        bound = total + call
    elif mode == "coarse":
        bound = coarse_bound(total + call)
    else:
        raise ValueError(f"BOUNDS: unknown mode {mode!r}; known: {', '.join(KNOWN_MODES)}")
    return bound if bound < arena else None


def median_us(seconds):
    return statistics.median(seconds) * 1e6 if seconds else float("nan")


def time_table(ns, modes, cells, world):
    """`cells[(n, mode)]` = (rank 0's median us, the slowest rank's median us) or a string (a failure)."""
    lines = [f"mega time: microseconds a mega() call, median of {ITERS}, {world} ranks; rank 0 / slowest rank",
             "mega time: " + f"{'tokens a rank':>13s}" + "".join(f" | {m:^19s}" for m in modes)]
    for n in ns:
        row = f"mega time: {n:>13d}"
        for m in modes:
            c = cells.get((n, m))
            if c is None:
                row += f" | {'-':^19s}"
            elif isinstance(c, str):
                row += f" | {c[:19]:^19s}"
            else:
                row += f" | {c[0]:9.1f} {c[1]:9.1f}"
        lines.append(row)
    return lines


if os.environ.get("SELFTEST") == "1":
    assert [coarse_bound(b) for b in (1, 15, 16, 17, 100, 1200, 1201)] == [1, 15, 16, 18, 104, 1280, 1280]
    assert bound_for("none", 48, 3, 1000) is None and bound_for("exact", 48, 3, 1000) == 48
    assert bound_for("exact-fresh", 48, 3, 1000) == 51 and bound_for("coarse", 48, 3, 1000) == 52
    assert bound_for("exact", 2000, 0, 1000) is None
    assert len({bound_for("coarse", 1200, i, 1 << 30) for i in range(30)}) < len(
        {bound_for("exact-fresh", 1200, i, 1 << 30) for i in range(30)})
    fake = {(n, m): (100.0 + n + 7 * i, 120.0 + n + 7 * i) for n in (6, 48) for i, m in enumerate(KNOWN_MODES)}
    fake[(48, "coarse")] = "FAILED: fake"
    del fake[(6, "exact")]
    print("\n".join(time_table([6, 48], list(KNOWN_MODES), fake, 8)))
    assert abs(median_us([1e-6, 3e-6, 2e-6]) - 2.0) < 1e-9
    print("selftest ok")
    raise SystemExit(0)

import torch, torch.distributed as dist

rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(rank % torch.cuda.device_count())
dist.init_process_group("gloo")
H = int(os.environ.get("HIDDEN", 5120)); I = int(os.environ.get("INTER", 2304))
E = int(os.environ.get("EXPERTS", 384)); K = int(os.environ.get("TOPK", 6))
CAP = int(os.environ.get("MAXTOK", 32768))
NS = [int(x) for x in os.environ.get("N", "6,48,150,192,512,1024" if TIME else "64").split(",")]
REPS = int(os.environ.get("REPS", 2)); BOUND = os.environ.get("BOUND", "1") == "1"
S1 = os.environ.get("STAGE1", "1") == "1"; S2 = os.environ.get("STAGE2", "1") == "1"
WIRE = os.environ.get("WIRE", "fp4"); CWIRE = os.environ.get("CWIRE", "bf16")
EPR = E // world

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
                              quant_type=QuantType.per_1x32, swiglu_limit=float(os.environ.get("SWIGLU", 0)))
recipe = MegaMoERecipe(dispatch=DispatchKind.COMPACT if S1 else DispatchKind.MORI,
                       combine=CombineKind.FUSED_SCATTER if S2 else CombineKind.MORI, dispatch_wire=WIRE,
                       combine_wires=("bf16",) if CWIRE == "bf16" else ("bf16", CWIRE), compute=compute)
geometry = MegaMoEGeometry(rank=rank, world_size=world, model_dim=H, inter_dim=I, experts=E, topk=K,
                           max_tokens_per_rank=CAP)
vmm = MegaMoEGfx1250.required_vmm_bytes(recipe, geometry) + (2 << 20)
vals = [Communicator.get_unique_id() if rank == 0 else None]
dist.broadcast_object_list(vals, src=0)
comm = Communicator.init(world, rank, vals[0], per_rank_vmm=vmm)
comm.barrier()
mega = MegaMoEGfx1250.from_recipe(recipe, geometry, communicator=comm)
comm.barrier()
w1, w2, w1s, w2s = weights(rank * EPR, EPR)
if rank == 0:
    print(f"mega dispatch={recipe.dispatch.value} wire={WIRE} combine={recipe.combine.value} "
          f"combine_wires={recipe.combine_wires} H={H} I={I} E={E} K={K} cap={CAP} world={world} "
          f"vmm {vmm / 2**30:.2f} GiB bound={BOUND}", flush=True)
    r1, r2, r1s, r2s = weights(0, E)
    qa = {"fp8": dtypes.fp8, "fp4": dtypes.fp4x2}.get(WIRE)

RAGGED = [int(v) for v in os.environ["RAGGED"].split(",")] if "RAGGED" in os.environ else None
if TIME:
    cells = {}
    for n0 in NS:
        n = n0 + (RAGGED[rank] if RAGGED else 0)
        total = world * n0 + (sum(RAGGED) if RAGGED else 0)
        g = torch.Generator(device="cuda").manual_seed(rank * 1000 + n)
        x = torch.randn(n, H, device="cuda", dtype=torch.bfloat16, generator=g)
        ids = torch.stack([torch.randperm(E, device="cuda", generator=g)[:K] for _ in range(n)]).to(torch.int32)
        w = torch.rand(n, K, device="cuda", dtype=torch.float32, generator=g)
        for mode in BOUND_MODES:
            stat = torch.zeros(2, dtype=torch.float64)  # [this rank failed, its median us]
            try:
                def call(i):
                    mega(x, w, ids, w1=w1, w2=w2, w1_scale=w1s, w2_scale=w2s,
                         recv_token_bound=bound_for(mode, total, i, world * CAP),
                         combine_wire=CWIRE if os.environ.get("USE_CWIRE") else None)
                    torch.cuda.synchronize()
                # warm calls use the timed calls' bounds shifted far away, so `exact-fresh` stays fresh
                for i in range(3):
                    call(0 if mode in ("none", "exact") else 100000 + i)
                    dist.barrier()
                times = []
                for i in range(ITERS):
                    dist.barrier()
                    t0 = time.perf_counter()
                    call(1 + i)
                    times.append(time.perf_counter() - t0)
                stat[1] = median_us(times)
            except Exception as e:  # noqa: BLE001
                stat[0] = 1.0
                print(f"rank {rank} n={n} {mode}: FAILED: {str(e)[:300]}", flush=True)
                if os.environ.get("TB"): traceback.print_exc()
            mine = float(stat[1])
            dist.all_reduce(stat, op=dist.ReduceOp.MAX)
            cells[(n0, mode)] = "FAILED (rank lines)" if stat[0] > 0 else (mine, float(stat[1]))
    if rank == 0:
        print("\n".join(time_table(NS, BOUND_MODES, cells, world)), flush=True)
        print("done", flush=True)
    os._exit(0)
for n0 in NS:
    # RAGGED: rank r sends n + RAGGED[r] tokens; the bound is the group's sum, as vLLM passes it
    n = n0 + (RAGGED[rank] if RAGGED else 0)
    total = world * n0 + (sum(RAGGED) if RAGGED else 0)
    g = torch.Generator(device="cuda").manual_seed(rank * 1000 + n)
    x = torch.randn(n, H, device="cuda", dtype=torch.bfloat16, generator=g)
    ids = torch.stack([torch.randperm(E, device="cuda", generator=g)[:K] for _ in range(n)]).to(torch.int32)
    w = torch.rand(n, K, device="cuda", dtype=torch.float32, generator=g)
    res = []
    try:
        if rank == 0:
            ref = fused_moe(x, r1, r2, w, ids, activation=compute.activation, gate_mode=compute.gate_mode,
                            quant_type=compute.quant_type, w1_scale=r1s, w2_scale=r2s, dtype=dtypes.bf16,
                            swiglu_limit=compute.swiglu_limit, **({} if qa is None else {"quant_dtype_a": qa})).float()
            torch.cuda.synchronize()
        dist.barrier()
        for _ in range(REPS):
            y = mega(x, w, ids, w1=w1, w2=w2, w1_scale=w1s, w2_scale=w2s,
                     recv_token_bound=total if BOUND and total < world * CAP else None,
                     combine_wire=CWIRE if os.environ.get("USE_CWIRE") else None)
            torch.cuda.synchronize()
            dist.barrier()
            if rank == 0:
                y = y[:n].float(); d = (y - ref).abs(); d[~torch.isfinite(d)] = 1e9
                tol = 0.02 * ref.abs().mean().item() + 0.02 * ref.abs()
                rows = (d > 4 * tol).any(1).nonzero().flatten()
                cos = torch.nn.functional.cosine_similarity(y.flatten(), ref.flatten(), dim=0).item()
                res.append(f"cos {cos:.5f} max err {d.max().item():.3f} (ref mean abs {ref.abs().mean().item():.3f}) "
                           f"wrong rows {rows.numel()} {rows[:6].tolist()}")
    except Exception as e:  # noqa: BLE001
        res.append(f"FAILED: {str(e)[:300]}")
        if os.environ.get("TB"): traceback.print_exc()
        if rank != 0: print(f"rank {rank} n={n}: {res[-1]}", flush=True)
    if rank == 0: print(f"n={n0}: " + " | ".join(res), flush=True)
if rank == 0: print("done", flush=True)
os._exit(0)
