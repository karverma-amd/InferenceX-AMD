"""aiter's MegaMoEGfx1250 over a cco communicator, one process a GPU (torchrun), against aiter's fused_moe
over all the experts on one GPU (no expert parallel) with the same weights and activation format."""
import os, traceback
import torch, torch.distributed as dist

rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(rank % torch.cuda.device_count())
dist.init_process_group("gloo")
H = int(os.environ.get("HIDDEN", 5120)); I = int(os.environ.get("INTER", 2304))
E = int(os.environ.get("EXPERTS", 384)); K = int(os.environ.get("TOPK", 6))
CAP = int(os.environ.get("MAXTOK", 32768)); NS = [int(x) for x in os.environ.get("N", "64").split(",")]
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
