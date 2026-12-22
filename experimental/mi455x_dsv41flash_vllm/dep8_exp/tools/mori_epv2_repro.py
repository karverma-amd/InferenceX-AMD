"""MoRI EPv2 dispatch/combine as vLLM's MoriEPv2All2AllManager builds it, one process a GPU (torchrun)."""
import os, sys, traceback
import torch, torch.distributed as dist

rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(rank)
dist.init_process_group("gloo")
H = int(os.environ.get("HIDDEN", 5120)); E = int(os.environ.get("EXPERTS", 384)); K = int(os.environ.get("TOPK", 6))
CAP = int(os.environ.get("MAXTOK", 32768)); NS = [int(x) for x in os.environ.get("N", "64").split(",")]
from mori.cco import Communicator
from mori.ops.dispatch_combine_v2 import EpDispatchCombineConfig, EpDispatchCombineOp
vals = [Communicator.get_unique_id() if rank == 0 else None]
dist.broadcast_object_list(vals, src=0)
comm = Communicator.init(world, rank, vals[0], per_rank_vmm=int(os.environ.get("VMM_GB", 16)) << 30)
torch.cuda.synchronize()
cfg = EpDispatchCombineConfig(rank=rank, world_size=world, data_type=torch.bfloat16, combine_mode="gather",
                              hidden_dim=H, max_num_inp_token_per_rank=CAP, num_experts_per_rank=E // world,
                              num_experts_per_token=K,
                              **({"schedule": tuple(tuple(None if v == "-" else int(v) for v in b.split(":")) for b in os.environ["SCHEDULE"].split(","))} if "SCHEDULE" in os.environ else {}),
                              **{k: int(os.environ[e]) for k, e in (("dispatch_block_num", "DBN"), ("warp_num_per_block", "DWPB"),
                                 ("combine_block_num", "CBN"), ("combine_warp_num_per_block", "CWPB")) if e in os.environ})
op = EpDispatchCombineOp(cfg, comm)
comm.barrier()
if rank == 0:
    print(f"op {type(op).__name__} H={H} E={E} K={K} cap={CAP} recv={cfg.effective_max_recv} "
          f"disp {cfg.dispatch_block_num}x{cfg.warp_num_per_block} comb {cfg.combine_block_num}x{cfg.combine_warp_num_per_block} "
          f"schedule={getattr(cfg, 'schedule', None)}", flush=True)
for n in NS:
    g = torch.Generator(device="cuda").manual_seed(rank * 1000 + n)
    x = torch.randn(n, H, device="cuda", dtype=torch.bfloat16, generator=g)
    ids = torch.stack([torch.randperm(E, device="cuda", generator=g)[:K] for _ in range(n)]).to(torch.int32)
    w = torch.rand(n, K, device="cuda", dtype=torch.float32, generator=g)
    try:
        out = op.dispatch(x, w, None, ids, return_routing=True)
        torch.cuda.synchronize()
        res = f"dispatch ok, recv {int(out[4].reshape(-1)[0])}"
        # every copy sent must arrive: the column sums of the received rows over the ranks against those sent
        nrecv = int(out[4].reshape(-1)[0])
        pes0 = torch.nn.functional.one_hot((ids // (E // world)).long(), world).amax(1).sum(1, keepdim=True).double()
        sent = (pes0 * x.double()).sum(0).cpu(); got = out[0][:nrecv].double().sum(0).cpu()
        dist.all_reduce(sent); dist.all_reduce(got)
        res += f"; dispatch column-sum err {(sent - got).abs().max().item():.3f}"
        # identity experts: every routed copy returns its token, so combine gives K times the input
        y = op.combine(out[0], routing=out[5])[0][:n]
        torch.cuda.synchronize()
        # one copy a destination rank (dispatch dedups a token's experts on one rank)
        pes = torch.nn.functional.one_hot((ids // (E // world)).long(), world).amax(1).sum(1, keepdim=True).float()
        e_k = (y.float() - K * x.float()).abs().max().item()
        e_pe = (y.float() - pes * x.float()).abs().max().item()
        bad = int((~torch.isfinite(y.float())).sum())
        d = (y.float() - pes * x.float()).abs(); d[~torch.isfinite(d)] = 1e9
        rows = (d > 0.1).any(1).nonzero().flatten()
        res += f"; wrong rows {rows.numel()} {rows[:6].tolist()} elems {int((d > 0.1).sum())}"
        res += f"; combine: max err against K x {e_k:.3f}, against (ranks hit) x {e_pe:.3f}, non-finite {bad}"
    except Exception as e:  # noqa: BLE001
        res = f"FAILED: {str(e)[:200]}"
        if rank == 0 and os.environ.get("TB"): traceback.print_exc()
    if rank == 0: print(f"n={n}: {res}", flush=True)
    dist.barrier()
if rank == 0: print("done", flush=True)
os._exit(0)
