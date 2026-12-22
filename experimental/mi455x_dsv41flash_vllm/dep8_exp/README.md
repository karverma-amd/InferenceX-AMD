# DeepSeek-V4.1-Flash on MI455X in vLLM: DEP8 at concurrency 256

DEP8 is TP1 with 8 data-parallel ranks and expert-parallel MoE, here over two 4-GPU MI455X hosts in one UALink pod.
It runs on the same image and patch series as the concurrency-1 results (`../README.md`, `../README_TP8.md`), with
twelve more patches (`../patches_dep8/`, 0027–0038) that are all off unless their switch is set.

**State (2026-12-22):** the server runs with five gfx1250 fast paths ported from what ATOM uses. Its one-hour
AgentX run gave interactivity P90 61.2 tok/s and 154,262 tok/s per GPU with no errors: 2.7 times the interactivity
and 2.1 times the throughput of vLLM's unported path (a 20-minute run). That is about 70% of the MI355X vLLM and
ATOM-on-MI455X throughput and 20–30% of their interactivity. Accuracy has not been measured with the new switches.

## Results

AgentX, concurrency 256, forced acceptance 3.51, 8 x MI455X. Interactivity P90 is the slow side (1 / ITL p90).

| Build | Window | Interactivity p50 / P90 (tok/s) | Total tok/s per GPU (output) | TTFT p50 / p90 (s) | Requests, errors |
|---|---|---|---|---|---|
| Unfused MoE, no router | 10 min, stopped | 10 / – | – | 25 / – | 866, 0 |
| Unfused MoE (baseline) | 20 min run | 27.8 / 22.9 | 74,857 (570) | 2.66 / 9.30 | 6,431, 0 |
| MegaMoE only | first 19 min of a stopped 1 h run | 28 / – | about 81,000 (590) | 2.56 / – | 7,013, 1 |
| All five ports | first 20 min of the 1 h run | 65.9 / 56.7 | 126,930 (952) | 1.41 / 4.72 | 10,236, 0 |
| **All five ports** | **1 h run** | **83.9 / 61.2** | **154,262 (1,087)** | **1.40 / 3.53** | 31,774, 0 |
| Reference: MI355X vLLM, 1 h | SemiAnalysisAI/InferenceX run 50246232215 | 239.6 / 213.8 | 213,952 (1,456) | 1.04 / 2.09 | 41,667, 11 |
| Reference: ATOM on MI455X, 1 h | `dsv41_455_vs_sa_agentic_recipe_20261220` | – / 327.9 | 232,752 (1,556) | | |

The "first N minutes" rows come from `tools/partial_stats.py` over aiperf's per-request export; on the finished
baseline run it reproduces the scored result exactly. The MegaMoE-only row's figures are the client's live
statistics, not the scored ones.

The server's own estimates (the `DP prefill hold` log lines) at the steady state of each run:

| Build | Decode step | Prefill cost per 1,000 tokens a rank |
|---|---|---|
| Unfused baseline | 79–100 ms | 31–41 ms |
| MegaMoE only | 93 ms | 31–38 ms |
| All five | 38–50 ms | 7–9 ms |
| MI355X vLLM (reference log) | 13.4 ms, at about 8 requests a rank | 9.2 ms |

## What was wrong, in order of what it cost

1. **No router.** One `vllm serve` holds all 8 ranks; without `vllm-router --policy consistent_hash
   --intra-node-data-parallel-size 8` a conversation's turns land on different ranks and the prefix caches hit 30%
   of the tokens instead of 94%. `dep8_serve.sh` now starts the router in the head's container (port 8001).
2. **Prefill attention.** vLLM's Triton prefill attention on gfx1250 takes 8.7 ms a layer for an 8,192-token chunk;
   aiter's OPUS kernel takes 0.5 ms. That one kernel was nearly the whole prefill cost, and prefill chunks ride in
   decode steps, so it set the inter-token latency too.
3. **The indexer** scored every key of the context for every decode row on all eight index layers.
4. **The mHC seam** ran as four launches where aiter has one (139 µs against 55 µs, about 80 seams a step).
5. **The MoE.** aiter's `MegaMoEGfx1250` helps only while the load is light: with prefill unfixed, the steady state
   of the MegaMoE-only run was the unfused baseline's.

The concurrency-1 parity does not carry over because it came from `--monokernel`, ATOM's own step kernel for one
request at a time, which bypasses vLLM's per-layer gfx1250 path instead of porting it. At DEP8 every step runs that
per-layer path, where vLLM gates most aiter fast paths to gfx950. `port_checks/atom_vs_vllm_kernels.md` is the
component-by-component comparison (code and log reading, not measured).

## The patches

`../patches_dep8/`, `git format-patch` against the image's vLLM with 0001–0026 applied. Every switch is off by
default; with all of them off the concurrency-1 paths are unchanged.

| Patch | Switch | What it does | GPU check | Numerics |
|---|---|---|---|---|
| 0027 | none (gfx1250 only) | MoRI EPv2 launch geometry for hidden 5120: dispatch 64x8, combine 64x16. MoRI's default 16-warp dispatch does not launch at this shape and an 8-warp combine returns wrong rows from 512 tokens a rank | `tools/mori_epv2_repro.sh` | same |
| 0028 | `--moe-backend aiter_mega_moe`; `VLLM_MEGA_MOE_STAGE1_FUSED`, `VLLM_MEGA_MOE_STAGE2_FUSED`, `MEGA_DISPATCH_WIRE` (fp4), `VLLM_MEGA_MOE_RECV_BOUND` | aiter's `MegaMoEGfx1250` (compact dispatch, grouped MXFP4 GEMMs, GEMM2-fused combine) on a CCO arena of the EPv2 manager | `tools/mega_moe_repro.sh` | FP4 activations (FP8 on the unfused path) |
| 0029, 0030 | `VLLM_DSV41_GFX1250_AITER_LINEAR=1`, `..._MIN_M` (256) | MXFP8 linears on aiter's gfx1250 GEMM for calls of 256 rows or more (slower than Triton below that, 1.4–3.9x faster at 4,096) | `port_checks/linear/` 29/29 | last-bit |
| 0031 | `VLLM_DSV41_GFX1250_MHC_FUSED=1`, `..._MXFP8=1` | The mHC seam with its RMSNorm as one aiter Mega-MHC launch, optionally writing the next GEMM's MXFP8 input | `port_checks/mhc/` all pass | last-bit |
| 0032 | `VLLM_DSV41_GFX1250_MLA_SPLITK=1`, `VLLM_DSV41_GFX1250_MLA_PREFILL_OPUS=1` | Decode attention on the split-K kernels with the inverse RoPE fused; prefill attention on aiter OPUS. Cache format unchanged | `port_checks/mla/` 46/46 | last-bit |
| 0033 | `VLLM_DSV41_GFX1250_MLA_AITER=1` | Decode and prefill on ATOM's kernel (`mla_sparse_prefill_v41`) over the V4.1 528-byte KV record, no prefill gather. **Not used in any run yet** | kernels pass; serving wiring never run | changes (MXFP8 queries, other key scales) |
| 0034 | `VLLM_DSV41_GFX1250_INDEXER_NATIVE=1`, `VLLM_DSV41_GFX1250_INDEXER_CANDIDATES=1` | Indexer scorers that read the MXFP4 key cache in place; candidate layers score only their candidate keys | `port_checks/indexer/` all pass, top-512 sets identical | same selections |
| 0035 | `VLLM_DSV41_GFX1250_DRAFT_META=1`, `VLLM_DSV41_GFX1250_DECODE_META=1`, `VLLM_DSV41_GFX1250_DRAFT_MOE_CONFIG=1` | Draft and target SWA metadata in fewer launches; grouped-GEMM rows for the 16-expert draft MoE. **In no run yet** | `port_checks/draft/` all pass | metadata identical; draft MoE last-bit |
| 0036 | `VLLM_MEGA_MOE_RECV_BOUND_COARSE=1` | The MegaMoE receive bound rounded to four significant bits, which stops a 1.2 ms config-table scan on eager MoE steps. **In no run yet** | none (no numeric change) | same |
| 0037 | `VLLM_MEGA_MOE_SHARED_ADD=1`, `VLLM_MEGA_MOE_MAX_TOKENS`, `VLLM_MEGA_MOE_DECODE_MAX_TOKENS`, `VLLM_MEGA_MOE_PLAN_PREFETCH=1`, `VLLM_MEGA_MOE_COMBINE_WIRE` | MegaMoE's combine adds the shared expert's output; an arena smaller than the scheduler's step (wider steps run as several calls), which is what lets S1F launch at 8 ranks; a second small arena for decode steps; a startup check of the S1F plan's shared memory. **Never run on a GPU** | `port_checks/mega2/`, not run | same, except the combine wire |
| 0038 | `VLLM_DSV41_GFX1250_STEP_PROFILE=1` | A measurement switch, not for scored runs: a few steps in every 64 run eager with synchronizing timers on all ranks at once, and each rank logs and dumps the step's time by phase and by component. **Never run on a GPU** | `port_checks/stepprof/`, not run | same |

The one-hour run used 0027–0034, with a 0034 that differs from the committed one by a comment and a line wrap.
The whole series passes the host test folders in the image without a GPU (466 passed, 36 skipped).

Host-only tests ship in the patches (`tests/models/deepseek_v4/amd/test_mega_moe_gfx1250.py`,
`tests/models/deepseek_v41/amd/test_gfx1250_*.py`, `test_mhc_fused_gfx1250.py`); each port's `report.md` under
`port_checks/` has its command and count.

## Run it

Both hosts need the image `rocm/vllm-dev:nightly_455_wip__torch__1216_b499`, the model, idle GPUs and the host
settings of `../README.md`. From this folder's parent on the head (g13-05):

```bash
./dep8.sh sync                      # this folder to the peer (PEER, default ctheliosr-rck-g02-g13-08)
./dep8.sh check                     # GPUs idle, host settings, UALink pod on both hosts

HEAD_MODEL_SRC=/mnt/data/jiaolyu/DeepSeek-V4.1-Flash MOE_BACKEND=aiter_mega_moe \
EXTRA_ENV="HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0 AITER_MEGA_S1F=0 AITER_LOG_LEVEL=WARNING \
 VLLM_DSV41_GFX1250_MHC_FUSED=1 VLLM_DSV41_GFX1250_MHC_FUSED_MXFP8=1 VLLM_DSV41_GFX1250_AITER_LINEAR=1 \
 VLLM_DSV41_GFX1250_MLA_SPLITK=1 VLLM_DSV41_GFX1250_MLA_PREFILL_OPUS=1 \
 VLLM_DSV41_GFX1250_INDEXER_NATIVE=1 VLLM_DSV41_GFX1250_INDEXER_CANDIDATES=1" ./dep8.sh start

O=$(cat runs/dep8/last_run)
until curl -sf localhost:8000/health >/dev/null; do sleep 15; done          # about 10 minutes

# AgentX through the router (port 8001); AIPERF_EXPERIMENTAL_FAST=1 for 20 minutes, 0 for one hour
tmux new -d -s mi455x_dep8 "PORT=8001 AIPERF_SERVER_METRICS_URLS=http://localhost:8000/metrics TP=8 GPU_COUNT=8 \
  CONC=256 TAG=dsv41flash_fp4_mi455x_vllm_dep8_conc256 TOKENIZER=/mnt/data/jiaolyu/DeepSeek-V4.1-Flash OUT=$O \
  SERVER_LOG=$O/node0/server.log AIPERF_EXPERIMENTAL_FAST=0 ./wait_and_bench.sh > $O/bench.out 2>&1"

python3 dep8_exp/tools/partial_stats.py $O/results_*/aiperf_artifacts/profile_export.jsonl 20     # while it runs
grep -cE "Traceback|hipError" $O/node0/server.log                                                # expect 0
./dep8.sh stop                      # SIGTERM, waits, prints VRAM and the kernel fault count
```

The unfused baseline is the same without `MOE_BACKEND` and the `VLLM_DSV41_*` switches. `dep8_serve.sh` lists every
knob; what it sets beyond the concurrency-1 `serve.sh`: `VLLM_MORI_EP_V2=1` (the image's MoRI reports no version),
`MORI_GPU_ARCHS=gfx1250 FLYDSL_GPU_ARCH=gfx1250`, `MORI_EP_TOKOFF_EXT=0` across hosts (HIP IPC handles do not cross
them), Engram tables on every rank (`embedding_across_dp` shares by file descriptor, one host only), and the MI355X
scheduler settings (128 sequences a rank, 32,768 batched tokens, the cross-DP prefill hold).

## Pending

1. **Accuracy** of the all-five build: GSM8K and `recall.py` with real
   verification (`SYNTHETIC=0`). Every port except the indexer changes numerics at least in the last bit, and
   MegaMoE moves the experts to FP4 activations. No accuracy has been measured on any DEP8 build.
2. **`VLLM_DSV41_GFX1250_MLA_AITER=1` (0033)**: its check shows decode attention 4.6x faster at 256 rows (a step
   carries about 150 rows a rank with the draft rows) and no prefill gather. Its cache planning, graph capture and
   draft steps have never run in a server; first start with `VLLM_DSV41_GFX1250_MLA_AITER_CHECK=1`.
3. **The draft-step patches** (0035, 0036; GPU check passed, in no server run yet). Estimated 1–3 ms a step.
4. **S1F** (aiter's stage-1 fused dispatch + GEMM1; 14 FFN launches a layer become 10 with it and
   `VLLM_MEGA_MOE_SHARED_ADD=1`, by reading the code). At 8 ranks x 32,768 tokens its plan kernel asks for more
   shared memory than a workgroup may have (`port_checks/s1f_ep8.md`; its "any size up to 24,576" is wrong, see
   `port_checks/mega2/report.md`). 0037's `VLLM_MEGA_MOE_MAX_TOKENS=16384` gives MegaMoE ATOM's arena size while the
   scheduler keeps 32,768. The hardware exception the one-host reproducer hit at 1,024 tokens is expected with two
   ranks on a GPU (the stage-1 kernel needs every workgroup resident), so it is no evidence against eight GPUs;
   S1F at 8 ranks with one rank a GPU is still unrun. Never run the reproducer with `NPROC=8` and S1F on.
   `pending_patches/aiter_s1f_plan_lds_cap.patch` is the alternative, an unapplied aiter backport.
5. **Where the decode step's time goes.** The step is 38–50 ms against roughly 11 ms implied by ATOM's result,
   and nothing measured says where the rest is. The tools are written and not yet run on a GPU: patch 0038's
   in-server breakdown (`tools/step_profile_report.py` reads its dumps), `tools/layer_bench.sh` (one decoder layer's
   components, switch by switch, on one GPU) and `tools/mega_moe_repro.sh "TIME=1"`. `port_checks/stepprof/report.md`
   has the commands and a launch inventory from reading the code: about 1,400 launches a decode step a rank (a
   plain layer 26, an index layer 38–44), of which 125–290 are issued from Python each step, 88 of those the
   attention metadata before the forward, and two CPU all-reduces across the hosts over TCP. An all-decode step
   replays one full graph; a step with any prefill on any rank runs 41 graph pieces with Python between them.
   Never timed: layer 20's candidate selection, a `torch.topk(2048)` over `[rows, 131072]` scores every step.
6. **Scheduling**, after the kernels: 16,384 batched tokens as ATOM, sequences a rank, the hold weights, `lpt_2d`
   EPLB (not in this image's vLLM, and refused with MegaMoE on gfx1250 for now).
7. **The fused shared expert** inside MegaMoE (refused on gfx1250 today) and Engram tables shared across hosts
   (fabric handles, as patch 0012 does for the step kernel).
8. Not looked at: why decode slows with context much more at 25 requests a rank than at 8 (`tools/ctx_load.py`).

## Files

| File | What it is |
|---|---|
| `../dep8_serve.sh` | One host's container: the patches, `vllm serve` with DP and EP, and the router on the head |
| `../dep8.sh` | Both hosts: `sync`, `check`, `start`, `status`, `stop` |
| `../patches_dep8/` | Patches 0027–0038 |
| `pending_patches/` | The unapplied aiter S1F backport draft |
| `port_checks/<port>/` | Each port's standalone GPU check (`gpu_check.sh`, written for `/tmp/rb_port/<port>`: set `TREE` to a patched vLLM checkout) and its report |
| `port_checks/atom_vs_vllm_kernels.md`, `port_checks/s1f_ep8.md` | The two investigations |
| `tools/mori_epv2_repro.*` | MoRI EPv2 dispatch and combine round trip on four GPUs, without vLLM |
| `tools/mega_moe_repro.*` | `MegaMoEGfx1250` against aiter's `fused_moe` on four GPUs; `TIME=1` times it. `NPROC=8` (two ranks a GPU) only with `AITER_MEGA_S1F=0` |
| `tools/layer_bench.*`, `tools/step_profile_report.py` | One decoder layer's components on one GPU (`TREE` = a patched vLLM checkout); the report over patch 0038's dumps |
| `tools/ctx_load.py` | Decode speed against context length and concurrency on a running server |
| `tools/partial_stats.py` | AgentX figures from a growing `profile_export.jsonl` |

Run folders are under `../runs/dep8/` on g13-05 (and `node1/` on g13-08), not in git.

## Hosts

| | g13-05 (head, ranks 0–3) | g13-08 (ranks 4–7) |
|---|---|---|
| GPUs | 4 x MI455X, 432 GiB each | the same |
| UALink | vPOD 7, accelerators 16–19 | vPOD 7, accelerators 28–31 |
| Model | `/mnt/data/jiaolyu/DeepSeek-V4.1-Flash` (`/data/DeepSeek-V4.1-Flash` is empty) | `/data/DeepSeek-V4.1-Flash` |
| `no_system_mem_limit`, `numa_balancing` | Y, 0 | Y, 0 |
| amdgpu `gpu_recovery`, `halt_if_hws_hang`, `mtype_local` | -1, 0, -1 on both; `../README.md` wants 0, 1, 0 (a driver reload), not changed | |

Every stop was `dep8.sh stop`: VRAM back to 0 on both hosts and no fault lines in the kernel log.
