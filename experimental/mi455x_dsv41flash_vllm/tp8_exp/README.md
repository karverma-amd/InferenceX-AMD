# TP8 experiments: what was measured, what was tried, what is next

State on 2026-12-20, written so the work can continue on another system. `../README_TP8.md` is the setup the results
use and how to run it; nothing here is needed for that. Everything below is TP8 over two hosts, concurrency 1, AgentX,
MXFP4 index keys and the three host switches unless a line says otherwise.

## Where it stands

| Run | Interactivity p50 (tok/s) | P90 (tok/s) | Note |
|---|---|---|---|
| vLLM step kernel, MXFP4 index keys, 20 minutes (12-19) | 1,649 | 1,588 | 183 requests, 0 errors: the result in `../README_TP8.md` |
| The same, one hour, cut at 47.3 minutes (12-19) | 1,631 | 1,585 | 318 requests; containers killed from outside; the trace's last 12 minutes (short requests) not served |
| vLLM step kernel, FP8 index keys, one hour (12-18) | 1,476 | 1,381 | 524 requests. On the 318 requests of the cut run: 1,441 / 1,379 |
| SGLang's port of the same kernel, one hour (12-19, the same two hosts, read from its run files) | 1,493 | 1,450 | On the 315 requests the cut run also served: 1,484 / 1,449 |
| Vera Rubin NVL72, Dynamo vLLM, TP8 on one node | 1,818 | 1,724 | From a comparison table shared in the team; not measured here |

The targets asked for so far: P90 1,600, then 1,680.

- A request's decode time in the 20-minute run fits 0.6054 ms a token plus 0.64 ms a request.
- P90 1,600 is about 17.5 µs less a step; without the fixed cost a request it would be about 1,606.
- P90 1,680 is about 115 µs less a step (of 2,113), or about 95 µs with the fixed cost gone.

## Where a step's time is

The default build: period 2.113 ms = target launch 1.903 + draft launch 0.177 + 0.033 between them. The numbers below
are of the measurement build (layer stamps, `VLLM_DSV41_MONO_GAP=1`: period 2.17 ms), rank 0; rank 4, on the other
host, reads the same within a few µs.

**The host is not on the step's path.** Every rank waits 1.49 ms for the previous target launch on every step and
issues the next one 0.086 ms after it (tables and checks 0.053, the launch 0.030).

**The target launch** (1,953 µs): entry 31, the layers 1,832, the tail (last layer, head, sampling, verification) 86.

| Layers | Front (A, kv, C; with the index query) | Scores | Selection | D | wo_a, wo_b, TP sum | FFN post, router, up/gate | Down | Push .. end | The layer |
|---|---|---|---|---|---|---|---|---|---|
| plain (30) | 5.6 | | | 1.9 | 8.0 | 11.3 | 3.0 | 5.2 | 41 |
| 2, 8, 14 (score every key) | 11.2–11.7 | 15.0–15.7 | 8.3–8.5 | 2.4 | 10.3 | 12.5 | 3.1 | 5.0 | 74–76 |
| 20 (every key, and the candidate blocks) | 10.7 | 24.3 | 14.3 | 2.4 | 11.1 | 12.5 | 3.1 | 4.7 | 88 |
| 24, 28, 32, 36 (the candidate blocks' keys) | 10.2–10.4 | 7.6–7.9 | 4.1–4.7 | 2.4 | 9.5 | 12.2 | 3.0 | 5.1 | 59–61 |

(µs; each cell a median over the CTAs and the sampled steps, so a row does not add up exactly.)

- The index stages are about 220 µs of a step: scores 101, selection 57, index query 41, about 28 in the later parts.
- About 60 of the 101 µs of scores do not depend on the context: a candidate layer (at most 16K keys) takes 7.7 µs.
  The scan of this slice's contexts (the trace's first three minutes, about 120K tokens) adds about 40 µs.
- With FP8 keys the same stamps read 36.5 µs (layers 2, 8, 14), 72 (layer 20) and 8.8 (24–36) for the scores.
- On layers 2, 8 and 14 the median CTA starts scoring 10 µs into the layer and the last one at 16–17; the selection
  ends at 34 µs for the median CTA and at 37–39 for the last.

**The draft launch** (177 µs): entry 4, its layers 47 and 39, then the last layer, draft head and Markov 87.

**A request's first served step.** Its target launch is 2.37 ms against 1.96 ms for the later ones (22 requests,
`tools/first_steps.py`); the first three launches cost a request 0.39 ms more than three steady ones (p90 0.63). The
cause is not found.

**The context** (the cut one-hour run, `tools/compare_requests.py`):

| Minutes of traffic | Requests | Median input (tokens) | p50 | P90 |
|---|---|---|---|---|
| 0–10 | 99 | 120K | 1,650 | 1,574 |
| 10–20 | 80 | 161K | 1,659 | 1,625 |
| 20–30 | 51 | 392K | 1,627 | 1,610 |
| 30–40 | 51 | 520K | 1,604 | 1,580 |
| 40–47 | 37 | 611K | 1,595 | 1,578 |

MXFP4 over FP8 keys, per request, grows with the input: 1.10 under 50K tokens, 1.11 (50–150K), 1.12 (150–300K), 1.14
(300–500K), 1.15 over 500K.

## What was tried

| Change | Result | Where |
|---|---|---|
| MXFP4 indexer K cache (0022, 0023) | Adopted. P90 1,379 to 1,585 on the same 318 requests; GSM8K 1,257 of 1,319 with either key format | `../patches_tp8_next/` |
| `VLLM_DSV41_MONO_HOLD_OUTPUT=1` (0021) | Adopted (12-18): the fixed cost a request 3.6 to 0.6 ms | `../patches_tp8/` |
| `VLLM_DSV41_MONO_NOFENCE_EVENT=1` (0024: the target launch's event without HIP's system-scope fence) | No gain: p50 1,639, P90 1,580, period 2.126 ms | `../patches_tp8_next/README.md` |
| `GPU_MAX_HW_QUEUES=1` | No gain: p50 1,645, P90 1,592, period 2.122 ms | the same |
| The indexer's row split (`VLLM_DSV41_MONO_INDEX_SPLIT=1`: each verify row scored and selected on one rank) | Slower: p50 1,604, P90 1,540, target launch +59 µs. Its check build passed on 8 ranks. It loses at every input length (split / baseline 0.966 under 50K tokens to 0.977 at 300–400K) | `../patches_tp8_wip/` |
| A step's outputs and status in one launch (`VLLM_DSV41_MONO_ONE_STREAM=1`) | Not run in a server. On one GPU its stores arrive and it costs 14.1 µs of host time a call against 11.3 for what it replaces; the host has 1.49 ms of slack | `../patches_tp8_wip/`, `tools/epilogue_check.py` |
| NVFP4 KV cache (12-18, FP8 index keys) | No change: a plain layer 43.7 µs against 43.6 | below |
| `--async-scheduling-depth` | Reported by the team as tried with no gain. No run of it is in this folder | |

The three runs of one build (the baseline and the two host switches) span P90 1,580 to 1,592: that is what two runs
differ by.

## What the other stacks do (their code, read 12-19 and 12-20)

- **vLLM's NVIDIA specialized decode** (`vllm/models/deepseek_v41/nvidia/specialized_decode/`, GB300; Rubin is
  admitted by vllm-project/vllm #66657). It shards the dense indexer's rows over the TP ranks only from 12 rows (two
  requests): "a single request's slices save less than the all-gathers cost". At one request every rank scores every
  row, as here.
- **vllm-project/vllm #64364** (TP4 C1 on GB300, P90 892 to 964). Its indexer items are the top-k and remap of the
  candidate layers in one kernel, and layer 20's candidate-block selection off the main stream. Both are already in
  this kernel: the selection lifts a compacted column to its row as it picks, and layer 20's block selection runs on
  its own CTA groups while D waits only for the top-512.
- **vllm-project/vllm #69694** (measured on VR200): the index query, the cache writes and the candidate selection
  beside same-layer work, the first reader waiting. This kernel does so inside one launch: the index chain starts on
  the attention's query blocks, the compressor and the key write run beside it, and weights are prefetched ahead of
  the waits.
- **TensorRT-LLM** (`cpp/tensorrt_llm/kernels/csa2Indexer/`, `tensorrt_llm/_torch/attention/backends/sparse/csa2/`).
  Top-k seeded from the previous step's picks (here: a cutoff kept a row across steps), candidate pages prefetched
  (here too), and the candidate layers' scores and selection in one launch (here: two stages with a handoff). It
  splits the indexer over the ranks in prefill only, above 8,192 tokens a chunk.
- **SGLang's gfx1250 port** (the same ATOM kernel). Changes it has that are not here: the first round's drafts on the
  kernel's draft launch (about 3 ms a request there), and the mHC statistics fused in prefill (its TTFT 125 to 106
  ms); its other changes of 12-19 are in SGLang's own scheduler and prefix cache. Its row split is a port of this
  one and has no finished run; it also carries this folder's layer stamps.
- **SGLang on 12-20** (its run files on both hosts, TP4 on one host each; the image is unchanged, the kernel tree is
  mounted over it). Two kernel changes it now runs by default, neither of which is here:
  - *The next layer's stage-A weights earlier* (`wqkv_early`): the 160 column-owner CTAs prefetch the next layer's
    `wqkv` tile before their TP-sum receive poll instead of after their attention post. A cache hint only. Its
    slices: target launch 2.234 to 2.212 ms (two pairs).
  - *The index front before stage C* (`idx_front_early`): on the indexer layers the index query, the head weights,
    the compressor GEMM and their count run before the attention's stage C, and C runs while those stores drain
    (mode 2: the compressor GEMM after C as well). Its slices: target launch 2.238 to 2.208 ms (mode 1) and 2.193
    (mode 2).
  - Both in 20-minute runs: target launch 2.131 to 2.114 ms, P90 1,451 (12-19) to 1,460; 1,466 with a change in
    SGLang's own GEMM configs. Its GSM8K run with them: no step declined.
  - Tried there and dropped: an Engram change (target launch 2.254 to 2.291 ms). Its row split at TP4: target launch
    +61 and +67 µs on the two hosts, slower, as here at TP8.
  - Its one-hour TP4 run of that day: p50 1,485, P90 1,437.
- **ATOM.** The images on these hosts (`main` at 2aaec2ffc of 12-07 and 6395a90f7 of 12-17) have the older gfx1250
  step kernel; the C1 kernels here are from its pull request 4542 (c7217c23f).

## Candidates (none proven)

| Candidate | What the numbers say | State |
|---|---|---|
| SGLang's two kernel changes of 12-20 (above) | 17 µs of target launch in its TP4 result runs, 22 and 44 µs in its slices; 17.5 µs a step is P90 1,600 here | Ported on the CPU, not run: `../patches_tp8_front/` (`VLLM_DSV41_MONO_WQKV_EARLY`, `VLLM_DSV41_MONO_INDEX_FRONT`) |
| A request's first served step | 0.39 ms a request; P90 is set by short answers, so up to about +18 tok/s | Cause not found. `tp8_slices.sh` arms `trace` and `hold` log what is queued before it |
| The index stages' fixed costs | The scores' floor 7.7 µs on each of 8 layers, the selection's last CTAs 3–5 µs behind the median, the index query 5 µs a layer | Kernel work; each piece unmeasured |
| The draft launch | 177 µs a step, 87 of it the last layer, head and Markov | Not profiled inside |
| The plain layers | 1 µs off each layer is 40 µs a step. TP8 is 4% faster a step than TP4 with twice the GPUs, so a layer waits on handoffs and exchanges more than it computes | No lead yet |
| The target launch's entry and tail | 31 and 86 µs | Not examined |

If the candidates below the first row all gave what the table allows, P90 would be about 1,620 to 1,650. 1,680 needs a gain in the plain
layers as well.

Not P90: TTFT (146 ms here against SGLang's 106 ms: vLLM's regular prefill path); the `StepTimeout` of the FP8
reference run at TP4 (12-19, target launch 18803, STOP `0x92e4`, all four ranks, cause not found; it has not
happened with MXFP4 keys).

## Next steps, in order

0. **Run SGLang's two kernel changes of 12-20, ported in `../patches_tp8_front/`** (each behind a switch, off by
   default; the default builds' hashes unchanged; 242 host tests at TP4 and TP8; not run on a GPU):
   `tmux new -d -s mi455x_test "STAGES='front_gsm8k run front' ./tp8_next_queue.sh"` (the recall checks and GSM8K with
   both, a same-session baseline, the 20-minute run with both; about 70 minutes), then
   `STAGES='wqkv ifront1 ifront2 front_profile' ./tp8_next_queue.sh` for each alone and the stage profile. It is the
   only change on this list with a measured gain on this kernel family.
1. **A finished one-hour run** (67 minutes on both hosts, nobody else on them):
   `tmux new -d -s mi455x_test "FAST=0 STAGES=run ./tp8_next_queue.sh"`
2. **The first served step**, two 8-minute slices of the measurement build with MXFP4 keys:
   `NEXT=1 INDEX_DTYPE=mxfp4 ARMS='trace hold' ./tp8_slices.sh`, then
   `tp8_exp/tools/first_steps.py runs/tp8/slices_*/hold/node0/server.log`. The slice's own summary prints the GPU
   work queued before each request's first step.
3. **The stage profile at long contexts** (the one above is of 120K-token contexts; the hour's P90 is set at 500K and
   more). The profile arm with the stage stamps, run long enough to reach them:
   `SLICE_S=2700 NEXT=1 NEXT_DIR="$PWD/patches_tp8_next $PWD/patches_tp8_wip" ARMS=mxfp4 ./tp8_slices.sh`.
   `layer_profile.py` prints medians over every sampled step: it needs a step-range option to read the long contexts
   alone (each record carries its step number).
4. **Which handoff a plain layer waits on**: `layer_profile.py --roles` already prints each part by groups of 32 CTA
   roles; the slices' `slices.log` has it for every profile above.
5. **Kernel work** on what 2 to 4 show, the scores' floor of the candidate layers first (the same code on four layers,
   independent of the context). Every change: the host tests at TP4 and TP8, the default build's hash unchanged when
   its switch is off, `recall.py` and GSM8K with real verification, then a 20-minute run against a same-session
   baseline.

`tp8_slices.sh` does not watch for other jobs; `tp8_next_queue.sh` does (its stages `profile`, `splitcheck`, `split`,
`split_gsm8k`, `onestream`, `front`, `front_gsm8k`, `wqkv`, `ifront1`, `ifront2`, `front_profile` cover the
experiments above; `NEXT_DIR` in its environment adds the stage stamps to
`profile`).

## Moving to another system

What is only on `ctheliosr-1b112-b09-2` and not in this repository: the run folders under `runs/` (the result runs are
in `../results/` as zips), and the vLLM working tree. The working tree is exactly the patch files, on the image's vLLM:

```bash
# the tree (checked 12-20: the 29 patches apply and give the working tree's files)
IMAGE=rocm/vllm-dev:nightly_455_wip__torch__1216_b499
mkdir vllm455 && cd vllm455 && git init -q -b master
docker create --name mi455x_test_tree $IMAGE && docker cp mi455x_test_tree:/opt/venv/lib/python3.14/site-packages/vllm vllm && docker rm mi455x_test_tree
printf '__pycache__/\n*.pyc\n' > .gitignore && git add -A . && git commit -qm "vLLM from $IMAGE"
F=/path/to/experimental/mi455x_dsv41flash_vllm
git am $F/patches_tp8/*.patch $F/patches_tp8_next/*.patch      # the results' tree (24 commits)
git am $F/patches_tp8_wip/*.patch                              # the experiments on top (5 more)
```

`patches_tp8_front/` (two patches) goes on the results' tree instead of `patches_tp8_wip/`: the two sets do not
combine.

What a new pair of hosts needs, beyond `../README_TP8.md`'s "Run it":

- The two hosts in one UALink pod (`tp8_two_node.sh check` and `fabric` say so), the image and the model at the same
  paths on both, this repository at the same path on both, key-based `ssh` from the leader.
- `PEER=<the other host>` for every `tp8_*.sh` script (the default is `ctheliosr-1b112-b09-1`); `NET_IF` when the
  interface towards it is not the one its name routes to.
- `DATA=<gsm8k_test.jsonl>` for the GSM8K stage (the default is a path on this system).
- On one host only, the TP4 setup of `../README.md` runs the same patches.

## This folder

| File | What it is |
|---|---|
| `tools/compare_requests.py` | Two AgentX runs request by request: the requests both served, 10-minute windows, the ratio by input length |
| `tools/first_steps.py` | A request's first served steps against its steady ones, from a measurement build's log |
| `tools/epilogue_check.py` | The one-launch output path on one GPU: `VTREE=<tree> GPU=0 tools/vrun.sh epilogue_check.py` |
| `tools/split_builds.py` | Compile-only: the row split's builds and hashes, a rank with rows and one without: `VTREE=<tree> tools/py.sh 8 split_builds.py` |
| `tools/vrun.sh`, `tools/py.sh` | Python in the image with the tree's changed files over the installed vLLM (`GPU=` adds devices), or with its step-kernel package mounted (no GPU) |

The measurement scripts are in the parent folder: `tp8_slices.sh` (short slices of the measurement build),
`layer_profile.py` (the layer and stage profile), `stream_probe.py` (chunk arrival times), `index_cache_check.sh`
(the MXFP4 cache on one GPU against a torch reference).

| Runs' files | Zip in `../results/` |
|---|---|
| The no-fence event, one hardware queue, the layer profile | `dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_mxfp4_index_host_arms_agentx_20min_20261219.zip` |
| The stage profile | `dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_mxfp4_index_stage_profile_20261219.zip` |
| The row split: its check slice and its 20-minute run | `dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_mxfp4_index_row_split_agentx_20min_20261219.zip` |
| The one-hour run cut at 47 minutes | `dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_mxfp4_index_agentx_1h_cut_at_47min_20261219.zip` |
| FP8 index keys (12-18): the one-hour run, a 20-minute run, GSM8K | `dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_agentx_perf_20261218.zip`, `..._agentx_20min_20261218.zip`, `..._gsm8k_accuracy_20261218.zip` |

## Earlier measurements (FP8 index keys, 2026-12-18)

The one-hour run: p50 1,476, P90 1,381, ITL p50 0.678 ms, TTFT p50 147 ms, step period 2.425 ms, target launch 2.211
ms, 524 requests, 0 errors. GSM8K 1,257 of 1,319 (95.30%).

Short slices (`tp8_slices.sh`, 2–2.5 minutes of traffic, the measurement build), rank 0:

| Arm | Step period (ms) | Target launch (ms) | Before the draft | Draft launch | After it |
|---|---|---|---|---|---|
| `base` (switches off) | 2.455 | 2.213 | 0.028 | 0.173 | 0.036 |
| `both` (`TABLE_REUSE`, `ROUND`) | 2.433 | 2.212 | 0.022 | 0.177 | 0.018 |
| `kvfp4` (both, the NVFP4 KV cache) | 2.415 | 2.196 | 0.022 | 0.180 | 0.016 |
| `hold` (both, `HOLD_OUTPUT`) | 2.415 | 2.203 | 0.022 | 0.174 | 0.016 |

- **The layer profile**: entry 33 µs; 30 plain layers 44.4 µs each; indexer layers 2, 8, 14 about 100 µs each, layer
  20 141 µs, layers 24–36 65 µs each; the tail 88 µs. The eight indexer layers cost 345 µs over plain ones.
- **The step follows the context.** Over the hour the requests grow from a median of 120K input tokens to 600K; the
  target launch went from 2.11 to 2.32 ms, the interactivity median from 1,485 to 1,381 tok/s.
- **P90 is set by short answers.** Without the hold-output switch a request's decode time fit 0.676 ms a token plus
  4.0 ms a request: the first token left while the regular path still drew the first drafts (about 2.5 ms of GPU
  work), and the kernel's first step queued behind them. The switch releases a regular step's tokens when its drafts
  are drawn: the first token is about 2 ms later, the request ends when it did, and the fixed cost went from 3.61 to
  0.62 ms a request (short answers' median 1,224 to 1,373 tok/s, TTFT p50 147 to 149 ms).
