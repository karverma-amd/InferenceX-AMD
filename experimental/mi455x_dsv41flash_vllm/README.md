# DeepSeek-V4.1-Flash on MI455X (gfx1250) in vLLM: TP4 concurrency-1 mono decode

Patches for vLLM that serve each DSpark decode step of one request as ATOM's gfx1250 step kernel
(ROCm/ATOM pull request 4540: one persistent FlyDSL kernel a TP rank) instead of vLLM's per-layer
kernels, plus the scripts to serve, check and benchmark it. `DESIGN.md` says how it works.

| File | What it is |
|---|---|
| `patches/` | The vLLM patch series (14 patches, `git format-patch`), against the vLLM inside `rocm/vllm-dev:nightly_455_wip__torch__1216_b499` |
| `patches_untested/` | Patches that pass the host tests but have not run on a GPU (0015); `ab_fix_queue.sh` / `slices.sh` arm `next` adds them |
| `serve.sh` | Starts the server in Docker; applies `patches/` to the image's vLLM first |
| `bench.sh`, `wait_and_bench.sh` | The InferenceX AgentX client at concurrency 1 (one hour by default) |
| `gsm8k.py` | GSM8K accuracy of the running server (stdlib only) |
| `run_tests.sh` | The host-only tests of the patches (no GPU) |
| `ab_queue.sh` | The 0007 A/B (20-minute runs of 0001–0006 against 0001–0007 and its switches) |
| `ab_fix_queue.sh` | The host-round A/B: 0001–0007 against `patches/` (20-minute runs; container `c1run`) |
| `slices.sh` | Short measurement slices (`VLLM_DSV41_MONO_GAP=1`) of `patches/` with its switches |
| `patches_tp8_pr4542/` | The earlier series on ATOM's TP8 kernel (pull request 4542), kept for the TP8 work; not used here |
| `patches_tp8_base/` | 0008–0022 on top of `patches/0001–0007`, for TP8 over two 4-GPU hosts: ATOM's #4542 kernels on vLLM's caches (the only step kernels here that build at TP8), the host-round fixes and switches, peer buffers over HIP fabric handles, the layer-stamps measurement build. See "TP8 over two hosts" |
| `tp8_two_node.sh` | The two-node TP8 server: `sync`, `check`, `fabric`, `start`, `status`, `stop` (rank 0 here, rank 1 on `PEER` over ssh) |
| `tp8_slices.sh` | Short TP8 slices, one server start an arm (`base`, `both`, `depth3`, `depth4`, `depth6`, `profile`, `kvfp4`, `trace`, `hold`, `stock`) |
| `tp8_run.sh` | One 20-minute AgentX result run of the two-node TP8 server |
| `fabric_smoke.py` | Cross-host fabric peer memory on one GPU a host, without vLLM (`tp8_two_node.sh fabric`) |
| `layer_profile.py` | Prints a layer-stamps run's layers: each layer's period and parts, by kind and by CTA role |
| `stream_probe.py` | Chunk arrival times of streamed short answers (where a request's time goes after its first token) |

## Host settings

Check before a run (set them as root if they differ):

```bash
cat /sys/module/amdgpu/parameters/no_system_mem_limit        # Y
cat /proc/sys/kernel/numa_balancing                          # 0   (sudo sysctl -w kernel.numa_balancing=0)
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor    # performance
```

`numa_balancing` matters to the kernel: with it on, the driver evicts a rank's GPU queues for a few
milliseconds several times a second and the whole step waits. Where it is on, the worker also takes
itself out of the scan (memory policy `MPOL_LOCAL`; needs `--cap-add SYS_NICE`, which `serve.sh`
passes) and says so in the log; that path has not been measured here.

## Apply the patches

`serve.sh` does it for you: it mounts `patches/` and applies every patch, in name order, to the vLLM
installed in the container before `vllm serve` starts (the `vllm/` files only; the tests in a patch
stay out of site-packages). The log is `<run dir>/patches.log`.

By hand, in a vLLM checkout at the image's revision (or in the image's site-packages, which is a
git-less tree: use `git apply`):

```bash
# a git checkout
git am /path/to/patches/*.patch

# the image's installed vLLM
SITE=$(python3 -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')
for p in /path/to/patches/*.patch; do (cd "$SITE" && git apply --include='vllm/*' -p1 "$p"); done
```

| Patch | Content |
|---|---|
| 0001 | FlyDSL MXFP4 MoE on gfx1250 serves SiLU with MXFP8 activations (the layout the kernel reads in place) |
| 0002 | ATOM's TP4 C1 step kernels and width plan, adapted to vLLM's caches; the one-launch step preparation |
| 0003 | The host side: refusals, buffer catalog, weights, pointer tables, step inputs, runner |
| 0004 | `--monokernel` on gfx1250: the seam with vLLM's model runner, sampler and DSpark proposer |
| 0005 | Host-only tests |
| 0006 | The regular path's side of the `nvfp4_ds_mla` KV cache on gfx1250 (inert unless that dtype is asked for; not validated on a GPU with the kernel) |
| 0007 | Step overhead from ROCm/ATOM #4542: the draft launch held until vLLM queued its output copies, the STOP check after the host preparation, and cluster rotation (`ROTATION`, on by default in `serve.sh`). About 1.2% ITL p50 together (see the A/B below) |
| 0008 | Measurement build (`VLLM_DSV41_MONO_GAP=1`, off by default): the draft launch stamps its start and end, and the step log splits the time between two target launches |
| 0009 | Fewer launches between two target launches: the step's outputs for vLLM in one launch (checked against the kernel's own at the first served step), the drafts handed over without a conversion, and in vLLM's runner for served steps kept uploads, the kept expanded index map, host draft counts and no logits-row gather |
| 0010 | The measurement build logs every rank and the host's waits |
| 0011 | The drafted / verified counts of a served step as host values (two device-to-host copies fewer) |
| 0012 | Two switches, off by default: `VLLM_DSV41_MONO_TABLE_REUSE=1` (block tables gathered and mapped when one changes, no slot mappings for served steps) and `VLLM_DSV41_MONO_ROUND=1` (vLLM's state update stores the kernel's drafts; a preparation launch that fills positions, input ids, sequence lengths and the lookback window from vLLM's request states, used once it matched vLLM's values on two served steps) |
| 0013 | The two switches no longer depend on the decoder replay being off |
| 0014 | The measurement build times the host's steps between two launches |
| 0015 (`patches_untested/`) | The sampling words computed before the wait for the previous target launch; a cache group's table address read once a step. Host tests only |

### Pull requests

Patches 0001–0005 are merged into the `main` of [karverma-amd/vllm](https://github.com/karverma-amd/vllm) (rebased on
it, merged in order on 2026-12-17). 0007 is open as [#6](https://github.com/karverma-amd/vllm/pull/6) against that
`main`; it does not depend on 0006 (FP4 KV), which is not in the fork. 0008–0014 are not in the fork yet: its `main` is
a newer vLLM than the image's, and 0009 / 0012 conflict there in `model_runner.py`, `model_states/interface.py` and
`deepseek_v41/amd/model_state.py`.

| PR | Patch | What it optimizes |
|---|---|---|
| [#1](https://github.com/karverma-amd/vllm/pull/1) | 0001 FlyDSL MXFP4 MoE serves SiLU with MXFP8 activations | DeepSeek-V4.1's SiLU experts run on AITER's FlyDSL MXFP4 grouped GEMM instead of being refused. They stay in the preshuffled MXFP4 layout, so the step kernel reads the same expert weights in place: no second copy in VRAM. FP8 activations match the kernel's numerics, so prefill and decode compute the same expert outputs. |
| [#2](https://github.com/karverma-amd/vllm/pull/2) | 0002 ATOM's TP4 C1 step kernels over vLLM's caches | One persistent FlyDSL kernel per rank replaces vLLM's per-layer launches. The target launch runs the Engram lookup, 40 layers, LM head, sampling and block verification; the draft launch runs the 3 draft layers and draft head. The TP exchange happens inside the kernel through peer buffers. It reads vLLM's `fp8_ds_mla` caches, index keys, compressor ring and RoPE table in place: no KV copy or repack. One prep launch builds the step's inputs from vLLM's tensors. |
| [#3](https://github.com/karverma-amd/vllm/pull/3) | 0003 The host side | Weight layouts and pointer tables are built once at load, so each step's host work is just writing the step inputs and issuing three launches. The previous step's completion is checked lazily on the next step, so the host doesn't sync on the hot path. A STOP word and wait timeouts turn a stuck kernel into a `StepTimeout` instead of a silent hang, and the failure report names the expired wait site and the CTAs involved. |
| [#4](https://github.com/karverma-amd/vllm/pull/4) | 0004 `--monokernel` seam with vLLM's model runner | A C1 decode batch (one request, five drafts) skips vLLM's CUDA graph replay and attention-metadata builders. The kernel's sampled and verified tokens go straight to the samplers and its drafts to the DSpark proposer, so no logits tensor is materialized. Any other batch, or any step the kernel declines, takes vLLM's regular path over the same caches, so there is no warm-up or cache conversion when switching between the two. |
| [#5](https://github.com/karverma-amd/vllm/pull/5) | 0005 Host-only tests | No optimization of its own. 184 GPU-free tests cover the gates the speed relies on: the config checks, the compile-only kernel builds, the cache record codecs, weight layouts, pointer tables, step inputs, runner decisions and the seam. |
| [#6](https://github.com/karverma-amd/vllm/pull/6) (open) | 0007 ATOM #4542's host overlap and cluster rotation | The draft launch waits until DSpark asks for the drafts, so vLLM's sampled-token copy no longer queues behind the draft kernel. The previous step's STOP check moves after the host preparation. Cluster rotation shifts the kernel's role index by whole 16-CTA clusters; `vote` picks each request's rotation from its first steps' start stamps, away from the slow cluster splits. ITL p50 0.748 to 0.739 ms, target launch 2.302 to 2.268 ms (see the A/B below). |

Together: a 2.5–2.7 ms step that yields about 3.5 tokens, which gives p90 interactivity of 1,270 tok/s on AgentX at C1
(see Measured below).

## Serve

```bash
./serve.sh                                  # stock vLLM path (baseline), forced acceptance 3.51
MONO=1 ./serve.sh                           # mono decode, forced acceptance 3.51 (InferenceX throughput runs)
MONO=1 SYNTHETIC=0 ./serve.sh               # mono decode, real block verification (accuracy runs)
MONO=1 SYNTHETIC=0 CHECK=1 ./serve.sh       # check mode: vLLM's regular forward beside every served step
```

| Variable | Default | Meaning |
|---|---|---|
| `MONO` | 0 | 1 adds `--monokernel` (and the FlyDSL MXFP4 MoE backend, `--kv-cache-dtype fp8`) |
| `SYNTHETIC` | 1 | 1: forced acceptance (`SYNTH_AL`, 3.51: InferenceX's golden value). 0: real block verification |
| `DRAFT_TSCALE` | unset | vLLM's `draft_temperature_scale` (ATOM's recipe uses 0.85 at C1; no measurable gain here) |
| `CHECK` | 0 | 1: check mode (slow; logs the kernel's distance from the regular forward and top-token agreement) |
| `TIMELINE` | unset | A path prefix: per-step CSV a rank. It waits for every launch, so its idle column is not a real run's |
| `ROTATION` | vote | The step kernel's cluster rotation (0007): `vote` picks each request's rotation from its first 5 steps' CTA start stamps (ATOM's default); `0`..`3` fixes one (A/B arms); `off` builds the kernel unchanged |
| `ATOM_ENV` | 0 | 1 adds the runtime environment of ATOM's C1 job: `HSA_ENABLE_SDMA=1`, `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=1`, `HSA_USE_SVM=1`, `HSA_XNACK=1`, `OMP_NUM_THREADS=4`, GC threshold 20000,50,50 (`GC_THRESHOLD` sets it alone) |
| `ASYNC_DEPTH` | unset | vLLM's `--async-scheduling-depth` (default 2); untested here |
| `EXTRA_ENV` | unset | More container environment, `"K=V K2=V2"`: the switches of 0008 / 0012 go here (`VLLM_DSV41_MONO_GAP=1`, `VLLM_DSV41_MONO_TABLE_REUSE=1`, `VLLM_DSV41_MONO_ROUND=1`) |
| `NAME`, `OUT`, `GPUS`, `PORT`, `TP`, `IMAGE`, `MODEL` | | Container name, run directory, devices, port, TP size, image, model path |

The deployment the kernel serves is the one `serve.sh` starts: TP4, one request (`--max-num-seqs 1`),
DSpark with 5 drafts, probabilistic drafts with block (or synthetic) verification, `fp8` KV cache,
64-token blocks, Engram tables on the GPU, language model only. Anything else is refused at startup
with a log line (`gfx1250 step: off, ...`) and vLLM's regular path serves.

A request keeps the regular path when it asks for something the kernel's sampling does not hold:
top-k, logprobs, penalties, logit bias, `min_tokens`, structured outputs, a thinking budget.

In a normal run rank 0 logs a line every 256 served steps, at no cost to the step:

```
gfx1250 step: 256 steps: period 5.632 ms, target launch 5.090 ms, 3.55 tokens a step, 630 tokens/s
```

## Check it

```bash
./run_tests.sh                                              # host-only tests, no GPU
MONO=1 SYNTHETIC=0 CHECK=1 ./serve.sh                       # then send requests; grep 'gfx1250 step check' <run>/server.log
python3 gsm8k.py --data gsm8k_test.jsonl --n 200 --out runs/<run>/gsm8k.json
```

Check mode logs, for the first two steps, that the preparation launch wrote the step's inputs as
their host definition, and for every step the relative error and cosine of the kernel's hidden
states against the regular forward and whether both put the same token on top.

## Benchmark (AgentX, concurrency 1)

```bash
MONO=1 ./serve.sh
SERVER_LOG=runs/tp4_c1_mono1/server.log MONO=1 ./wait_and_bench.sh     # one hour; run it in tmux
```

The first requests after startup take seconds to their first token: vLLM compiles prefill kernels
on first use. The AgentX client's warm-up phase covers it.

## Accuracy (GSM8K, full test split, concurrency 1)

Serve with **real block verification** (`SYNTHETIC=0`). The default `SYNTHETIC=1` forces the drafts'
acceptance to 3.51 for throughput runs, so its answers are not the model's, and scoring them is
meaningless. Nothing else is changed for the accuracy run: same patches, same kernel, no extra
environment variables.

```bash
# 1. the GSM8K test split (1,319 questions; md5 6493e22fc90d491ae8da0b88ffcfebae)
curl -fL -o gsm8k_test.jsonl \
  https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl

# 2. the server: mono decode, real block verification
MONO=1 SYNTHETIC=0 OUT=runs/gsm8k_c1_mono ./serve.sh
until curl -sf localhost:8000/health >/dev/null; do sleep 15; done   # about 10 minutes the first time

# 3. run and score all 1,319 questions, one request at a time (about 7 minutes; tmux recommended)
python3 gsm8k.py --data gsm8k_test.jsonl --n 1319 --out runs/gsm8k_c1_mono/gsm8k.json

# 4. check that the kernel served the steps, with no failures
grep "gfx1250 step: [0-9]* steps" runs/gsm8k_c1_mono/server.log | tail -1
grep -cE "launch [0-9]+ failed|StepTimeout|Traceback" runs/gsm8k_c1_mono/server.log   # expect 0

# 5. stop the server
docker rm -f dsv41f_mi455x_vllm_agentx_tp4_c1
```

How `gsm8k.py` scores (stdlib only, no extra packages):

- Each question is sent as one chat request at temperature 0 (greedy), `max_tokens` 2048, with
  the prompt "Solve the problem. Give the final numeric answer on the last line as
  'Answer: <number>'."
- The reply's **last number** (commas removed) is compared with the reference after `####` in the
  dataset; equal to within 1e-6 counts as correct. A failed request counts as wrong and is recorded.
- It prints a running score every 20 questions and writes `--out` as JSON: `summary` (`n`,
  `correct`, `accuracy`, completion tokens, seconds, tokens/s) and `records`, one per question
  (`want`, `got`, `ok`, tokens, seconds).
- `--n` takes the first N questions (200 for a quick check); `--url` and `--model` point it at
  another server.

Expected on 4x MI455X: about 95.8% (1,264/1,319). Greedy decoding on this kernel is not
bit-repeatable between runs, so expect a few questions of run-to-run difference.

## Measured (4 x MI455X, 2026-12-17)

AgentX, concurrency 1, one hour, mono decode (`MONO=1`, FP8 KV cache, forced acceptance 3.51), on
B09-2 with `no_system_mem_limit=Y`, `numa_balancing=0` and the performance governor:

| Metric | p50 | p90 | p95 | mean |
|---|---|---|---|---|
| Interactivity (1/TPOT, tok/s) | 1,326 | 1,270 | 1,249 | 1,314 |
| TPOT (ms) | 0.75 | 0.79 | 0.80 | 0.76 |
| TTFT (ms) | 145 | 319 | 1,024 | 304 |
| End-to-end latency (s) | 0.64 | 3.98 | 5.02 | 1.44 |
| Input length (tokens) | 133,817 | 563,313 | 626,238 | 234,621 |
| Output length (tokens) | 519 | 4,662 | 5,917 | 1,515 |

521 of 521 requests succeeded (0 errors) in 3,599 s; prefix cache hit 97.7%; 8,546 tok/s a GPU in
and out. The kernel's own figures: a step every 2.5-2.7 ms (target launch 2.2-2.4 ms), 3.5 tokens a
step, 1,300-1,400 tok/s.

Accuracy, the same host and serving with real block verification (`MONO=1 SYNTHETIC=0`): full GSM8K
test split, 1,319 questions, greedy, one request at a time (`gsm8k.py --n 1319`): 1,264 correct,
**95.8%**, 0 step failures; mean acceptance 3.8 tokens a step at 2.45 ms a step.

### Patch 0007 A/B (2026-12-17)

`ab_queue.sh`: five 20-minute AgentX runs (`AIPERF_EXPERIMENTAL_FAST=1`, 179 requests each) back to back on
B09-2, same host settings, mono decode, forced acceptance 3.51:

| Arm | ITL p50 (ms) | ITL p90 (ms) | ITL mean (ms) | Interactivity p50 (tok/s) | TTFT p50 (ms) | Target launch (ms) |
|---|---|---|---|---|---|---|
| control: 0001–0006 | 0.748 | 0.813 | 0.763 | 1,337 | 141 | 2.302 |
| p7: + 0007, `ROTATION=off` | 0.743 | 0.803 | 0.756 | 1,346 | 142 | 2.281 |
| p7_rot: + `ROTATION=vote` | 0.739 | 0.798 | 0.753 | 1,353 | 143 | 2.268 |
| p7_env: + `ATOM_ENV=1` | 0.747 | 0.797 | 0.758 | 1,339 | 141 | 2.284 |
| p7_both: rotation + `ATOM_ENV=1` | 0.740 | 0.797 | 0.752 | 1,351 | 140 | 2.266 |

0007 with rotation is about 1.2% ITL p50 (1.8% p90) over the control, so `serve.sh` turns rotation on by
default. ATOM's runtime environment is neutral and stays opt-in. The target launch is the same within 2%
in every arm, and that is where the remaining gap to ATOM's C1 kernel (#4542) lies.

### Host-round patches (0008–0014) A/B (2026-12-18)

`ab_fix_queue.sh`: two 20-minute AgentX runs back to back on B09-2 (179 requests each, 0 errors), same host
settings, mono decode, forced acceptance 3.51, rotation vote; the switches of 0012 off:

| Arm | ITL p50 (ms) | ITL p90 (ms) | ITL mean (ms) | Interactivity p50 (tok/s) | TTFT p50 (ms) | Step period (ms) | Target launch (ms) |
|---|---|---|---|---|---|---|---|
| p7: 0001–0007 | 0.738 | 0.790 | 0.750 | 1,355 | 142 | 2.547 | 2.253 |
| fix: 0001–0013 | 0.729 | 0.790 | 0.745 | 1,371 | 140 | 2.521 | 2.271 |

About 1.1% ITL p50 (one pair; p90 unchanged). The launches between two target launches are 0.041 ms shorter,
the target launch 0.018 ms longer in every run of the fix build (not explained: the host is not the late one).

Where the time between two target launches goes (`slices.sh`, rank 0, short slices, not result runs):

| Build | Before the draft launch | Draft launch | After it | Sum of the two gaps |
|---|---|---|---|---|
| 0001–0007 | 0.056 ms | 0.188 ms | 0.053 ms | 0.109 ms |
| + 0009 / 0011 (`patches/`, switches off) | 0.029 ms | 0.185 ms | 0.036 ms | 0.065 ms |
| + `VLLM_DSV41_MONO_ROUND=1` | 0.024 ms | 0.182 ms | 0.038 ms | 0.062 ms |
| + both switches | 0.024 ms | 0.186 ms | 0.019 ms | 0.043 ms |

Both switches in a 20-minute run (`ARMS="both next" ./ab_fix_queue.sh`, 2026-12-18 17:32 UTC, B09-2, 179 requests,
0 errors; the state preparation launch matched vLLM's values on every rank, then filled the served steps' inputs):

| Arm | ITL p50 (ms) | ITL p90 (ms) | ITL mean (ms) | Interactivity p50 (tok/s) | Interactivity P90 (tok/s) | TTFT p50 (ms) | Step period (ms) | Target launch (ms) |
|---|---|---|---|---|---|---|---|---|
| both: 0001–0014, `VLLM_DSV41_MONO_TABLE_REUSE=1 VLLM_DSV41_MONO_ROUND=1` | 0.723 | 0.775 | 0.736 | 1,382 | 1,291 | 146 | 2.500 | 2.263 |

Against the earlier session's table above (not the same server start or hour): 0.8% ITL p50 under the fix build,
2.0% under 0001–0007, and the first p90 that moved (0.790 to 0.775). There is no same-session reference arm, and the
second arm (`next`: the same plus `patches_untested/0015`) was not run: the queue was stopped after this arm for the
TP8 smoke test. The switches stay off by default until a GSM8K run with them on.

ATOM's own C1 server on the same machine and client (its `ATOM_c1` tree: ATOM main + #4542, BF16 KV), back to
back with 0001–0007 in 7–9 minute slices: 1,446 tok/s interactivity p50 against about 1,320 at the same request
count; step period 2.40 against 2.58 ms; target launch 2.19 against 2.28 ms (ATOM's includes its preparation
launch); the rest of the step 0.20 against 0.30 ms. ATOM's 1,490 tok/s was measured on B09-1.

The #4542 kernels ported onto vLLM's caches (branch `gfx1250-mono-c1-4542` of the patches tree) ran level with
0001–0007 in a 20-minute pair (1,273 against 1,268 tok/s on a day one GPU clocked low): the kernel version is not
the difference. ATOM reads a BF16 KV pool; this build stages and decodes vLLM's FP8 records.

## TP8 over two hosts (B09-2 + B09-1)

TP8 here is two 4-GPU hosts of one UALink pod (`ualink/vpod_size 8`, UALoE):
`vllm serve --distributed-executor-backend mp --nnodes 2 --node-rank {0,1} --master-addr <rank 0>`, the follower with
`--headless`. `tp8_two_node.sh` starts and stops both; `patches/0001–0007` plus `patches_tp8_base/` is its patch set.
It serves: every rank builds the step kernel (50 MB of fabric receive buffer a rank), the first request answers
correctly, both host switches engage on all eight ranks, and a SIGTERM stop leaves both hosts clean.

Short slices (`tp8_slices.sh`, 2026-12-18, 110–150 s of AgentX traffic after one server start each, 12–16 requests,
0 errors; the measurement build; not result runs). Rank 0's step log; rank 4 (the other host) reads the same within 0.01 ms:

| Arm | Step period (ms) | Target launch (ms) | Before the draft | Draft launch | After it | Server tok/s | Client interactivity p50 |
|---|---|---|---|---|---|---|---|
| base (switches off) | 2.455 | 2.213 | 0.028 | 0.173 | 0.036 | 1,435 | ~1,400 |
| both switches | 2.433 | 2.212 | 0.022 | 0.177 | 0.018 | 1,444 | ~1,395 |
| both + layer stamps | 2.420 | 2.200 | 0.022 | 0.179 | 0.018 | 1,446 | ~1,415 |
| both + layer stamps, `--kv-cache-dtype nvfp4_ds_mla` | 2.415 | 2.196 | 0.022 | 0.180 | 0.016 | 1,464 | ~1,415 |

A 20-minute result run (`tp8_run.sh`, 2026-12-18 21:07 UTC, the default build with both switches, FP8 KV, 182 requests,
0 errors), against the same on TP4 (one host, 17:32 UTC):

| Run | ITL p50 (ms) | ITL p90 (ms) | Interactivity p50 (tok/s) | Interactivity P90 (tok/s) | TTFT p50 (ms) | Step period (ms) | Target launch (ms) |
|---|---|---|---|---|---|---|---|
| TP4, one host | 0.723 | 0.775 | 1,382 | 1,291 | 146 | 2.500 | 2.263 |
| TP8, two hosts | 0.683 | 0.735 | 1,464 | 1,360 | 142 | 2.367 | 2.146 |

TP8 is 5–6% faster. The slices above (the measurement build, the first minutes of the trace) read about 0.07 ms a step
slower than this run; eight ranks still shorten the target launch by only 5%.

Where the target launch goes (`layer_profile.py`, rank 0, AgentX contexts; rank 4 the same within 1%):

| Part | Time |
|---|---|
| Entry (before layer 0) | 33 µs |
| 30 plain layers | 44.4 µs each, 1,331 µs: 35 before the routed down, 3 the down, 5.5 the push to the next layer |
| Indexer layers 2, 8, 14 (score every row) | 98–101 µs each |
| Indexer layer 20 (scores every row, picks the candidate blocks) | 141 µs |
| Indexer layers 24, 28, 32, 36 (score the candidates) | 65 µs each |
| Last layer, head, sampling, verification | 88 µs |
| Target launch | 2,200 µs |

The eight indexer layers cost 345 µs more than eight plain layers. On the sampled steps of a 6,000-token answer to a
47-token prompt (no long context to score) the same layers take 62–70 µs and the target launch 1.98–2.03 ms: about
160 µs of the indexer's cost is there at any context, about 180 µs is the scan of a long AgentX context. Every rank
scans every row; the scoring is not split over the TP group.

What these runs settle:

- **KV cache format.** The NVFP4 compressed cache (`nvfp4_ds_mla`, the kernel's `kv fp4`) builds and serves at TP8, and
  changes nothing: a plain layer takes 43.7 µs against 43.6. The FP8 cache (`fp8_ds_mla`, GSM8K-validated at TP4) stays.
- **Scheduling depth** (`--async-scheduling-depth`, the two-tray GB300 / Vera Rubin runs use 6). At the default depth
  every one of the eight ranks, the four on the other host included, has the next step ready and waits 1.36–1.52 ms
  for the previous target launch on 99–100% of steps. A deeper queue only helps when the host is the late one; here
  it never is, so the flag has nothing to shorten (not run).
- **The regular path across hosts.** Its collectives are RCCL's on gfx1250, on one host too (vLLM enables its custom
  all-reduce for gfx94x / gfx95x only). Two decode steps a server start went to the regular path, before the first
  served step.
- **The first two-node starts** failed twice before they served: Gloo advertised `127.0.1.1` (fixed: `serve.sh` binds
  Gloo and RCCL to the interface that reaches the leader), and a follower without `--headless` starts its own engine
  (fixed). `docker rm -f` of the leader then left page faults and two dead workers holding VRAM (B09-2 was rebooted);
  `tp8_two_node.sh stop` sends SIGTERM, leader first, and reports VRAM and the kernel log: clean on every stop since.

The one-hour AgentX run (`FAST=0 ./tp8_run.sh`, 2026-12-18 21:52 UTC: the default build, FP8 KV, both host switches and
`VLLM_DSV41_MONO_HOLD_OUTPUT=1`, described below; 524 requests, 0 errors, InferenceX's scoring), against the one-hour TP4
run of 2026-12-17 (`patches/0001–0007`, no switches):

| Run | Interactivity p50 (tok/s) | Interactivity P90 (tok/s) | ITL p50 (ms) | ITL p90 (ms) | TTFT p50 (ms) | Step period (ms) | Target launch (ms) |
|---|---|---|---|---|---|---|---|
| TP4, one host, one hour (12-17) | 1,326 | 1,270 | 0.750 | 0.790 | 145 | | |
| TP8, two hosts, one hour (12-18) | 1,476 | 1,381 | 0.678 | 0.724 | 147 | 2.425 | 2.211 |

11% on the median and 9% on P90, from TP8, the host fixes and the hold-output switch together. Within the hour the step
follows the context: the trace's requests grow from a median of 120K input tokens in the first ten minutes to 600K in
minutes 40–50, and the target launch from 2.11 to 2.32 ms (the step period from 2.33 to 2.54 ms, the interactivity
median from 1,485 to 1,381 tok/s). The 20-minute runs above see only the first, shorter part of the trace.

P90 interactivity is set by short answers. The client's decode time of a request fits a per-token rate plus a fixed
cost: 0.676 ms a token plus 4.0 ms a request in the 20-minute TP8 run, and the slowest tenth of the requests are answers
of 10–150 tokens. `stream_probe.py` and the measurement build's first-steps lines (slice `trace`) place most of that
cost: the first token leaves while the regular path still draws the request's first drafts (about 2.5 ms of GPU work),
the kernel's first step queues behind them, and the client waits 5.3–5.9 ms for the second chunk (3.0–5.1 ms on a long
cached prompt) against 2.2–2.4 ms a step after it.

`VLLM_DSV41_MONO_HOLD_OUTPUT=1` (0022, off by default) releases a regular step's tokens when its drafts are drawn. It
moves that time, it does not remove it: the first token is about 2 ms later, the second chunk follows one step after
it, the request ends when it did. Slices `trace` (off) and `hold` (on), the same first AgentX requests (14 and 17):

| | Switch off | Switch on |
|---|---|---|
| First chunk to second, short prompt | 5.3–5.9 ms | 2.6–2.8 ms |
| First chunk to second, long cached prompt | 3.0–5.1 ms | 1.3–2.6 ms |
| Fixed cost a request (fit) | 3.61 ms | 0.62 ms |
| Answers of 150 tokens or fewer, median | 1,224 tok/s | 1,373 tok/s |
| Interactivity p50 / P90 | 1,412 / 1,181 | 1,437 / 1,332 |
| TTFT p50 | 147 ms | 149 ms |
| Step period | 2.435 ms | 2.415 ms |

What 1,600 tok/s needs: a step period near 2.12 ms at 3.51 tokens a step (the client reads about 3% under the server's
rate), 0.30 ms less than now. The host side has 0.04 ms left to give. The rest is in the kernel, and the profile says
where: the indexer layers (345 µs, the same work on all eight ranks) and the plain layer's 35 µs before the routed down.

What the TP8 set has beyond the TP4 patches (229 host tests pass with the kernels sized for TP4 and for TP8,
`TP=8 ./run_tests.sh`):

- **Peer buffers across hosts** (0013): the ranks' receive buffers are HIP fabric allocations when the TP group is
  larger than the host's GPU count (ATOM #4542's rule and runtime); one host keeps the IPC path.
- **Decode steps left to the regular path are counted and logged** (0016).
- **Layer stamps** (0017, 0019; `VLLM_DSV41_MONO_LAYER_STAMPS=/out/layers`): every CTA stamps five points of each
  layer; `layer_profile.py` prints entry, each layer, the tail, by layer kind and CTA role. A measurement build.
- **No draft-token gather when only its width is read** (0018, vLLM #64701's runner change; that PR was not merged).

How the nine optimizations of the two-tray GB300 / Vera Rubin runs map onto this stack:

| Optimization (their PR) | Here |
|---|---|
| Deeper async scheduling (#64145) | The flag is in this image's vLLM (`ASYNC_DEPTH`). Not needed: no rank's host is late at the default depth (above) |
| MXFP4 index cache with sparse logits | The kernel already scores only the candidate blocks on layers 24–36 (what sparse logits are for). The MXFP4 index cache is not ported: the kernel and gfx1250's regular path serve the FP8 index cache (64-token blocks). It would halve the bytes of the 180 µs scan |
| Plain FP8 KV rows read directly (TRT-LLM #22659) | The kernel reads vLLM's FP8 records in place (no BF16 pool), staged to LDS and decoded there. The KV format is not on the critical path (FP4 against FP8 above) |
| Early weight loads before the layer-boundary wait (#64364) | The kernel's design already: each stage issues its weight loads before its wait |
| Expert layers leave CUs for the shared expert, GEMM2 starts before GEMM1 ends (#64364) | The kernel's design already: fixed CTA roles for the shared and routed experts, the routed down started by per-expert flags, helper waves on the down |
| Query rotation and FP8 quantization inside the attention kernel, KV write in the norm kernel (#64364) | One launch: the kv CTAs write the KV rows while the query runs |
| Top-k and remap in one kernel, candidate selection on a side stream (#64364) | One launch: the selection runs on its own CTAs inside the layer |
| Draft on the same executor, Markov split by vocabulary across ranks (#61869) | The draft launch is the same kernel's second launch; the Markov head and sampling exchange across the ranks' receive buffers |
| Runner trims (#64701) | Ported (0018), on top of this series' own (0008–0014) |

## Results (zip folders)

Both runs above are in [`results/`](https://github.com/karverma-amd/InferenceX-AMD/tree/karverma-dsv4-vllm/experimental/mi455x_dsv41flash_vllm/results)
on this branch (`experimental/mi455x_dsv41flash_vllm/results/`):

| Run | Zip | Contents |
|---|---|---|
| Performance: AgentX, C1, 60 min | [`dsv41flash_mi455x_vllm_tp4_monokernel_c1_agentx_perf_20261217.zip`](https://github.com/karverma-amd/InferenceX-AMD/raw/karverma-dsv4-vllm/experimental/mi455x_dsv41flash_vllm/results/dsv41flash_mi455x_vllm_tp4_monokernel_c1_agentx_perf_20261217.zip) (5.9 MB) | The AgentX results JSON (`results_.../dsv41flash_fp4_mi455x_vllm_tp4_conc1_mono1.json`), aiperf artifacts (per-request export, timeslices, server metrics), client and benchmark logs, `server.log.gz`, `patches.log`, final Prometheus metrics, the run script and its log |
| Performance: AgentX, C1, 20 min, both host switches on (2026-12-18) | [`dsv41flash_mi455x_vllm_tp4_monokernel_c1_agentx_both_switches_20261218.zip`](https://github.com/karverma-amd/InferenceX-AMD/raw/karverma-dsv4-vllm/experimental/mi455x_dsv41flash_vllm/results/dsv41flash_mi455x_vllm_tp4_monokernel_c1_agentx_both_switches_20261218.zip) | The AgentX results JSON and aiperf artifacts, `bench.out`, `server.log.gz`, `patches.log`, `queue.log`, the queue script |
| Performance: TP8 over two hosts, AgentX, C1, 60 min (2026-12-18) | [`dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_agentx_perf_20261218.zip`](https://github.com/karverma-amd/InferenceX-AMD/raw/karverma-dsv4-vllm/experimental/mi455x_dsv41flash_vllm/results/dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_agentx_perf_20261218.zip) | The AgentX results JSON (`results_.../dsv41flash_fp4_mi455x_vllm_tp8_conc1_mono1.json`), aiperf artifacts, client and benchmark logs, `run.log`, both nodes' `server.log.gz` and `patches.log`, the scripts |
| Performance: TP8 over two hosts, AgentX, C1, 20 min (2026-12-18) | [`dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_agentx_20min_20261218.zip`](https://github.com/karverma-amd/InferenceX-AMD/raw/karverma-dsv4-vllm/experimental/mi455x_dsv41flash_vllm/results/dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_agentx_20min_20261218.zip) | The AgentX results JSON and aiperf artifacts, `bench.out`, `run.log`, both nodes' `server.log.gz` and `patches.log`, the scripts |
| Accuracy: GSM8K, 1,319 questions, C1 | [`dsv41flash_mi455x_vllm_tp4_monokernel_c1_gsm8k_accuracy_20261217.zip`](https://github.com/karverma-amd/InferenceX-AMD/raw/karverma-dsv4-vllm/experimental/mi455x_dsv41flash_vllm/results/dsv41flash_mi455x_vllm_tp4_monokernel_c1_gsm8k_accuracy_20261217.zip) (0.3 MB) | `gsm8k.json` (summary plus every question's extracted answer, reference and correctness), the exact `gsm8k_test.jsonl` used, `server.log.gz`, `patches.log`, the run script and its log |

```bash
unzip dsv41flash_mi455x_vllm_tp4_monokernel_c1_gsm8k_accuracy_20261217.zip
python3 -c "import json; print(json.load(open('dsv41flash_mi455x_vllm_tp4_monokernel_c1_gsm8k_accuracy_20261217/gsm8k.json'))['summary'])"
# {'n': 1319, 'correct': 1264, 'accuracy': 0.9583..., ...}
```
