# DeepSeek-V4.1-Flash on MI455X (gfx1250) in vLLM: TP4 concurrency-1 mono decode

Patches for vLLM that serve each DSpark decode step of one request as ATOM's gfx1250 step kernel
(ROCm/ATOM pull request 4540: one persistent FlyDSL kernel a TP rank) instead of vLLM's per-layer
kernels, plus the scripts to serve, check and benchmark it. `DESIGN.md` says how it works.

| File | What it is |
|---|---|
| `patches/` | The vLLM patch series (6 patches, `git format-patch`), against the vLLM inside `rocm/vllm-dev:nightly_455_wip__torch__1216_b499` |
| `serve.sh` | Starts the server in Docker; applies `patches/` to the image's vLLM first |
| `bench.sh`, `wait_and_bench.sh` | The InferenceX AgentX client at concurrency 1 (one hour by default) |
| `gsm8k.py` | GSM8K accuracy of the running server (stdlib only) |
| `run_tests.sh` | The host-only tests of the patches (no GPU) |
| `patches_tp8_pr4542/` | The earlier series on ATOM's TP8 kernel (pull request 4542), kept for the TP8 work; not used here |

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

### Pull requests

Patches 0001–0005 are merged into the `main` of [karverma-amd/vllm](https://github.com/karverma-amd/vllm) (rebased on
it, merged in order on 2026-12-17). 0007 is open as [#6](https://github.com/karverma-amd/vllm/pull/6) against that
`main`; it does not depend on 0006 (FP4 KV), which is not in the fork.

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
| `EXTRA_ENV` | unset | More container environment, `"K=V K2=V2"` |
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

## Results (zip folders)

Both runs above are in [`results/`](https://github.com/karverma-amd/InferenceX-AMD/tree/karverma-dsv4-vllm/experimental/mi455x_dsv41flash_vllm/results)
on this branch (`experimental/mi455x_dsv41flash_vllm/results/`):

| Run | Zip | Contents |
|---|---|---|
| Performance: AgentX, C1, 60 min | [`dsv41flash_mi455x_vllm_tp4_monokernel_c1_agentx_perf_20261217.zip`](https://github.com/karverma-amd/InferenceX-AMD/raw/karverma-dsv4-vllm/experimental/mi455x_dsv41flash_vllm/results/dsv41flash_mi455x_vllm_tp4_monokernel_c1_agentx_perf_20261217.zip) (5.9 MB) | The AgentX results JSON (`results_.../dsv41flash_fp4_mi455x_vllm_tp4_conc1_mono1.json`), aiperf artifacts (per-request export, timeslices, server metrics), client and benchmark logs, `server.log.gz`, `patches.log`, final Prometheus metrics, the run script and its log |
| Accuracy: GSM8K, 1,319 questions, C1 | [`dsv41flash_mi455x_vllm_tp4_monokernel_c1_gsm8k_accuracy_20261217.zip`](https://github.com/karverma-amd/InferenceX-AMD/raw/karverma-dsv4-vllm/experimental/mi455x_dsv41flash_vllm/results/dsv41flash_mi455x_vllm_tp4_monokernel_c1_gsm8k_accuracy_20261217.zip) (0.3 MB) | `gsm8k.json` (summary plus every question's extracted answer, reference and correctness), the exact `gsm8k_test.jsonl` used, `server.log.gz`, `patches.log`, the run script and its log |

```bash
unzip dsv41flash_mi455x_vllm_tp4_monokernel_c1_gsm8k_accuracy_20261217.zip
python3 -c "import json; print(json.load(open('dsv41flash_mi455x_vllm_tp4_monokernel_c1_gsm8k_accuracy_20261217/gsm8k.json'))['summary'])"
# {'n': 1319, 'correct': 1264, 'accuracy': 0.9583..., ...}
```
