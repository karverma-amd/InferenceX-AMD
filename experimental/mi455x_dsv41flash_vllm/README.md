# DeepSeek-V4.1-Flash on MI455X (gfx1250) in vLLM: TP4, concurrency 1

vLLM serves each DSpark decode step of one request as ATOM's gfx1250 step kernel (one persistent FlyDSL kernel a TP
rank, behind `--monokernel`) instead of its per-layer kernels, with the indexer's keys cached in MXFP4. This page is
the one-host TP4 setup: the patches it needs, how to run it, and what it measured. TP8 over two hosts is in
[`README_TP8.md`](README_TP8.md).

## Result (4 x MI455X, 2026-12-19)

AgentX, concurrency 1, 20 minutes (`AIPERF_EXPERIMENTAL_FAST=1`), forced acceptance 3.51 (InferenceX's golden value):

| Metric | p50 | p90 | p95 | mean |
|---|---|---|---|---|
| Interactivity (1/TPOT, tok/s; p90 and p95 are the slow side) | 1,579 | 1,520 | 1,492 | 1,573 |
| Inter-token latency (ms) | 0.633 | 0.658 | 0.670 | 0.637 |
| TTFT (ms) | 145 | 966 | 2,782 | 517 |
| End-to-end latency (s) | 0.63 | 3.96 | 4.64 | 1.38 |
| Input length (tokens) | 146,932 | 364,830 | 380,921 | 187,168 |
| Output length (tokens) | 554 | 3,528 | 5,474 | 1,372 |

181 of 181 requests succeeded in 1,197 s. The kernel's own figures: a step every 2.207 ms (target launch 1.994 ms),
3.5 tokens a step. There is no one-hour run of this setup yet (`FAST=0` below runs one).

Accuracy, the same setup with real block verification: GSM8K, the full test split, greedy, one request at a time:
**1,251 of 1,319 correct (94.84%)**, 0 step failures. Recall over long contexts (`recall.py`: 3,000 and 1,000 records
in the prompt, and 150 records the model wrote itself): 20 of 20 found in every check, on the kernel's path and on
vLLM's regular path.

## What it needs

- 4 x MI455X in one host, Docker, the image `rocm/vllm-dev:nightly_455_wip__torch__1216_b499`.
- The model at `/data/DeepSeek-V4.1-Flash`.
- This folder, inside a checkout of this repository (`bench.sh` uses `../../inferencex-e2e`).
- The 23 patches below. `serve.sh` applies them to the vLLM inside the image when the server starts; nothing is
  installed on the host.

### Patches and pull requests

All 23 are merged into the `main` of [karverma-amd/vllm](https://github.com/karverma-amd/vllm): `patches_tp8/`
(0001–0021) as pull requests #1–#21 and `patches_tp8_next/` (0022, 0023) as #22 and #23. The folder names are
historical: the same series builds the step kernel for TP4 and for TP8. The runs here used the patch files on the
image's vLLM; the fork's `main` is a newer vLLM and has not run on a GPU.

| Patch | PR | Content |
|---|---|---|
| 0001 | [#1](https://github.com/karverma-amd/vllm/pull/1) | FlyDSL MXFP4 MoE on gfx1250 serves SiLU with MXFP8 activations (the layout the kernel reads in place) |
| 0002 | [#2](https://github.com/karverma-amd/vllm/pull/2) | ATOM's TP4 C1 step kernels over vLLM's caches; the one-launch step preparation |
| 0003 | [#3](https://github.com/karverma-amd/vllm/pull/3) | The host side: refusals, buffer catalog, weights, pointer tables, step inputs, runner |
| 0004 | [#4](https://github.com/karverma-amd/vllm/pull/4) | `--monokernel` on gfx1250: the seam with vLLM's model runner, sampler and DSpark proposer |
| 0005 | [#5](https://github.com/karverma-amd/vllm/pull/5) | Host-only tests |
| 0006 | [#6](https://github.com/karverma-amd/vllm/pull/6) | Step overhead from ROCm/ATOM #4542: the draft launch held until vLLM queued its output copies, the STOP check after the host preparation, cluster rotation |
| 0007 | [#7](https://github.com/karverma-amd/vllm/pull/7) | ROCm/ATOM #4542's C1 kernels (c7217c23f), vendored: the step kernels this setup runs |
| 0008 | [#8](https://github.com/karverma-amd/vllm/pull/8) | Those kernels on vLLM's packed KV records (`fp8_ds_mla`), read in place |
| 0009 | [#9](https://github.com/karverma-amd/vllm/pull/9) | The host side on the #4542 kernel contract |
| 0010 | [#10](https://github.com/karverma-amd/vllm/pull/10) | The routed up / gate activations as a build switch (the default, MXFP4, is ATOM's) |
| 0011 | [#11](https://github.com/karverma-amd/vllm/pull/11) | Fewer launches between two target launches; the switches `VLLM_DSV41_MONO_TABLE_REUSE` and `VLLM_DSV41_MONO_ROUND`; the measurement build |
| 0012 | [#12](https://github.com/karverma-amd/vllm/pull/12) | Peer buffers over HIP fabric handles when the TP group spans hosts (one host keeps HIP IPC) |
| 0013 | [#13](https://github.com/karverma-amd/vllm/pull/13) | Less host work between a target launch's end and the next launch |
| 0014 | [#14](https://github.com/karverma-amd/vllm/pull/14) | The host tests follow the TP width the kernels are built for |
| 0015 | [#15](https://github.com/karverma-amd/vllm/pull/15) | Decode steps left to the regular path are counted and logged |
| 0016 | [#16](https://github.com/karverma-amd/vllm/pull/16) | Measurement build: every CTA stamps each layer's parts |
| 0017 | [#17](https://github.com/karverma-amd/vllm/pull/17) | Model Runner V2: no draft-token gather when only its width is read |
| 0018 | [#18](https://github.com/karverma-amd/vllm/pull/18) | Measurement build: two more stamp points inside a layer |
| 0019 | [#19](https://github.com/karverma-amd/vllm/pull/19) | Measurement build: a request's first served steps |
| 0020 | [#20](https://github.com/karverma-amd/vllm/pull/20) | Measurement build: the GPU work queued before a request's first served step |
| 0021 | [#21](https://github.com/karverma-amd/vllm/pull/21) | The switch `VLLM_DSV41_MONO_HOLD_OUTPUT`: a regular step's tokens are released when the drafts it draws are done |
| 0022 | [#22](https://github.com/karverma-amd/vllm/pull/22) | vLLM: `--attention-config '{"indexer_kv_dtype":"mxfp4"}'` on gfx1250. The indexer K cache holds MXFP4 keys (68 bytes a key against 132 in FP8); prefill writes them, and vLLM's regular path reads them through a conversion |
| 0023 | [#23](https://github.com/karverma-amd/vllm/pull/23) | The step kernel scores and writes that cache |

`patches_tp8_next/` also holds 0024, a switch that is off by default and that this setup does not set. It was in the
tree the AgentX run used, so the scripts apply it too.

## Run it

Everything below runs in this folder on the host with the GPUs. The container is named `mi455x_test`.

### 1. Host settings

```bash
# after a reboot
sudo modprobe amdgpu gpu_recovery=0 halt_if_hws_hang=1 mtype_local=0 noretry=1
# before a run
echo Y | sudo tee /sys/module/amdgpu/parameters/no_system_mem_limit
sudo sysctl -w kernel.numa_balancing=0
sudo cpupower frequency-set -g performance
# the GPUs must be idle: every VRAM% and GPU use% at 0, no process listed
rocm-smi --showmemuse --showuse --showpids
```

### 2. Performance (AgentX, concurrency 1)

```bash
tmux new -d -s mi455x_test ./index_ab.sh               # 20 minutes of traffic, about 27 minutes in all
tmux new -d -s mi455x_test "FAST=0 ./index_ab.sh"      # one hour of traffic
tail -f runs/index_ab_*/queue.log
```

`index_ab.sh` copies the two patch folders into the run folder, starts the server with MXFP4 index keys and the three
host switches, waits for it, runs the AgentX client, stops the server and prints the result:

```
mxfp4: index keys mxfp4; step period 2.207 ms, target launch 1.994 ms (276 lines); 0 error lines
mxfp4: requests 181, errors 0; ITL p50 0.633 p90 0.658 mean 0.637 ms; interactivity p50 1579, P90 (p10 of the requests) 1520 tok/s; TTFT p50 145 p90 966 ms
```

It starts only on idle GPUs and stops its own server if another job appears on them. The run's files are in
`runs/index_ab_<date>/mxfp4/` (`server.log`, `patches.log`, `bench.out`, `results_*/`).

### 3. Accuracy (GSM8K, full test split)

```bash
# the GSM8K test split (1,319 questions; md5 6493e22fc90d491ae8da0b88ffcfebae)
curl -fL -o gsm8k_test.jsonl \
  https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
tmux new -d -s mi455x_test "GSM8K=$PWD/gsm8k_test.jsonl ./index_ab.sh"     # about 15 minutes in all
```

With `GSM8K` set the server runs with real block verification (`SYNTHETIC=0`) and `gsm8k.py` scores all 1,319
questions, one request at a time, at temperature 0; the result is `runs/index_ab_<date>/mxfp4/gsm8k.json` (`summary`,
and one record a question). Expect about 94.8% (1,251 of 1,319); greedy decoding on this kernel is not bit-repeatable,
so a run differs from another by a few questions.

Forced acceptance (`SYNTHETIC=1`, the performance runs' default) replaces the model's own acceptance of its drafts,
so its answers are not the model's: never score an accuracy run with it.

### 4. By hand

```bash
mkdir -p runs/patches_tp4 && cp patches_tp8/*.patch patches_tp8_next/*.patch runs/patches_tp4/
PATCHES_DIR=$PWD/runs/patches_tp4 MONO=1 INDEX_DTYPE=mxfp4 OUT=$PWD/runs/tp4_manual \
  EXTRA_ENV="VLLM_DSV41_MONO_TABLE_REUSE=1 VLLM_DSV41_MONO_ROUND=1 VLLM_DSV41_MONO_HOLD_OUTPUT=1" ./serve.sh
until curl -sf localhost:8000/health >/dev/null; do sleep 15; done      # about 6 minutes

# the AgentX client (20 minutes; without AIPERF_EXPERIMENTAL_FAST=1: one hour)
TP=4 MONO=1 OUT=$PWD/runs/tp4_manual SERVER_LOG=runs/tp4_manual/server.log AIPERF_EXPERIMENTAL_FAST=1 ./wait_and_bench.sh

# recall over long contexts: the kernel's path, then vLLM's regular path (--logprobs)
python3 recall.py --records 3000 --seed 3000 --asks 20
python3 recall.py --mode generated --records 150 --asks 20
python3 recall.py --records 3000 --seed 3000 --asks 20 --logprobs
python3 recall.py --mode generated --records 150 --asks 20 --logprobs

# stop: SIGTERM and wait for the container to exit (a killed engine can leave VRAM held)
docker exec mi455x_test pkill -TERM -f "vllm serve"
while docker ps --format '{{.Names}}' | grep -qx mi455x_test; do sleep 2; done; docker rm mi455x_test
```

For an accuracy run add `SYNTHETIC=0` to the `serve.sh` line and run
`python3 gsm8k.py --data gsm8k_test.jsonl --n 1319 --out runs/tp4_manual/gsm8k.json`.

| `serve.sh` variable | Value here | Meaning |
|---|---|---|
| `PATCHES_DIR` | a folder with the 0001–0024 patch files | The patches applied to the image's vLLM before `vllm serve` (log: `<OUT>/patches.log`) |
| `MONO` | 1 | `--monokernel`, the FlyDSL MXFP4 MoE backend, `--kv-cache-dtype fp8` |
| `INDEX_DTYPE` | mxfp4 | The indexer K cache's keys (`--attention-config '{"indexer_kv_dtype":"mxfp4"}'`) |
| `EXTRA_ENV` | the three switches | `VLLM_DSV41_MONO_TABLE_REUSE=1` (block tables mapped when one changes), `VLLM_DSV41_MONO_ROUND=1` (the step's inputs filled by a preparation launch), `VLLM_DSV41_MONO_HOLD_OUTPUT=1` (a regular step's tokens wait for its drafts) |
| `SYNTHETIC` | 1 | 1: forced acceptance 3.51 (performance runs). 0: real block verification (accuracy runs) |
| `OUT`, `NAME`, `GPUS`, `PORT`, `IMAGE`, `MODEL` | | Run folder, container name (`mi455x_test`), devices (`0,1,2,3`), port (8000), image, model path |

### 5. What to see in `server.log`

Every rank logs the build and that it serves, and rank 0 a line every 256 served steps:

```
gfx1250 step: built in 12.9 s, 212.0 MB scratch, 26.0 MB receive, kv fp8, index keys mxfp4, ... cluster rotation vote (rank 0)
gfx1250 step: serving decode (kv fp8)
gfx1250 step: 256 steps: period 2.195 ms, target launch 1.987 ms, 3.50 tokens a step, 1596 tokens/s
```

There must be no `gfx1250 step: off`, `StepTimeout` or `Traceback`:

```bash
grep -cE "gfx1250 step: off|launch [0-9]+ failed|StepTimeout|Traceback" runs/tp4_manual/server.log    # expect 0
```

### 6. Host tests (no GPU)

```bash
# a vLLM checkout at the image's revision with the patches applied
git am /path/to/patches_tp8/*.patch /path/to/patches_tp8_next/*.patch
VLLM_TREE=/path/to/that/checkout ./run_tests.sh        # 238 passed
```

It mounts the checkout's step-kernel package and tests into the image, without a GPU device, and runs pytest.

## What the kernel serves

The deployment `serve.sh` starts: TP4, one request at a time (`--max-num-seqs 1`), DSpark with 5 drafts,
probabilistic drafts with block (or forced) verification, `fp8` KV cache, MXFP4 index keys, 64-token blocks, Engram
tables on the GPU, language model only. Anything else is refused at startup with a log line (`gfx1250 step: off, ...`)
and vLLM's regular path serves.

Prefill and any decode step the kernel does not take run on vLLM's regular path over the same caches. A request keeps
the regular path when it asks for something the kernel's sampling does not hold: top-k, logprobs, penalties, logit
bias, `min_tokens`, structured outputs, a thinking budget.

`DESIGN.md` describes a served step (it was written for the first kernel series and FP8 index keys; the launches and
the use of vLLM's caches are as it says). `patches_tp8_next/README.md` has the details of the MXFP4 indexer K cache
and its checks.

## Files

| File | What it is |
|---|---|
| `patches_tp8/`, `patches_tp8_next/` | The vLLM patches (`git format-patch`), against the vLLM inside the image |
| `serve.sh` | Starts the server in Docker; applies the patches of `PATCHES_DIR` to the image's vLLM first |
| `index_ab.sh` | One guarded run on one host: the server with MXFP4 index keys, then AgentX or GSM8K, then a clean stop |
| `bench.sh`, `wait_and_bench.sh` | The InferenceX AgentX client at concurrency 1 |
| `gsm8k.py` | GSM8K accuracy of the running server (stdlib only) |
| `recall.py` | Recall over long contexts (stdlib only): a check of the indexer's keys |
| `index_cache_check.sh`, `index_cache_check.py` | The MXFP4 indexer K cache on one GPU against a torch reference (no server, half a minute) |
| `run_tests.sh` | The host-only tests of the patches (no GPU) |

The other folders and scripts here belong to the TP8 work (`README_TP8.md`) or to earlier series, and this setup does
not use them. In particular `patches/` is an earlier series: `serve.sh` applies it when `PATCHES_DIR` is not set.

## Results (zip folders)

In [`results/`](https://github.com/karverma-amd/InferenceX-AMD/tree/karverma-dsv4-vllm/experimental/mi455x_dsv41flash_vllm/results)
on this branch:

| Run | Zip | Contents |
|---|---|---|
| Performance: AgentX, C1, 20 min | [`dsv41flash_mi455x_vllm_tp4_monokernel_c1_mxfp4_index_agentx_20min_20261219.zip`](https://github.com/karverma-amd/InferenceX-AMD/raw/karverma-dsv4-vllm/experimental/mi455x_dsv41flash_vllm/results/dsv41flash_mi455x_vllm_tp4_monokernel_c1_mxfp4_index_agentx_20min_20261219.zip) (3.4 MB) | `mxfp4/`: the AgentX results JSON (`results_.../dsv41flash_fp4_mi455x_vllm_tp4_conc1_mono1.json`), aiperf artifacts, client and benchmark logs, `server.log.gz`, `patches.log`; `queue.log` and the scripts |
| Accuracy: GSM8K, 1,319 questions, C1, and the recall checks | [`dsv41flash_mi455x_vllm_tp4_monokernel_c1_mxfp4_index_gsm8k_accuracy_20261219.zip`](https://github.com/karverma-amd/InferenceX-AMD/raw/karverma-dsv4-vllm/experimental/mi455x_dsv41flash_vllm/results/dsv41flash_mi455x_vllm_tp4_monokernel_c1_mxfp4_index_gsm8k_accuracy_20261219.zip) (0.5 MB) | `gsm8k.json` (summary plus every question's answer, reference and correctness), the `gsm8k_test.jsonl` used, `recall_*.json`, `server.log.gz`, `patches.log`, the scripts |

```bash
unzip dsv41flash_mi455x_vllm_tp4_monokernel_c1_mxfp4_index_gsm8k_accuracy_20261219.zip
python3 -c "import json; print(json.load(open('dsv41flash_mi455x_vllm_tp4_monokernel_c1_mxfp4_index_gsm8k_accuracy_20261219/gsm8k.json'))['summary'])"
# {'n': 1319, 'correct': 1251, 'accuracy': 0.9484..., ...}
```
