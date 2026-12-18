# DeepSeek-V4.1-Flash on MI455X (gfx1250) in vLLM: TP8 over two hosts, concurrency-1 mono decode

TP8 here is two 4-GPU MI455X hosts of one UALink pod, served by one vLLM (its multi-node `mp` executor). Each DSpark
decode step of the one request runs as ATOM's gfx1250 step kernel (ROCm/ATOM pull request 4542: one persistent FlyDSL
kernel a TP rank) on vLLM's own caches; prefill and the rare step the kernel does not take run vLLM's regular path.

This file covers what the TP8 runs of 2026-12-18 used, and only that. `README.md` is the TP4 work on one host.

## Results (2026-12-18, B09-2 + B09-1)

AgentX, concurrency 1, one hour, InferenceX's scoring (524 requests, 0 errors), against the one-hour TP4 run of
2026-12-17 on one host:

| Run | Interactivity p50 (tok/s) | Interactivity P90 (tok/s) | ITL p50 (ms) | ITL p90 (ms) | TTFT p50 (ms) | Output TPS | Total TPS |
|---|---|---|---|---|---|---|---|
| TP4, one host, one hour (12-17) | 1,326 | 1,270 | 0.750 | 0.790 | 145 | 219.3 | 34,185 |
| TP8, two hosts, one hour (12-18) | 1,476 | 1,381 | 0.678 | 0.724 | 147 | 225.4 | 34,712 |

P90 is the rate 90% of the requests beat. The step period over the hour was 2.425 ms, the target launch 2.211 ms.

GSM8K (the full test split, 1,319 questions, greedy, one request at a time, real block verification):

| Run | Correct | Accuracy |
|---|---|---|
| TP4, one host (12-17) | 1,264 / 1,319 | 95.83% |
| TP8, two hosts (12-18) | 1,257 / 1,319 | 95.30% |

No failed request and no kernel failure in either. One run's standard error is about 0.6 points, and greedy decoding on
this kernel is not bit-repeatable (14 questions right only at TP4, 7 only at TP8): the difference is within one run's
noise, and one run does not show that there is none.

Zips, in [`results/`](results/):

| Run | Zip |
|---|---|
| Performance: AgentX, C1, 60 min | [`dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_agentx_perf_20261218.zip`](https://github.com/karverma-amd/InferenceX-AMD/raw/karverma-dsv4-vllm/experimental/mi455x_dsv41flash_vllm/results/dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_agentx_perf_20261218.zip): the results JSON (`results_.../dsv41flash_fp4_mi455x_vllm_tp8_conc1_mono1.json`), aiperf artifacts, client and benchmark logs, `run.log`, both nodes' `server.log.gz` and `patches.log`, the scripts |
| Accuracy: GSM8K, 1,319 questions, C1 | [`dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_gsm8k_accuracy_20261218.zip`](https://github.com/karverma-amd/InferenceX-AMD/raw/karverma-dsv4-vllm/experimental/mi455x_dsv41flash_vllm/results/dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_gsm8k_accuracy_20261218.zip): `gsm8k.json` (summary and every question's answer), the `gsm8k_test.jsonl` used, `run.log`, both nodes' `server.log.gz` and `patches.log`, the scripts |
| Performance: AgentX, C1, 20 min, without the hold-output switch | [`dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_agentx_20min_20261218.zip`](https://github.com/karverma-amd/InferenceX-AMD/raw/karverma-dsv4-vllm/experimental/mi455x_dsv41flash_vllm/results/dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_agentx_20min_20261218.zip) (1,464 p50 / 1,360 P90 over the shorter first part of the trace) |

## What the runs used

| | |
|---|---|
| Hosts | `ctheliosr-1b112-b09-2` (the leader: TP ranks 0–3, the API, the client) and `ctheliosr-1b112-b09-1` (ranks 4–7), 4 x MI455X each, one UALink pod (`/sys/class/drm/card1/device/ualink`: `vpod_size 8`, `link_type UALoE`), 100GbE between them |
| Image | `rocm/vllm-dev:nightly_455_wip__torch__1216_b499` on both hosts (vLLM 7203c6da0, ROCm 10.3.0) |
| Model | `/data/DeepSeek-V4.1-Flash` on both hosts |
| Patches | `patches_tp8/` (21 patches), applied to the image's vLLM at container start |
| vLLM | `--tensor-parallel-size 8 --distributed-executor-backend mp --nnodes 2 --node-rank {0,1} --master-addr <leader>`, the follower `--headless`; `--monokernel`, `--kv-cache-dtype fp8`, `--max-num-seqs 1`, DSpark with 5 drafts |
| Acceptance | Performance: InferenceX's golden synthetic acceptance 3.51. Accuracy: real block verification |
| Switches | `VLLM_DSV41_MONO_TABLE_REUSE=1 VLLM_DSV41_MONO_ROUND=1 VLLM_DSV41_MONO_HOLD_OUTPUT=1` (each off by default in the patches; `tp8_run.sh` and `tp8_gsm8k.sh` set them) |

| File | What it is |
|---|---|
| `patches_tp8/` | The vLLM patch series of the TP8 runs (`git format-patch`, against the image's vLLM) |
| `tp8_two_node.sh` | Both hosts' servers: `sync`, `check`, `fabric`, `start`, `status`, `stop` |
| `tp8_run.sh` | One AgentX result run (20 minutes, or one hour with `FAST=0`), then a clean stop |
| `tp8_gsm8k.sh` | The GSM8K accuracy run, then a clean stop |
| `serve.sh` | One host's container (applies the patches, starts `vllm serve`); `tp8_two_node.sh` calls it on each host |
| `bench.sh`, `wait_and_bench.sh`, `gsm8k.py` | The InferenceX AgentX client and the GSM8K scorer, as for TP4 |
| `run_tests.sh` | The host-only tests of the patches (`TP=8`: with the kernels sized for TP8) |
| `tp8_slices.sh`, `layer_profile.py`, `stream_probe.py`, `fabric_smoke.py` | The measurements below: short slices, the layer profile, chunk arrival times, cross-host peer memory |

## The patches

`patches_tp8/`, in order. 0001–0006 are the TP4 series (`patches/` 0001–0005 and 0007); the rest is the TP8 work. The
runs also had the TP4 series' NVFP4-KV patch applied, which does nothing with the FP8 cache and is not part of this set;
the set as it is here was checked with the host tests (227 pass at TP4 and at TP8) and one short two-host slice.

| Patch | Content |
|---|---|
| 0001 | FlyDSL MXFP4 MoE on gfx1250 serves SiLU with MXFP8 activations (the layout the kernel reads in place) |
| 0002 | ATOM's TP4 C1 step kernels over vLLM's caches; the one-launch step preparation |
| 0003 | The host side: refusals, buffer catalog, weights, pointer tables, step inputs, runner |
| 0004 | `--monokernel` on gfx1250: the seam with vLLM's model runner, sampler and DSpark proposer |
| 0005 | Host-only tests |
| 0006 | Step overhead from ROCm/ATOM #4542: the draft launch held until vLLM queued its output copies, the STOP check after the host preparation, cluster rotation |
| 0007 | ROCm/ATOM #4542's C1 kernels (c7217c23f), vendored: the kernels that build at TP8 (the 0002 kernels do not) |
| 0008 | Those kernels on vLLM's packed KV records (`fp8_ds_mla`), read in place |
| 0009 | The host side on the #4542 kernel contract |
| 0010 | The routed up / gate activations as a build switch (the default, MXFP4, is ATOM's) |
| 0011 | Fewer launches between two target launches, the two host switches (`TABLE_REUSE`, `ROUND`) and the measurement build (`VLLM_DSV41_MONO_GAP=1`), on the #4542 kernels |
| 0012 | Peer buffers over HIP fabric handles when the TP group spans hosts (ATOM #4542's runtime); one host keeps HIP IPC |
| 0013 | Less host work between a target launch's end and the next launch |
| 0014 | The host tests follow the TP width the kernels are built for |
| 0015 | Decode steps left to the regular path are counted and logged |
| 0016 | Measurement build: every CTA stamps each layer's parts (`VLLM_DSV41_MONO_LAYER_STAMPS`) |
| 0017 | Model Runner V2: no draft-token gather when only its width is read (vLLM #64701's runner change) |
| 0018 | Measurement build: two more stamp points inside a layer |
| 0019 | Measurement build: a request's first served steps, one log line a request |
| 0020 | Measurement build: the GPU work the regular path left queued before a request's first served step |
| 0021 | `VLLM_DSV41_MONO_HOLD_OUTPUT=1`: a regular step's tokens are released when the drafts it draws are done |

`serve.sh` applies them for you (the `vllm/` files only). By hand, in a vLLM checkout at the image's revision:
`git am patches_tp8/*.patch`.

### Pull requests

The whole series is merged into the `main` of [karverma-amd/vllm](https://github.com/karverma-amd/vllm) (2026-12-18, in
this order; `main` is then at `93f29cb8d`). 0001–0005 were merged with the TP4 work
([#1](https://github.com/karverma-amd/vllm/pull/1)–[#5](https://github.com/karverma-amd/vllm/pull/5)); the rest:

| PR | Patch | What it does |
|---|---|---|
| [#6](https://github.com/karverma-amd/vllm/pull/6) | 0006 | ATOM #4542's host overlap and cluster rotation on the TP4 kernel |
| [#7](https://github.com/karverma-amd/vllm/pull/7) | 0007 | ROCm/ATOM #4542's C1 kernels (c7217c23f), vendored: the step kernels that build at TP8 |
| [#8](https://github.com/karverma-amd/vllm/pull/8) | 0008 | Those kernels on vLLM's packed KV records (`fp8_ds_mla`), read in place |
| [#9](https://github.com/karverma-amd/vllm/pull/9) | 0009 | The host side on the #4542 kernel contract |
| [#10](https://github.com/karverma-amd/vllm/pull/10) | 0010 | The routed up / gate activations as a build switch |
| [#11](https://github.com/karverma-amd/vllm/pull/11) | 0011 | Fewer launches between two target launches, the two host switches, the measurement build |
| [#12](https://github.com/karverma-amd/vllm/pull/12) | 0012 | Peer buffers over HIP fabric handles when the TP group spans hosts |
| [#13](https://github.com/karverma-amd/vllm/pull/13) | 0013 | Less host work between a target launch's end and the next launch |
| [#14](https://github.com/karverma-amd/vllm/pull/14) | 0014 | The host tests follow the TP width the kernels are built for |
| [#15](https://github.com/karverma-amd/vllm/pull/15) | 0015 | Decode steps left to the regular path are counted and logged |
| [#16](https://github.com/karverma-amd/vllm/pull/16) | 0016 | Measurement build: every CTA stamps each layer's parts |
| [#17](https://github.com/karverma-amd/vllm/pull/17) | 0017 | Model Runner V2: no draft-token gather when only its width is read |
| [#18](https://github.com/karverma-amd/vllm/pull/18) | 0018 | Measurement build: two more stamp points inside a layer |
| [#19](https://github.com/karverma-amd/vllm/pull/19) | 0019 | Measurement build: a request's first served steps |
| [#20](https://github.com/karverma-amd/vllm/pull/20) | 0020 | Measurement build: the GPU work queued before a request's first served step |
| [#21](https://github.com/karverma-amd/vllm/pull/21) | 0021 | `VLLM_DSV41_MONO_HOLD_OUTPUT=1`: a regular step's tokens wait for the drafts it draws |

The fork's `main` is a newer vLLM than the image's, so the results above are of `patches_tp8/` on the image, not of
that `main`:

- The step kernel's own files (`mono/gfx1250/`, `mono/common/hip_fabric.py`, `peer_memory.py`, the tests) are the
  same there as in the patches. In vLLM's own files one change needed a hand merge ([#11](https://github.com/karverma-amd/vllm/pull/11):
  `model_runner.py`, `model_states/interface.py`, `deepseek_v41/amd/model_state.py`, where that `main` already has
  hooks for the logits rows and the draft counts); the others applied as they are.
- On that `main` the 227 gfx1250 host tests pass with the kernels sized for TP4 and for TP8 (its `mono/gfx1250`,
  `mono/common` and tests, over the image's vLLM). Nothing has run on a GPU there.

## Run it

Both hosts need the image, the model at `/data/DeepSeek-V4.1-Flash`, and this folder at the same path; the leader
needs key-based `ssh` to the other host (`PEER`, default `ctheliosr-1b112-b09-1`). Everything below runs on the leader.

### 1. Host settings (both hosts)

```bash
# after a reboot
sudo modprobe amdgpu gpu_recovery=0 halt_if_hws_hang=1 mtype_local=0 noretry=1
# before a run
echo Y | sudo tee /sys/module/amdgpu/parameters/no_system_mem_limit
sudo sysctl -w kernel.numa_balancing=0
sudo cpupower frequency-set -g performance
```

### 2. Sync and check

```bash
./tp8_two_node.sh sync     # this folder's scripts and patches to the other host
./tp8_two_node.sh check    # both hosts: idle GPUs, host settings, the pod's 8 accelerators, the image, the mesh port
./tp8_two_node.sh fabric   # ~20 s, one GPU a host: cross-host peer memory (the step kernel needs it)
```

`check` must show `VRAM% 0 0 0 0`, `KFD processes: 0`, `vpod_active_accels=[0 1 2 3 4 5 6 7]` on both hosts and the
mesh port open. `fabric` must print `IMPORT read PASS` and `EXPORT PASS`.

### 3. Performance (AgentX, concurrency 1)

```bash
tmux new -d -s c1run "FAST=0 ./tp8_run.sh"     # one hour of traffic (about 67 minutes in all)
tmux new -d -s c1run ./tp8_run.sh              # 20 minutes
tail -f runs/tp8/run_*/bench.out | grep --line-buffered -E "intvty|done="   # progress
tail -f runs/tp8/run_*/run.log                                              # the result, at the end
```

It starts both servers (about 5 minutes to healthy), runs the client, stops both servers with SIGTERM (leader first),
checks VRAM and the kernel log on both hosts, and prints the step period and the client's ITL, interactivity (p50 and
P90) and TTFT. The InferenceX-scored JSON is `runs/tp8/run_*/results_*/dsv41flash_fp4_mi455x_vllm_tp8_conc1_mono1.json`.

### 4. Accuracy (GSM8K)

```bash
# the GSM8K test split (1,319 questions; md5 6493e22fc90d491ae8da0b88ffcfebae)
curl -fL -o gsm8k_test.jsonl https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
tmux new -d -s c1run "DATA=$PWD/gsm8k_test.jsonl ./tp8_gsm8k.sh"    # about 5 minutes to healthy, 7 for the questions
tail -f runs/tp8/gsm8k_*/run.log
```

The same server settings with real block verification (`SYNTHETIC=0`): with the synthetic acceptance of the performance
runs the answers are not the model's. It ends with the summary, the count of step failures (expect 0) and a clean stop.

### 5. By hand

```bash
OUT=$PWD/runs/tp8/manual EXTRA_ENV="VLLM_DSV41_MONO_TABLE_REUSE=1 VLLM_DSV41_MONO_ROUND=1 VLLM_DSV41_MONO_HOLD_OUTPUT=1" ./tp8_two_node.sh start
./tp8_two_node.sh status    # both nodes' last log lines; the API is the leader's port 8000
./tp8_two_node.sh stop      # always this, not `docker rm -f`
```

What to see in the leader's `server.log` once it serves: `gfx1250 step: built in ... 50.0 MB receive, kv fp8` and
`gfx1250 step: serving decode (kv fp8)` from every rank, and no `gfx1250 step: off`.

### 6. Host tests (no GPU)

```bash
git clone https://github.com/karverma-amd/vllm && T=$PWD/vllm    # or a checkout with patches_tp8/ applied
TESTS="/t/models/deepseek_v41/amd/test_gfx1250_step_build.py /t/models/deepseek_v41/amd/test_gfx1250_step_config.py \
  /t/models/deepseek_v41/amd/test_gfx1250_step_inputs.py /t/models/deepseek_v41/amd/test_gfx1250_step_records.py \
  /t/models/deepseek_v41/amd/test_gfx1250_step_runner.py /t/models/deepseek_v41/amd/test_gfx1250_step_seam.py \
  /t/models/deepseek_v41/amd/test_gfx1250_step_tables.py /t/models/deepseek_v41/amd/test_gfx1250_step_weights.py \
  /t/models/deepseek_v41/amd/test_hip_fabric.py"
VLLM_TREE=$T ./run_tests.sh $TESTS          # the kernels sized for TP4: 227 passed
TP=8 VLLM_TREE=$T ./run_tests.sh $TESTS     # sized for TP8: 227 passed
```

It mounts the tree's `mono/gfx1250`, `mono/common` and tests into the image (no GPU device) and runs pytest there.

## What had to be fixed to serve on two hosts

- **The mesh.** Gloo and RCCL advertise the address the host name resolves to, `127.0.1.1` on these hosts, and the TP
  group's mesh is refused. `serve.sh` binds both to the interface that reaches the leader.
- **The follower.** A follower without `--headless` starts an engine of its own and fails in its first
  `collective_rpc`. `serve.sh` passes it for node ranks above 0.
- **Peer memory.** The step kernel's ranks write into each other's receive buffers. HIP IPC handles do not cross
  hosts; HIP fabric handles do, inside one UALink pod (0012, `fabric_smoke.py`).
- **Stopping.** `docker rm -f` of the leader while it waited for a dead follower left no-retry page faults and two dead
  workers holding ~100 GB of VRAM each (the host needed a reboot). `tp8_two_node.sh stop` sends SIGTERM to the servers,
  the leader first, and reports VRAM and the kernel log; every stop since was clean.

## What the measurements showed

Short slices (`tp8_slices.sh`: one server start an arm, 2–2.5 minutes of AgentX traffic, the measurement build; not
result runs). Rank 0's step log; rank 4, on the other host, reads the same within 0.01 ms:

| Arm | Step period (ms) | Target launch (ms) | Before the draft | Draft launch | After it |
|---|---|---|---|---|---|
| `base` (switches off) | 2.455 | 2.213 | 0.028 | 0.173 | 0.036 |
| `both` (`TABLE_REUSE`, `ROUND`) | 2.433 | 2.212 | 0.022 | 0.177 | 0.018 |
| `kvfp4` (both, the NVFP4 KV cache) | 2.415 | 2.196 | 0.022 | 0.180 | 0.016 |
| `hold` (both, `HOLD_OUTPUT`) | 2.415 | 2.203 | 0.022 | 0.174 | 0.016 |

- **TP8 against TP4.** Eight ranks shorten the target launch by a few percent only: one-hour interactivity is 11%
  (median) and 9% (P90) over TP4's, from TP8, the host fixes and the hold-output switch together.
- **Scheduling depth** (`--async-scheduling-depth`; the two-tray GB300 / Vera Rubin runs use 6) was not run: at the
  default depth every one of the eight ranks has the next step ready and waits 1.36–1.52 ms for the previous target
  launch on 99–100% of steps, so no rank's host is ever the late one.
- **KV cache format.** The NVFP4 compressed cache serves at TP8 and changes nothing (a plain layer 43.7 µs against
  43.6): the FP8 cache stays.
- **Where the target launch goes** (`layer_profile.py`, slice `profile`, AgentX contexts): entry 33 µs; 30 plain layers
  44.4 µs each (35 before the routed down, 3 the down, 5.5 the push to the next layer); indexer layers 2, 8, 14 about
  100 µs each, layer 20 141 µs, layers 24–36 65 µs each; the last layer, head, sampling and verification 88 µs. The
  eight indexer layers cost 345 µs over plain ones: about 160 µs at any context, about 180 µs the scan of a long one.
  Every rank scans every row.
- **The step follows the context.** Over the hour the trace's requests grow from a median of 120K input tokens (first
  ten minutes) to 600K (minutes 40–50); the target launch goes from 2.11 to 2.32 ms, the interactivity median from
  1,485 to 1,381 tok/s.
- **P90 is set by short answers.** A request's decode time fits a per-token rate plus a fixed cost (0.676 ms a token
  plus 4.0 ms a request without the switch below), and the slowest tenth are answers of 10–150 tokens.
  `stream_probe.py` and slice `trace` place most of that cost: the first token leaves while the regular path still
  draws the first drafts (about 2.5 ms of GPU work), the kernel's first step queues behind them, and the client waits
  5.3–5.9 ms for the second chunk against 2.2–2.4 ms a step after it.
- **The hold-output switch** (0021) releases a regular step's tokens when its drafts are drawn. It moves that time, it
  does not remove it: the first token is about 2 ms later, the request ends when it did. Slices `trace` (off) and `hold`
  (on), the same first requests: the fixed cost a request 3.61 to 0.62 ms, short answers' median 1,224 to 1,373 tok/s,
  TTFT p50 147 to 149 ms. In the one-hour run the fit is 0.69 ms a token plus 0.7 ms a request.

The measurement arms, each about 8 minutes (`tmux new -d -s c1run "ARMS='both profile' ./tp8_slices.sh"`): `base`,
`both`, `profile` (then `layer_profile.py` prints each rank's layers), `kvfp4`, `trace` (with `stream_probe.py`), `hold`.

## Open

- Accuracy: one GSM8K run at TP8. A repeat would say whether the 0.5 points under TP4 are noise.
- The indexer layers' scan of the context (about 180 µs a step at AgentX contexts, growing with the context, the same
  work on all eight ranks) and their fixed 160 µs are where the next step of the kernel's time is.
- 1,600 tok/s P90 needs a step period near 2.10 ms (2.43 ms over the hour now).
