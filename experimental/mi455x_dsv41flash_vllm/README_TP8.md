# DeepSeek-V4.1-Flash on MI455X (gfx1250) in vLLM: TP8 over two hosts, concurrency 1

TP8 here is two 4-GPU MI455X hosts of one UALink pod, served by one vLLM (its multi-node `mp` executor). Each DSpark
decode step of the one request runs as ATOM's gfx1250 step kernel (ROCm/ATOM pull request 4542: one persistent FlyDSL
kernel a TP rank, behind `--monokernel`) on vLLM's own caches, with the indexer's keys cached in MXFP4; prefill and
the rare step the kernel does not take run vLLM's regular path.

This file is the setup the TP8 results below used: its patches, how to run it, what it measured. `README.md` is the
same setup at TP4 on one host.

## Results (2026-12-20, two hosts of 4 x MI455X)

AgentX, concurrency 1, one hour (3,598 s), InferenceX's scoring, forced acceptance 3.51:

| Metric | p50 | p90 | p95 | mean |
|---|---|---|---|---|
| Interactivity (1/TPOT, tok/s; p90 and p95 are the slow side) | 1,651 | 1,595 | 1,583 | 1,648 |
| Inter-token latency (ms) | 0.606 | 0.627 | 0.632 | 0.608 |
| TTFT (ms) | 144 | 226 | | |
| End-to-end latency (s) | 0.54 | 3.14 | 3.92 | 1.18 |
| Input length (tokens) | 152,439 | 560,676 | 625,109 | 235,993 |
| Output length (tokens) | 554 | 4,657 | 5,907 | 1,529 |

537 of 537 requests succeeded; output 228.1 tok/s, total 35,430 tok/s. The kernel's own figures: a step every
2.130 ms (target launch 1.918 ms), 3.5 tokens a step; no step failure on either host.

Accuracy, the same setup with real block verification, right after it: GSM8K, the full test split (1,319 questions,
greedy, one request at a time): **1,257 correct (95.30%)**, 0 step failures. Recall over long contexts (`recall.py`:
3,000 records in a 26K-token prompt, and 150 records the model wrote itself): 20 of 20 found in every check, on the
kernel's path and on vLLM's regular path.

Zips, in [`results/`](results/):

| Run | Zip |
|---|---|
| Performance: AgentX, C1, 60 min | [`dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_agentx_perf_20261220.zip`](https://github.com/karverma-amd/InferenceX-AMD/raw/karverma-dsv4-vllm/experimental/mi455x_dsv41flash_vllm/results/dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_agentx_perf_20261220.zip): the results JSON (`results_.../dsv41flash_fp4_mi455x_vllm_tp8_conc1_mono1.json`), aiperf artifacts, client and benchmark logs, `run.log`, both nodes' `server.log.gz` and `patches.log`, the scripts |
| Accuracy: GSM8K, 1,319 questions, C1, and the recall checks | [`dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_gsm8k_accuracy_20261220.zip`](https://github.com/karverma-amd/InferenceX-AMD/raw/karverma-dsv4-vllm/experimental/mi455x_dsv41flash_vllm/results/dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_gsm8k_accuracy_20261220.zip): `gsm8k.json` (summary and every question's answer), the `gsm8k_test.jsonl` used, `run.log` (with the recall checks' results), both nodes' `server.log.gz` and `patches.log`, the scripts |

## What the runs used

| | |
|---|---|
| Hosts | `ctheliosr-1b112-b09-2` (the leader: TP ranks 0–3, the API, the client) and `ctheliosr-1b112-b09-1` (ranks 4–7), 4 x MI455X each, one UALink pod (`/sys/class/drm/card1/device/ualink`: `vpod_size 8`, `link_type UALoE`), 100GbE between them |
| Image | `rocm/vllm-dev:nightly_455_wip__torch__1216_b499` on both hosts (vLLM 7203c6da0, ROCm 10.3.0) |
| Model | `/data/DeepSeek-V4.1-Flash` on both hosts |
| Patches | `patches_tp8/` (0001–0021), `patches_tp8_next/` (0022, 0023) and `patches_tp8_front/` (0025, 0026), applied to the image's vLLM at container start |
| vLLM | `--tensor-parallel-size 8 --distributed-executor-backend mp --nnodes 2 --node-rank {0,1} --master-addr <leader>`, the follower `--headless`; `--monokernel`, `--kv-cache-dtype fp8`, `--attention-config '{"indexer_kv_dtype":"mxfp4"}'`, `--max-num-seqs 1`, DSpark with 5 drafts |
| Acceptance | Performance: InferenceX's golden forced acceptance 3.51. Accuracy: real block verification |
| Switches | `VLLM_DSV41_MONO_TABLE_REUSE=1 VLLM_DSV41_MONO_ROUND=1 VLLM_DSV41_MONO_HOLD_OUTPUT=1 VLLM_DSV41_MONO_WQKV_EARLY=1 VLLM_DSV41_MONO_INDEX_FRONT=2` (each off by default in the patches; the run scripts set them) |

| File | What it is |
|---|---|
| `patches_tp8/`, `patches_tp8_next/`, `patches_tp8_front/` | The vLLM patches (`git format-patch`, against the image's vLLM) |
| `tp8_two_node.sh` | Both hosts' servers: `sync`, `check`, `fabric`, `start`, `status`, `stop` |
| `tp8_next_queue.sh` | The runs below as one guarded queue: it starts only on idle GPUs on both hosts and stops its servers if another job appears on them |
| `tp8_run.sh`, `tp8_gsm8k.sh` | One AgentX result run; the recall checks and the GSM8K run. Each ends with a clean stop |
| `serve.sh` | One host's container (applies the patches, starts `vllm serve`); `tp8_two_node.sh` calls it on each host |
| `bench.sh`, `wait_and_bench.sh`, `gsm8k.py`, `recall.py` | The InferenceX AgentX client, the GSM8K scorer, the long-context recall check |
| `run_tests.sh` | The host-only tests of the patches (`TP=8`: with the kernels sized for TP8) |
| `fabric_smoke.py` | Cross-host peer memory on one GPU a host (`tp8_two_node.sh fabric`) |
| `tp8_exp/` | Measurements, experiments and notes past these results. Nothing here needs it |

## The patches

All 25 are merged into the `main` of [karverma-amd/vllm](https://github.com/karverma-amd/vllm) as pull requests
#1–#25, in this order.

| Patch | PR | Content |
|---|---|---|
| 0001 | [#1](https://github.com/karverma-amd/vllm/pull/1) | FlyDSL MXFP4 MoE on gfx1250 serves SiLU with MXFP8 activations (the layout the kernel reads in place) |
| 0002 | [#2](https://github.com/karverma-amd/vllm/pull/2) | ATOM's TP4 C1 step kernels over vLLM's caches; the one-launch step preparation |
| 0003 | [#3](https://github.com/karverma-amd/vllm/pull/3) | The host side: refusals, buffer catalog, weights, pointer tables, step inputs, runner |
| 0004 | [#4](https://github.com/karverma-amd/vllm/pull/4) | `--monokernel` on gfx1250: the seam with vLLM's model runner, sampler and DSpark proposer |
| 0005 | [#5](https://github.com/karverma-amd/vllm/pull/5) | Host-only tests |
| 0006 | [#6](https://github.com/karverma-amd/vllm/pull/6) | Step overhead from ROCm/ATOM #4542: the draft launch held until vLLM queued its output copies, the STOP check after the host preparation, cluster rotation |
| 0007 | [#7](https://github.com/karverma-amd/vllm/pull/7) | ROCm/ATOM #4542's C1 kernels (c7217c23f), vendored: the kernels that build at TP8 (the 0002 kernels do not) |
| 0008 | [#8](https://github.com/karverma-amd/vllm/pull/8) | Those kernels on vLLM's packed KV records (`fp8_ds_mla`), read in place |
| 0009 | [#9](https://github.com/karverma-amd/vllm/pull/9) | The host side on the #4542 kernel contract |
| 0010 | [#10](https://github.com/karverma-amd/vllm/pull/10) | The routed up / gate activations as a build switch (the default, MXFP4, is ATOM's) |
| 0011 | [#11](https://github.com/karverma-amd/vllm/pull/11) | Fewer launches between two target launches; the switches `VLLM_DSV41_MONO_TABLE_REUSE` and `VLLM_DSV41_MONO_ROUND`; the measurement build |
| 0012 | [#12](https://github.com/karverma-amd/vllm/pull/12) | Peer buffers over HIP fabric handles when the TP group spans hosts (ATOM #4542's runtime); one host keeps HIP IPC |
| 0013 | [#13](https://github.com/karverma-amd/vllm/pull/13) | Less host work between a target launch's end and the next launch |
| 0014 | [#14](https://github.com/karverma-amd/vllm/pull/14) | The host tests follow the TP width the kernels are built for |
| 0015 | [#15](https://github.com/karverma-amd/vllm/pull/15) | Decode steps left to the regular path are counted and logged |
| 0016 | [#16](https://github.com/karverma-amd/vllm/pull/16) | Measurement build: every CTA stamps each layer's parts |
| 0017 | [#17](https://github.com/karverma-amd/vllm/pull/17) | Model Runner V2: no draft-token gather when only its width is read (vLLM #64701's runner change) |
| 0018 | [#18](https://github.com/karverma-amd/vllm/pull/18) | Measurement build: two more stamp points inside a layer |
| 0019 | [#19](https://github.com/karverma-amd/vllm/pull/19) | Measurement build: a request's first served steps, one log line a request |
| 0020 | [#20](https://github.com/karverma-amd/vllm/pull/20) | Measurement build: the GPU work the regular path left queued before a request's first served step |
| 0021 | [#21](https://github.com/karverma-amd/vllm/pull/21) | The switch `VLLM_DSV41_MONO_HOLD_OUTPUT`: a regular step's tokens are released when the drafts it draws are done |
| 0022 | [#22](https://github.com/karverma-amd/vllm/pull/22) | vLLM: `--attention-config '{"indexer_kv_dtype":"mxfp4"}'` on gfx1250. The indexer K cache holds MXFP4 keys (68 bytes a key against 132 in FP8); prefill writes them, and vLLM's regular path reads them through a conversion |
| 0023 | [#23](https://github.com/karverma-amd/vllm/pull/23) | The step kernel scores and writes that cache |
| 0025 | [#24](https://github.com/karverma-amd/vllm/pull/24) | Two orderings inside a layer. `VLLM_DSV41_MONO_WQKV_EARLY`: the column-owner CTAs prefetch the next layer's stage-A weights while the TP sum of the layer's output is in flight. `VLLM_DSV41_MONO_INDEX_FRONT`: on the indexer layers the index query, the head weights and their count run before the attention's stage C, and C runs while those stores drain (2: the compressor GEMM past C too) |
| 0026 | [#25](https://github.com/karverma-amd/vllm/pull/25) | Measurement build: stamps of the indexer's stages inside a layer |

`patches_tp8_next/` also holds 0024, a switch that is off by default and that this setup does not set. It was in the
tree the runs used, so the scripts apply it too. It is not in the fork.

`serve.sh` applies the patches for you (the `vllm/` files only). By hand, in a vLLM checkout at the image's revision:
`git am patches_tp8/*.patch patches_tp8_next/*.patch patches_tp8_front/*.patch`.

The fork's `main` is a newer vLLM than the image's, so the results above are of the patch files on the image, not of
that `main`. The step kernel's own files are the same there as in the patches; in vLLM's own files one change needed a
hand merge ([#11](https://github.com/karverma-amd/vllm/pull/11)). On that `main` 240 gfx1250 host tests pass with the
kernels sized for TP4 and for TP8. Nothing has run on a GPU there.

## Run it

Both hosts need the image, the model at `/data/DeepSeek-V4.1-Flash`, and this folder at the same path (inside a
checkout of this repository: `bench.sh` uses `../../inferencex-e2e`); the leader needs key-based `ssh` to the other
host (`PEER`, default `ctheliosr-1b112-b09-1`). Everything below runs on the leader. The containers are named
`mi455x_test`.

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
tmux new -d -s mi455x_test "FAST=0 STAGES=front ./tp8_next_queue.sh"   # one hour of traffic (about 67 minutes in all)
tmux new -d -s mi455x_test "STAGES=front ./tp8_next_queue.sh"          # 20 minutes of traffic (about 27 in all)
tail -f runs/tp8/next_*/queue.log                                              # the result, at the end
tail -f runs/tp8/next_*/front/bench.out | grep --line-buffered -E "intvty|done="   # progress
```

It starts both servers with MXFP4 index keys and the five switches (about 5 minutes to healthy), runs the client,
stops both servers with SIGTERM (leader first), checks VRAM and the kernel log on both hosts, and prints:

```
step period 2.130 ms, target launch 1.918 ms (915 lines); 0 error lines
requests 537, errors 0; ITL p50 0.606 ...; interactivity p50 1651, P90 (p10 of the requests) 1595 tok/s; TTFT p50 144 ms
```

The InferenceX-scored JSON is `runs/tp8/next_*/front/results_*/dsv41flash_fp4_mi455x_vllm_tp8_conc1_mono1.json`. The
queue does not start while a GPU on either host is in use, and it stops, and says why, if its container is killed by
someone else, another job comes onto a GPU, or a rank did not build the two orderings.

### 4. Accuracy (GSM8K) and the recall checks

```bash
# the GSM8K test split (1,319 questions; md5 6493e22fc90d491ae8da0b88ffcfebae)
curl -fL -o gsm8k_test.jsonl https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
tmux new -d -s mi455x_test "DATA=$PWD/gsm8k_test.jsonl STAGES=front_gsm8k ./tp8_next_queue.sh"    # about 15 minutes in all
tail -f runs/tp8/next_*/queue.log
```

The same server settings with real block verification (`SYNTHETIC=0`): with the forced acceptance of the performance
runs the answers are not the model's. It runs `recall.py`'s four checks (expect 20 of 20 records found in each), then
all 1,319 questions, and ends with the summary, the count of step failures (expect 0) and a clean stop. The result
is `runs/tp8/next_*/front_gsm8k/gsm8k.json`.

### 5. By hand

```bash
OUT=$PWD/runs/tp8/manual NEXT=1 NEXT_DIR="$PWD/patches_tp8_next $PWD/patches_tp8_front" INDEX_DTYPE=mxfp4 \
  EXTRA_ENV="VLLM_DSV41_MONO_TABLE_REUSE=1 VLLM_DSV41_MONO_ROUND=1 VLLM_DSV41_MONO_HOLD_OUTPUT=1 VLLM_DSV41_MONO_WQKV_EARLY=1 VLLM_DSV41_MONO_INDEX_FRONT=2" \
  ./tp8_two_node.sh start
./tp8_two_node.sh status    # both nodes' last log lines; the API is the leader's port 8000
./tp8_two_node.sh stop      # always this, not `docker rm -f`
```

`NEXT=1` adds the folders `NEXT_DIR` names to `patches_tp8/`; `INDEX_DTYPE=mxfp4` sets the indexer K cache's keys.
For an accuracy run add `SYNTHETIC=0`.

What to see in the leader's `server.log` once it serves, from every rank:

```
gfx1250 step: built in ... s, 204.0 MB scratch, 50.0 MB receive, kv fp8, index keys mxfp4, ..., the next layer's stage-A weights prefetched early, index front before stage C (mode 2)
gfx1250 step: serving decode (kv fp8)
```

and from rank 0 every 256 served steps `gfx1250 step: 256 steps: period 2.1 ms, target launch 1.9 ms, 3.5 tokens a
step, ...`. There must be no `gfx1250 step: off`, `StepTimeout` or `Traceback` in either node's log.

### 6. Host tests (no GPU)

```bash
# a vLLM checkout at the image's revision with the patches applied
git am /path/to/patches_tp8/*.patch /path/to/patches_tp8_next/*.patch /path/to/patches_tp8_front/*.patch
VLLM_TREE=/path/to/that/checkout ./run_tests.sh           # the kernels sized for TP4: 242 passed
TP=8 VLLM_TREE=/path/to/that/checkout ./run_tests.sh      # sized for TP8: 242 passed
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
- **After a reboot.** The hosts boot with the GPU driver not loaded and its parameters at their defaults; the
  `modprobe` line above loads it with the ones these runs used.
