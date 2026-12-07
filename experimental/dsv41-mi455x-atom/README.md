# DeepSeek-V4.1-Flash — MI455X ATOM AgentX agentic sweep

SemiAnalysis AgentX (agentic-coding) workload for **DeepSeek-V4.1-Flash** served
with **ATOM** on **4x MI455X (gfx1250)**, swept across concurrencies
**C8 / C16 / C32 / C64 / C128 / C256**.

This runs the AgentX client only — no MLPerf endpoints client, rules, accuracy,
or SWE-bench. Speculative decoding uses `dspark` (draft-model MTP) with a forced
synthetic acceptance length of `3.51`.

## 1. Prerequisites

| Thing | What | Where |
|---|---|---|
| Docker image | `rocm/amd-mlperf:dsv41_endpoints-20261125-gfx1250` (id `ff2aecd31f48...`) | loaded into local docker |
| Model | `DeepSeek-V4.1-Flash` weights (FP4 checkpoint, ~45 safetensor shards) | under `/data` (see below) |
| Dataset | `semianalysisai/cc-traces-weka-062126` | auto-downloads from HF on first run |
| Hardware | 4x MI455X (gfx1250) | — |
| Repo dependency | `inferencex-e2e/` (scripts source `inferencex-e2e/benchmarks/check_env.sh`) | repo checkout |

## 2. Where to put the model

The server container bind-mounts the host `/data` directory, and ATOM resolves
the `dsv4.1-flash` model to `/data/DeepSeek-V4.1-Flash`.

```
# Option A: weights directly under /data
/data/DeepSeek-V4.1-Flash/        # config.json, *.safetensors, tokenizer, etc.

# Option B: keep files on a bigger disk and symlink
/data2/DeepSeek-V4.1-Flash/       # real files
/data/DeepSeek-V4.1-Flash -> /data2/DeepSeek-V4.1-Flash   # symlink
```

Point `SA_MODEL_DIR` at the real path (also used as the client tokenizer):
`SA_MODEL_DIR=/data2/DeepSeek-V4.1-Flash` (or `/data/DeepSeek-V4.1-Flash`).
The container serves it as the API name `deepseek-ai/DeepSeek-V4.1-Flash`.

## 3. Where the dataset goes

No manual staging — the AgentX client pulls `semianalysisai/cc-traces-weka-062126`
from Hugging Face into `HF_HOME=${SA_RESULTS_ROOT}/hf` (~3.5 GB first time).
Keep `SA_RESULTS_ROOT` stable to reuse it, or copy an existing `hf/` cache in.
For an offline host, pre-populate that `hf/` dir and set `HF_HUB_OFFLINE=1`.

## 4. How to run

Full sweep:

```bash
cd experimental/dsv41-mi455x-atom

SA_CONC_LIST="8 16 32 64 128 256" \
SA_RESULTS_ROOT=/tmp/sa-agentx \
SA_PERSIST_DIR=$HOME/sa-agentx-results \
SA_MIN_RESULTS_FREE_GB=60 \
SA_MIN_ROOT_FREE_GB=25 \
SA_MAX_RETRIES=3 \
SA_DURATION=3600 \
SA_IMAGE=rocm/amd-mlperf:dsv41_endpoints-20261125-gfx1250 \
SA_IMAGE_ID=sha256:ff2aecd31f48fa456ecca7a3aa80aa625d606e31b579a0c714a8c5fefae61479 \
SA_ACCEPTANCE_LENGTH=3.51 \
SA_MODEL_DIR=/data2/DeepSeek-V4.1-Flash \
SA_MC_LOCAL_IP=<this-node-ionic0-ipv4> \
SA_KEEP_SERVER=0 \
bash run_sweep.sh
```

For each concurrency this starts one fresh ATOM server, runs an AgentX
agentic-coding replay for `SA_DURATION` seconds, writes + validates the
aggregated result JSON, then tears the server down. It auto-skips any
concurrency whose result JSON already exists (resume) and retries a failed
point up to `SA_MAX_RETRIES`.

Single point (debug / quick check):

```bash
CONC=8 SA_RESULTS_ROOT=/tmp/sa-agentx \
SA_IMAGE=rocm/amd-mlperf:dsv41_endpoints-20261125-gfx1250 \
SA_IMAGE_ID=sha256:ff2aecd31f48fa456ecca7a3aa80aa625d606e31b579a0c714a8c5fefae61479 \
SA_DURATION=300 SA_ACCEPTANCE_LENGTH=3.51 \
SA_MODEL_DIR=/data2/DeepSeek-V4.1-Flash \
SA_MC_LOCAL_IP=<ip> SA_KEEP_SERVER=0 \
bash run_point.sh
```

## 5. Environment variables

| Var | Meaning |
|---|---|
| `SA_CONC_LIST` | concurrencies to sweep (run_sweep.sh) |
| `CONC` | single concurrency (run_point.sh) |
| `SA_DURATION` | seconds per point (3600 real, 300 smoke) |
| `SA_RESULTS_ROOT` | working dir + caches (fast/large disk or tmpfs) |
| `SA_PERSIST_DIR` | where logs/results are copied to survive (real disk) |
| `SA_MODEL_DIR` | host path to the weights (also tokenizer) |
| `SA_IMAGE` / `SA_IMAGE_ID` | image tag + id (auto re-tags if the tag disappears) |
| `SA_ACCEPTANCE_LENGTH` | forced spec-decode acceptance (`3.51`) |
| `SA_MC_LOCAL_IP` | this node's `ionic_0` RDMA IPv4 — only used by C256 (Mooncake) |
| `SA_KEEP_SERVER` | `1` keeps the server up after the run (debugging) |
| `SA_MAX_RETRIES` | retries per point before giving up (run_sweep.sh) |
| `SA_MIN_RESULTS_FREE_GB` / `SA_MIN_ROOT_FREE_GB` | preflight free-space guards |

## 6. Topology per concurrency

| Conc | EP / DP-attn | KV offloading | KV cache dtype | Notes |
|---|---|---|---|---|
| 8 | EP1, no DP-attn | none | bf16 | mono decode on |
| 16 | EP1, no DP-attn | none | fp8 | mono off |
| 32 | EP4, DP-attn | none | fp4 | expert-parallel, api-server-count 4 |
| 64 | EP4, DP-attn | none | fp4 | smaller cudagraph sizes |
| 128 | EP4, DP-attn | none | fp4 | as 64 |
| 256 | EP4, DP-attn | dram (mooncake) | fp4 | prefix cache + share_cache routing, RDMA ionic_0, hugepages |

All points: TP4, spec-decoding `dspark` (`num-speculative-tokens=5`), forced
acceptance length `3.51`.

## 7. Output

Per concurrency, under `$SA_PERSIST_DIR/cN/`:

- `dsv41flash_fp4_atom_mi455x_tp4-ep{N}-dpa{bool}_concN.json` — aggregated result
- `atom_server.log`, `agentic.log`, `start_server.log`, `benchmark.log`
- `aiperf_artifacts/` (profile exports; large ones gzipped)

Plus `sweep.log` and `sweep_status.txt` at `$SA_PERSIST_DIR`.

## 8. Layout

```
experimental/dsv41-mi455x-atom/
  run_sweep.sh              sweep loop: preflight guards, hugepages (C256), retry+resume, log persist
  run_point.sh              per-concurrency driver: ATOM server + AgentX client
  serving/
    configs/dsv4.1-flash/mi455x/atom/
      server_C{8,16,32,64,128,256}.env       original serving configs (from zip)
      server_C{8,16,32,64,128,256}_sa.env    SemiAnalysis overlays (sampler mount, cleanup-label override)
    aiter-configs/fused_mixed_sample/DEFAULT.json   gfx1250 sampler-config fix
    docker/patches/dsv41-gfx1250/{aiter,atom,mori}/*.patch
    utility/ utils/         start/stop server, preflight, prestart hooks, framework functions
  provenance/envs.json      per-concurrency env dump the srt-slurm recipe was generated from
```

The schema-2 srt-slurm recipe lives at
`inferencex-e2e/srt-slurm-recipes/dsv41flash/atom/mi455x-fp4-dspark/agentic.yaml`.

## 9. Notes / caveats

- **C256** needs hugepages + Mooncake RDMA over `ionic_0`. `run_sweep.sh` reserves
  and releases hugepages (needs passwordless `sudo tee` to the hugepages sysfs);
  set `SA_MC_LOCAL_IP` to this node's ionic0 IPv4.
- The `fused_mixed_sample` gfx1250 fix mounts a copy of the gfx950 sampler config,
  because unfiltered AgentX requests route ATOM to `fused_mixed_sample`, which
  ships no gfx1250 triton config.
- The image bakes an expired `cleanup.date` label; the `*_sa.env` files override it
  to `2099-01-01` so a host container-cleanup reaper won't kill the server mid-run.
  Confirm your container survives startup before launching the full sweep.
- The CI master-config entry (`amd-master.yaml`) and the `runners.yaml` mi455x
  cluster/label are not added yet, so this is not wired into `infx generate` CI.
