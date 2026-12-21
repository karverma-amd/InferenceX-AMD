# Qwen3.8-Flash-Next (176B, MXFP4) on MI455X (gfx1250) in ATOM: TP4, concurrency 1

TP4 here is one 4-GPU MI455X host, served by one ATOM OpenAI server. Each decode step runs native MTP speculative
decode (5 drafts) on the portable `qwen4_exp` path — Gated DeltaNet (GDN) linear attention, Qwen Sparse Attention
(QSA) with its MQA indexer, a 512-expert MXFP4 MoE, hyper-connections and a PLE n-gram table. The results below are
the separate-kernel baseline (`MONO=0`). Patch `0008` adds the gfx1250 single-launch verify step (the "monokernel":
all 48 decoder layers in one persistent kernel per rank) and `serve.sh` now serves with it by default (`MONO=1`); it
has **not been run on GPUs yet** (see *Monokernel status*). CUDA-graph is on; prefill and the sampler run ATOM's
regular path.

This file is the setup the results below used: its config, patches, how to run it, what it measured.

## Results (2026-12-20, one host of 4 x MI455X)

AgentX, concurrency 1, one hour (3,602 s), InferenceX's AgentX traces (`cc-traces-weka-062126`), real MTP acceptance:

| Metric | p50 | p90 | p99 | mean | max |
|---|---|---|---|---|---|
| Interactivity (E2E output tok/s/user; p90/p99 are the fast side) | 120.6 | **189.0** | 239.8 | 120.8 | 356.5 |
| Output length (tokens) | 204 | 814 | 2,065 | 350 | 3,502 |

2,266 of 2,266 requests succeeded; output 220.3 tok/s, input 63,765 tok/s (0.63 req/s). MTP on the agentic workload:
**21.2% acceptance, 2.06 tokens a forward** (≈51% of drafts rejected at position 0 — the MXFP4 draft is weak on real
agentic traffic; a native-precision draft is the lever, and needs the monokernel). Reference: Vera Rubin NVL72 Dynamo
SGLang FP4 is **p90 709 tok/s/user** (InferenceX, 2026-12-18) — a **3.75x interactivity gap** that the monokernel +
native MTP draft are meant to close. See [`results/perf/pareto.png`](results/perf/pareto.png).

Accuracy, the same server right after it: GSM8K, the full test split (1,319 questions, 5-shot, greedy, chat template):

| Filter | Metric | Value | Stderr |
|---|---|---|---|
| flexible-extract | exact_match | **89.23%** | ±0.85% |
| strict-match | exact_match | **89.31%** | ±0.85% |

Accuracy is concurrency-independent here (greedy + MTP is lossless — the target verifies every draft token), so this
holds for C1 and C64. It confirms the MXFP4 port is numerically correct (the QSA scorer arch-guard, the MoE GUGU
interleave and native MTP all produce right answers).

Zips, in [`results/`](results/):

| Run | Zip |
|---|---|
| Performance: AgentX, C1, 60 min | `results/qwen3.8next_mi455x_c1_agentx_perf_20261220.zip` — the aiperf console/CSV/JSON, server metrics, the MTP-acceptance line, and the Pareto (`pareto.png` + `make_pareto.py`) |
| Accuracy: GSM8K, 1,319 questions | `results/qwen3.8next_mi455x_c1_gsm8k_accuracy_20261220.zip` — the full lm-eval results JSON (summary + per-task) |

## What the runs used

| | |
|---|---|
| Host | one node, 4 x MI455X (gfx1250), TP4, single host |
| Image | `rocm/fw-bringup-mlperf:gfx1250-atom-dsv41-pd-20261217c` (ATOM + AITER/FlyDSL, gfx1250) |
| Model | `/assets/model` = [`amd/Qwen3.8-Flash-Next-Quark-MXFP4`](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-MXFP4) (170 GB, 131 shards, Quark MXFP4; GDN kept BF16) |
| Engine | ATOM OpenAI server, portable `qwen4_exp` decode path; **monokernel OFF** (`ATOM_MONO_ENABLE=0`, today `MONO=0`) |
| Serve | `serve.sh`: `-tp 4`, native MTP `--method mtp --num-speculative-tokens 5`, `--kv_cache_dtype bf16 --index-cache-dtype bf16`, CUDA-graph (capture `[1,2,4,8,16]`), `--max-num-seqs 16 --max-num-batched-tokens 16384`, `--max-model-len 262144` (agentic) / `32768` (gsm8k), `--enable-prefix-caching`, `--online_quant_config "$QUANT_OVERRIDE"` |
| Online quant | global `ptpc_fp8`; MoE routed experts stay checkpoint MXFP4; MTP routed experts MXFP4; excluded: `lm_head`, router gates, GDN `conv1d`/`in_proj_*`, indexer, PLE, hyper-connections, `mtp.*shared_expert*`, vision |
| Image overlays | `qsa.py` (gfx1250 QSA scorer arch-guard), `moe.py` (gfx1250 MoE GUGU interleave + `gate_mode=INTERLEAVE`), mounted over the image's ATOM at container start |
| Env | `FLYDSL_GPU_ARCH=gfx1250 MORI_GPU_ARCHS=gfx1250 ATOM_MOE_GU_ITLV=1 ATOM_QSA_FLYDSL_ATTN=0 HF_HUB_OFFLINE=1`; persistent FlyDSL cache mounted at `/root/.flydsl/cache` |
| Acceptance | native MTP, real block verification (lossless) |

## The patches

Two kinds: ATOM source patches (`git format-patch`, against the image's ATOM) under `patches/`, and two runtime
image-overlays under `patches/image-overlays/` applied by mounting the file over the image. `serve.sh` applies the
ATOM patches (`0001`, `0004`–`0008`, in order) to the image's `/app/ATOM` at container start (once; it leaves
`/app/ATOM/.mi455x-fp4-mtp-patches`; `APPLY_PATCHES=0` skips it). They apply cleanly on the image's ATOM
(`a1f16096a`). `0004`–`0007` are the gfx1250 fused-decode scaffold (gated off on their own); `0008` is the kernel and
its runner, and turns it on.

| Patch | Content |
|---|---|
| `0001` refuse Qwen Mono on non-gfx950 | Arch-gates the gfx950-only Qwen monokernel (wave64/permlane32) off on gfx1250 so the portable `qwen4_exp` path serves. Prevents the permlane-based mono from loading on MI455X. |
| `0002` MI455X gfx1250 ATOM agentic recipe + runner | Adds the InferenceX recipe/runner for this model on MI455X ATOM (FP4, native MTP). `agentic.yaml` is the recipe-schema form; `serve.sh` here is the launcher the results actually used. |
| `0004` scaffold gfx1250 single-launch decode package | Creates `atom/models/qwen38/mono/gfx1250/` (`__init__` `enabled()`/`refusal()`). Gated off, importable, no serving change. |
| `0005` build single-launch decode framework | Adds `dims.py` (Qwen TP4 geometry, checkpoint-verified), `config.py` (deployment gate + `READY` flag), dispatch routing. Mono stays refused until `READY=True`. |
| `0006` device-layer foundation (device.py + layout.py) | gfx1250 WMMA primitives (`gload`/`handoff`/`wmma_mx`/`cvt_pk_fp8`) + the fused-step handoff-counter layout. Verified importable and non-overlapping. |
| `0007` step.py orchestration skeleton | Persistent-CTA orchestration: CTA roles, step parity, the 48-layer GDN/QSA walk with PLE injection, the tail and MTP draft. `READY=False`; per-stage WMMA bodies are the remaining work. |
| `0008` single-launch TP4 MTP verify decode | The kernel: hyper-connections, GDN (conv + gated delta rule recurrence), QSA (+ indexer top-k), router + MXFP4 experts + shared expert, PLE, all as phases of one persistent FlyDSL launch per rank (`kernels/`, `READY=True`); `weights.py` (per-rank packing), `runner.py` (install, ATOM pool binding, step metadata, CUDA-graph capturable), `config.py` (refusals), `check.py` (`ATOM_MONO_CHECK`). |
| `image-overlays/qsa.py.gfx1250.diff` | The FlyDSL MQA-logits scorer is a wave64 MFMA kernel (`permlane32_swap`); add `and not _is_gfx1250()` so gfx1250 falls to the Triton `_scorer_mfma` (lowers `tl.dot` to WMMA). Clears the LLVM permlane crash. |
| `image-overlays/moe.py.gfx1250.diff` | gfx1250 `fused_moe` needs the GUGU gate/up row-interleaved layout, not the gfx950 16x16 block shuffle. Shuffle BF16 shared/MTP experts via `moe_shuffle_weight(is_guinterleave=True)` and dispatch with `gate_mode=INTERLEAVE`. |

`patches/` also holds `PORTING_NOTES.md` and `FUSED_DECODE_GFX1250_DESIGN.md` (the fused-decode design + why it is a
dedicated kernel effort). Patch 0003 is intentionally absent (numbering gap).

## Monokernel status

Patch `0008` adds the gfx1250 single-launch verify step. Each MTP verify step runs as **one kernel launch per rank**
covering all 48 target decoder layers (36 GDN + 12 QSA, with layers.1's PLE) and the final hyper-connection combine.
It is a persistent FlyDSL kernel (`min(256, CUs)` CTAs x 256 threads, wave32): the phases are separated by
device-wide handoffs, and the TP4 all-reduces are exchanged directly between the four ranks' kernels through
fine-grained symmetric peer buffers. The embedding, the PLE n-gram/key/value prelude, the LM head, sampling and the
MTP drafter stay on ATOM's path. The layout follows the DeepSeek-V4.1 gfx1250 TP4 monokernel
(`rocm/fw-bringup-mlperf:gfx1250-atom-dsv41-pd-20261216-mono`).

**Status: built and checked on CPU only, never run on a GPU.**

- The kernel compiles for gfx1250 at (B, S) = (1, 4), (1, 6), (2, 6) and (2, 8) with no VGPR spills (194–215 VGPRs).
- The per-rank weight packing round-trips exactly against the checkpoint (real layers, ranks 1 and 3).
- The step-metadata and `ATOM_MONO_CHECK` snapshot/restore logic pass on stub inputs.
- The patch stack applies to the image's ATOM and imports there.

What it serves, and what it refuses:

- It serves TP4 MTP verify steps with S = num_speculative_tokens + 1 in 2..8 and B x S <= 16. With `NSPEC=5` that
  means up to 2 requests, which covers C1.
- Anything else falls back to the portable path for that step: larger batches, prefill, and mixed or checkpointing
  steps.
- It refuses the whole deployment, logging `Qwen gfx1250 mono off: <reason>`, unless it has BF16 KV/index caches,
  block size 64, `ATOM_ENABLE_REPLAYSSM=0` (the classic GDN verify) and `ATOM_GDN_SSM_DTYPE=fp32`. `MONO=1` sets the
  two env switches.

Known deviations from the portable path:

- The GDN/QSA projections use the checkpoint's BF16 weights. The portable path quantizes them online to PTPC FP8
  (`QUANT_OVERRIDE`), so outputs are close but not bit-exact. MTP verification stays lossless with respect to the
  mono target.
- The MoE sums the routed experts and the shared expert in f32.
- The kernel's poll-timeout counter is checked on eager steps only (a timed-out step raises).
- It keeps its own packed weight copies, about 18 GB per rank, allocated at load before the KV cache is sized.

First GPU bring-up (not done yet):

1. Run with `EAGER=1 -e ATOM_MONO_CHECK=1`. Each eager verify step then runs the single launch, restores the state
   slots it wrote, reruns the step on ATOM's model, and logs
   `Qwen gfx1250 mono check (rank r, B b S s): streams max |d| ..., rel ...`. ATOM's result is the one served.
2. Then run without the check, with CUDA graphs on, for GSM8K and AgentX.

On the separate-kernel path a higher-precision MTP draft is blocked: MXFP8/BF16 MoE route to CK XDLOPS kernels that
do not compile on gfx1250, so MXFP4 is the only native grouped-MoE draft precision there.

| File | What it is |
|---|---|
| `README.md` | This file |
| `agentic.yaml` | The InferenceX recipe-schema config for this model on MI455X ATOM |
| `serve.sh` | The ATOM OpenAI-server launcher (env-parametrized: `TP`, `KV`, `EAGER`, `MTP`, `NSPEC`, `MAXLEN`, `MAXSEQS`, `QUANT_OVERRIDE`, `MONO`, `APPLY_PATCHES`); applies the ATOM patches at start |
| `patches/` | ATOM source patches (`0001`–`0008`), the two image-overlays, and the porting/design notes |
| `results/perf/` | AgentX C1 aiperf exports, server metrics, the MTP-acceptance line, the Pareto PNG + script |
| `results/accuracy/` | The GSM8K 1,319-question lm-eval results JSON |
| `results/*.zip` | The perf and accuracy zips |

## Run it

The host needs the image, the model at `/mnt/data/<user>/qwen3.8-flash-next-quark-mxfp4` (mounted at `/assets/model`),
the two image-overlays, and a persistent FlyDSL cache dir. Everything runs on the one host; the server binds
`127.0.0.1:8000` inside its container (reach it via `docker exec`, or run the client as a sidecar sharing the server's
network namespace).

### 1. Host settings

```bash
sudo modprobe amdgpu                                   # after a reboot
echo Y | sudo tee /sys/module/amdgpu/parameters/no_system_mem_limit
sudo sysctl -w kernel.numa_balancing=0
for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance | sudo tee "$f"; done
```

### 2. Serve (TP4, native MTP, MXFP4 draft)

Run from this directory (it is mounted at `/smoke`; `serve.sh` applies `patches/0001,0004-0008` to `/app/ATOM`).
`-e MONO=1` serves verify steps on the single-launch monokernel (patch `0008`); `-e MONO=0` is the separate-kernel
baseline the results above used. For the first monokernel bring-up, use `-e EAGER=1 -e ATOM_MONO_CHECK=1` (see
*Monokernel status*). The startup log should show `Qwen gfx1250 mono: weights packed ...` and
`Qwen gfx1250 mono: S 6, batches (1, 2) on N CTAs, built ...` on each rank; `Qwen gfx1250 mono off: <reason>` means
it refused and the portable path serves.

```bash
IMG=rocm/fw-bringup-mlperf:gfx1250-atom-dsv41-pd-20261217c
# materialize the two image-overlays from the committed diffs (apply to the image's files)
CID=$(docker create "$IMG")
docker cp "$CID:/app/ATOM/atom/model_ops/qwen4_exp/ops/qsa.py" ./qsa.py
docker cp "$CID:/app/ATOM/atom/model_ops/moe.py" ./moe.py
docker rm "$CID"
patch -p1 ./qsa.py < patches/image-overlays/qsa.py.gfx1250.diff
patch -p1 ./moe.py < patches/image-overlays/moe.py.gfx1250.diff

QO='{"global_quant_config":"ptpc_fp8","layer_quant_config":{"*mtp*mlp.experts*":"mxfp4"},"exclude_layer":["lm_head","*mlp.gate","*shared_expert_gate","*language_model*mlp.experts*","*mtp*shared_expert*","*hyper_connection*","*indexer*","*.ple.*","model.visual.*"]}'
docker run -d --name mi455-test --entrypoint bash \
  --device /dev/kfd --device /dev/dri --group-add video \
  --security-opt seccomp=unconfined --ipc=host --shm-size 32g \
  -v $MODEL:/assets/model:ro -v $PWD:/smoke \
  -v $PWD/qsa.py:/app/ATOM/atom/model_ops/qwen4_exp/ops/qsa.py:ro \
  -v $PWD/moe.py:/app/ATOM/atom/model_ops/moe.py:ro \
  -v $FLYDSL_CACHE:/root/.flydsl/cache \
  -e HF_HUB_OFFLINE=1 -e MONO=1 -e FLYDSL_GPU_ARCH=gfx1250 -e MORI_GPU_ARCHS=gfx1250 \
  -e ATOM_QSA_FLYDSL_ATTN=0 -e ATOM_MOE_GU_ITLV=1 -e QUANT_OVERRIDE="$QO" \
  -e TP=4 -e KV=bf16 -e EAGER=0 -e MTP=1 -e NSPEC=5 -e MAXLEN=262144 -e MAXSEQS=16 \
  "$IMG" -c "bash /smoke/serve.sh"
# healthy when the log shows: Application startup complete (~6-8 min warmup)
```

### 3. Performance (AgentX, concurrency 1, 1 hour)

```bash
# aiperf, back-to-back (ignore recorded think-time gaps so decode is measured continuously)
aiperf profile --url http://127.0.0.1:8000 \
  --model amd/Qwen3.8-Flash-Next-Quark-MXFP4 --tokenizer amd/Qwen3.8-Flash-Next-Quark-MXFP4 \
  --concurrency 1 --benchmark-duration 3600 --ignore-trace-delays \
  --tokenizer-trust-remote-code --max-context-length 262144 \
  --public-dataset semianalysis_cc_traces_weka_062126 --apply-chat-template \
  --output-artifact-dir ./agentx_c1_1hr
# P90 interactivity + TPS are in agentx_c1_1hr/profile_export_console.txt
```

### 4. Accuracy (GSM8K, 1,319 questions)

```bash
lm_eval --model local-chat-completions \
  --model_args model=amd/Qwen3.8-Flash-Next-Quark-MXFP4,base_url=http://127.0.0.1:8000/v1/chat/completions,num_concurrent=64,max_retries=3,timeout=900,tokenized_requests=False \
  --tasks gsm8k --apply_chat_template \
  --gen_kwargs do_sample=False,temperature=0.0,max_gen_toks=2048 \
  --output_path ./gsm8k_1319
# exact_match (flexible-extract / strict-match) is in the result table + results JSON
```
