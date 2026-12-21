# Qwen3.8-Flash-Next → MI455X (gfx1250) on ATOM — porting status

Target: AgentX P90 interactivity **700 tok/s** at low concurrency, TP1, native MTP3.

Model reality: `Qwen3.8-Flash-Next` loads in ATOM as `Qwen4ExpForConditionalGeneration`
(`model_type: qwen4_exp`): GDN (Gated DeltaNet) + QSA sparse attention + PLE + MoE, MTP3 draft.
MI455X = `gfx1250`; MI355X = `gfx950`.

## Patches in this directory
- `0001-...gfx950...patch` (ATOM repo, `atom/models/qwen38/mono/config.py`): arch gate so
  **Qwen Mono refuses on gfx1250** and the portable `qwen4_exp` path serves. The Mono layer
  programs are hand-written gfx950 device code (wave64/MFMA/permlane32) and cannot load on
  gfx1250. Mirrors DeepSeek-V4.1's `mono decode off: arch gfx1250`.
- `0002-...recipe...patch` (InferenceX-AMD repo): the `qwen3.8next/atom/mi455x-fp4-mtp`
  agentic recipe (c1–c64), `amd-master.yaml` entry, and `mi455x`/`cluster:mi455x-amds`
  runners. BF16 KV for the gfx1250 FlyDSL QSA attention.

## Smoke run — what worked on real gfx1250 HW (4× gfx1250, 432 GB each)
Image `rocm/fw-bringup-mlperf:gfx1250-atom-dsv41-pd-20261216-mono`, checkpoint
`amd/Qwen3.8-Flash-Next-Quark-MXFP4` (GDN stored BF16 — required; the `-AttnFP8-PLEFP8`
variant stores GDN FP8 and is rejected by the loader).

Verified end to end up to the attention forward:
1. Model load: 131 shards, 166 GB, ~30 s.
2. Online ptpc_fp8 quant of 96 dense layers; gfx1250 FlyDSL GEMM/MoE kernels
   (`gemm_a8w8_gfx1250`, `grouped_gemm_a8w4_tdm_gfx1250`, `moe_*`) build and run.
3. PLE n-gram table resident in HBM (gfx1250-aware log).
4. MTP drafter loads; ReplaySSM on.
5. **`Qwen mono off: arch gfx1250 ...`** — patch 0001 fires exactly as designed; portable
   path selected.

## The one remaining gap (blocks token generation and the 700 P90 measurement)
Crash at first attention forward:
`LLVM ERROR: Cannot select: intrinsic llvm.amdgcn.permlane32.swap`, from the **QSA sparse
index-logits scorer** (`self_attn.indexer`). Root cause:
- `atom/model_ops/qwen4_exp/ops/qsa.py :: _qsa_paged_mqa_logits_mfma_kernel`
  (`_scorer_mfma`) is **MFMA-based → gfx950 only** (its cross-lane reduction emits
  `permlane32.swap`, which gfx1250 lacks).
- The QSA *paged-GQA attention* already has a gfx1250 WMMA kernel
  (`atom/model_ops/qwen4_exp/ops/qsa_gfx1250.py`), but the *index-logits scorer* does not.
- Independent of KV dtype (reproduced with FP8 and BF16 KV). BF16 KV is still required for
  the attention path (FP8 KV additionally forces a gfx950 attention fallback).

## Iterative bring-up on real gfx1250 HW (4x MI455X, 432 GB) — full findings

Isolated micro-repros on gfx1250 (`smoke/repro_scorer.py`, `smoke/repro_attn.py`) PASS:
- QSA index-logits scorer `qsa_paged_mqa_logits` (BF16 q) — prefill + decode, OK.
- QSA sparse attention `qsa_sparse_paged_gqa` (BF16) incl. `kv_splits` + forced gfx1250 — OK.
- GDN layers, gfx1250 FlyDSL GEMM/MoE (`gemm_a8w8_gfx1250`, `grouped_gemm_a8w4_tdm_gfx1250`,
  `moe_gather_reduce`), PLE, MTP drafter load — all OK.

Full-server forward (tried: images `...20261216-mono` and `...20261217c`; TP1 and TP4;
eager and CUDA-graph; `kv_cache_dtype` fp8 and bf16; `ATOM_QSA_FLYDSL_ATTN=0`;
`ATOM_AITER_FP8_PREFILL_ATTN=0`; `ATOM_USE_FLYDSL_FP8_PREFILL_ATTN=0`; `ATOM_MONO_ENABLE=0/1`)
ALWAYS aborts at the same point:

    [aiter] ... fused_qk_rmsnorm_group_quant(...)   # indexer QK norm -> FP8 index query
    LLVM ERROR: Cannot select: intrinsic llvm.amdgcn.permlane32.swap

Root cause (vendor library, not ATOM Python): the **FP8 index-query path** selects an
aiter gfx950 kernel that emits the gfx950-only `permlane32.swap`, which gfx1250 lacks.
Culprit family (aiter in the image, `permlane32` present):
`aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_rowgroup.py`, `.../fmha_gfx950/*`,
`.../mega_moe_tp/common.py`, `.../sparse_pa_nvfp4_*`. The BF16 scorer path (proven working
above) is NOT selected because `fused_qk_rmsnorm_group_quant` hands the indexer an FP8
query and no ATOM env routes it to the BF16 scorer.

### Status vs 700 P90
NOT measurable yet: no forward completes on gfx1250 with the available aiter builds, so a
P90-interactivity / TPS benchmark cannot be run. This is an **aiter gfx1250 kernel gap**,
outside the ATOM/InferenceX repos these patches touch.

### Next step to a running server / P90 700 (needs aiter, not ATOM)
1. aiter: add a gfx1250 path (WMMA + `permlanex16`-pair reduction instead of `permlane32.swap`)
   to the FP8/FP4 MQA-logits index scorer (`pa_mqa_logits_fp4_rowgroup`) and the FP8 prefill
   attention (`fmha_gfx950`), OR
2. ATOM: route the indexer to the BF16 `qsa_paged_mqa_logits` scorer on gfx1250 (feed
   `q_out_unquantized` from `fused_qk_rmsnorm_group_quant`) — the scorer that already works
   on gfx1250 per the isolated repro, OR
3. use an aiter/ATOM image where the Qwen3.8 gfx1250 FP8 index path is complete (the images
   on this box are DeepSeek-V4.1 bring-up images; their aiter Qwen gfx1250 path is partial).

Repros for fast iteration: `/mnt/data/karverma/smoke/repro_scorer.py`,
`/mnt/data/karverma/smoke/repro_attn.py`, `/mnt/data/karverma/smoke/serve.sh`.

## OPUS: the gfx1250-native path (answer to "do we have OPUS on gfx1250?")

YES. `aiter/ops/opus/` supports gfx1250 (`_arch.py: SUPPORTED_OPUS_ARCHES = {gfx942,
gfx950, gfx1250}`) and ships **permlane-free** MQA index-scoring kernels that are the
gfx1250 replacement for the crashing gfx950 MFMA scorer:
- `aiter/ops/opus/mqa_topk_bf16.py :: mqa_logits_bf16()` (+ top-k) — BF16, imports and runs
  on gfx1250, `grep permlane32 == 0`.
- `aiter/ops/opus/pa_mqa_logits_mxfp4.py :: mqa_logits_mxfp4()` — MXFP4.
- Also `opus/mla.py` has `opus_mla_v4_prefill_a8w8_gfx1250_fwd` etc. (DeepSeek MLA, not Qwen).

The Qwen indexer is a 4-head MQA indexer (`qsa_attention.py:6`), so OPUS `mqa_logits_bf16`
matches structurally. API differs from ATOM's paged `qsa_paged_mqa_logits`:
`mqa_logits_bf16(q, k, weights, row_starts, row_ends, *, cfg: MqaTopkConfig, out)` returns
dense `[rows, keys]` fp32 over per-row windows — so wiring it needs an ATOM-side adapter
(paged compressed-K cache -> OPUS packed-K + row windows, build `MqaTopkConfig`), not a
one-line route. But the kernel already exists and runs on gfx1250, so this is an
integration, not a new-kernel effort.

### Why the dispatch patches/flags did not unblock
ATOM's Qwen indexer scores via its OWN module (`atom/model_ops/qwen4_exp/ops/qsa.py`), not
`aiter.ops.qsa`, and for large prefill routes to the FlyDSL MFMA scorer
(`qsa_flydsl_layout` / `pa_mqa_logits_fp4_rowgroup`, gfx950 MFMA + permlane32). Every tried
config (TP1/TP4, eager/graph, fp8/bf16 KV, `ATOM_QSA_FLYDSL_ATTN=0`,
`ATOM_AITER_FP8_PREFILL_ATTN=0`, aiter `ops/qsa.py` dispatch patch) still aborts at the same
warmup-forward point. The fix must route the gfx1250 Qwen indexer to OPUS `mqa_logits_bf16`
(or ATOM's triton `_scorer_mfma`, which lowers to WMMA on gfx1250 and passed the isolated
repro) + a gfx1250 sparse attention; this is an ATOM `qsa_attention.py` change gated on a
GSM8K correctness check.

NOTE: the repeated permlane32 LLVM aborts crashed the host `amdgpu`/`kfd` driver once;
recovered with `sudo modprobe amdgpu`. Further crash-iterations risk the shared box.
