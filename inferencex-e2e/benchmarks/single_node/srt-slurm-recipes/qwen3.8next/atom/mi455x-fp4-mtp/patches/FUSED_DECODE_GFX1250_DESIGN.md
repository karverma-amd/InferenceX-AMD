# Qwen3.8-Flash-Next fused decode on MI455X (gfx1250) — design & scoping

Goal: close the last interactivity gap (measured **294 tok/s/user** on the portable path →
**437** MI355X / **735** Vera Rubin) with a **single-launch fused decode**, the same mechanism
MI355X (`enable-amd-monokernel`) and Vera Rubin (NVFP4 fused decode) use.

## Why a fused kernel (confirmed, not assumed)
On this box, with CUDA-graph ON (target + draft both graphed, `ATOM_DRAFT_CUDAGRAPH=1`) and
MTP tuned, a conc=1 decode forward is ~9.8 ms yielding ~2.87 tok/fwd (TPOT 3.4 ms → 294
tok/s). Profiling levers that would help *eager* overhead gave **zero** gain
(`ATOM_ENABLE_GDN_DECODE_LOSSY_FAST`, `ATOM_USE_GLUON_PA_DECODE`), and the step is already
graphed — so the remaining cost is **genuine kernel work**: per-layer HBM round-trips of the
48-layer state (36 GDN + 12 QSA) + MoE. The fused megakernel wins by keeping block state in
registers/LDS across layers and making handoffs fence-free, eliminating the redundant HBM
traffic and launch/replay seams. No env flag recovers that.

## Architecture (from the proven DeepSeek-V4.1 gfx1250 template)
`atom/models/deepseek_v41/mono/gfx1250/` (8,688 LoC) is the reference: the **whole decode step
as one persistent FlyDSL kernel** (per-rank, per-target-width build):
- Persistent CTAs, one resident per CU, that hand off between stages via **device-scope
  exchange stores (fence-free)**, receive buffers **double-buffered by step parity**.
- Stages: target embedding → N target layers (attention body + indexer/scorer + MoE front +
  TP all-reduce) → head → sampling → verify tail → draft entry → K draft layers → draft tail.
- `step.py` orchestrates; `layout.py` names every handoff counter / LDS region / layer-table
  row; `index_plan.py` / `moe_plan.py` hold per-step arithmetic.

## Qwen mapping (what the gfx1250 kernel must run)
Qwen3.8-Flash-Next is `Qwen4ExpForConditionalGeneration`: 48 layers = **36 GDN (linear
attention) + 12 QSA (sparse) full-attention**, PLE n-gram table, 512-expert MoE (top-10) +
shared expert, hyper-connections, + the MTP (NEXTN) drafter. The **gfx950 Qwen mono**
(`atom/models/qwen38/mono/`, 17,230 LoC) already encodes the exact per-stage logic + schedule
to re-author for wave32/WMMA:

| Qwen stage | gfx950 device code (to port) | gfx1250 WMMA reference that already exists |
|---|---|---|
| GDN (gated delta net) | `kernels/blocks/gdn.py` | `model_ops/attentions/gdn_attn.py` (portable) |
| QK norm + group-quant | `kernels/blocks/qknorm.py` | aiter `fused_qk_rmsnorm_group_quant` |
| QSA sparse attention | `kernels/blocks/sparse.py` | **`qwen4_exp/ops/qsa_gfx1250.py`** (WMMA, proven) |
| QSA index scorer | `kernels/blocks/indexer.py` | `opus/mqa_topk_bf16.py` / `pa_mqa_logits_mxfp4.py` (gfx1250, permlane-free) |
| MoE (routed+shared) | `kernels/blocks/moe*.py` | FlyDSL `grouped_gemm_a8w4_tdm_gfx1250` (proven) |
| hyper-connection | `kernels/blocks/hc.py` | — |
| linear (GEMV/GEMM) | `kernels/blocks/linear.py` | `gemm_a8w8_gfx1250` / OPUS a16w16 |
| MTP draft layer | `qwen38/mono/draft_*` | same layer code, draft shape |

Key arch deltas gfx950→gfx1250 (already catalogued in the repo): wave64→**wave32**;
MFMA→**WMMA 16×16×128**; no `permlane32.swap` (use `permlanex16` pair / DPP). The per-block
`schedules.py` KNOBS (task shapes, MoE k-split, dual-copy mailbox sizes, CTA placement) must
be re-fit for gfx1250 CU/LDS budgets.

## Reuse strategy (so this is adaptation, not from-scratch)
The standalone gfx1250 WMMA kernels we already **proved working** this port are the
device-function reference for each megakernel stage:
- QSA attention: `qsa_gfx1250.py` (TDM gather, LDS ring, WMMA 16×16).
- Index scorer: OPUS `mqa_logits_*` (gfx1250, permlane-free).
- MoE experts: `grouped_gemm_a8w4_tdm_gfx1250` (MXFP4, GUGU-interleave).
They currently run as separate launches; the megakernel inlines them as persistent-CTA device
functions sharing LDS/registers and fence-free handoffs (the hard part).

## Validation plan
- `ATOM_MONO_CHECK=1`: run the production (portable) forward and the single-launch step side
  by side, compare hidden-state / logits relL2 + top-1/top-5 agreement per layer (the DSV4.1
  `debug.py` harness — mirror it).
- `ATOM_MONO_TIMELINE`: per-stage ms to find the schedule's critical path.
- End-to-end GSM8K (we already have a correctness baseline: 11, 391, Paris correct on the
  portable path).

## Scope / effort
Realistically a multi-week specialized FlyDSL effort (the DSV4.1 analogue is ~8.7k LoC; the
gfx950 Qwen mono is ~17k). It is the ATOM kernel team's domain. This repo now gives them: the
proven gfx1250 stage kernels, the exact Qwen stage/schedule source (gfx950 mono), the arch
delta notes, and the package scaffold below.

## Scaffold shipped alongside
`atom/models/qwen38/mono/gfx1250/` package skeleton: `__init__.py` (`enabled()`/`refusal()`
mirroring DSV4.1), `config.py` (deployment + arch gate). It is **self-gated OFF** (refusal
returns "gfx1250 single-launch step not yet implemented") so nothing regresses; flip the gate
on once `kernels/step.py` et al. land. Dispatch point: `qwen38/mono/dispatch.py
:: install_mono_decode` already chooses the mono path; add a gfx1250 branch there that routes
to this package when `enabled()` and `refusal() is None`.
