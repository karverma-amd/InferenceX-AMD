# port-draft: DSpark draft step and per-step fixed costs on gfx1250

Nothing here ran on a GPU. Host tests pass; the GPU check script is written but has never executed.

## 1. Environment-only settings (no patch)

| Setting | Effect | Note |
|---|---|---|
| `-e AITER_LOG_LEVEL=WARNING` | Silences every aiter INFO line (`grouped CSV config selected/miss`, `no grouped CSV config matched`, `not found tuned config`, `merge tuned file`). Warnings and errors still print. | aiter `__init__.py:17`; valid values DEBUG/INFO/WARNING/ERROR. Side effect: vLLM's startup summary "AITER has no tuned config for N GEMM shapes" is no longer collected. It removes the log I/O, not the table scan behind the `selected` lines (see 3c). |

Nothing else is env-only:
- `AITER_CONFIG_GROUPED_FMOE` / `AITER_CONFIG_GEMM_BF16` take a `:`-separated file list, but setting one replaces the default list (configs/ + 11 model_configs/ files), so an extra CSV means spelling out all of them. Use the switch in 2c instead.
- There is no vLLM option that reduces the per-step DP sync while the prefill hold is on (see 3e).
- ATOM's HIP/HSA variables (`HIP_FORCE_DEV_KERNARG=1 GPU_MAX_HW_QUEUES=5 HSA_ENABLE_SDMA=1 ...`, report section 3) I did not examine; they remain an untested A/B.

Switches below go through `EXTRA_ENV="A=1 B=1"` of dep8.sh so both hosts get them.

## 2. What was ported (all default off, no effect off gfx1250)

Branch `port-draft` in /tmp/rb_port/draft/vllm, two commits on dep8, patches in /tmp/rb_port/draft/patches/:
- `0001-gfx1250-DSpark-draft-step-SWA-metadata-in-the-draft-.patch`
- `0002-MegaMoE-on-gfx1250-a-coarse-recv-bound-VLLM_MEGA_MOE.patch`

### 2a. `VLLM_DSV41_GFX1250_DRAFT_META=1` - draft metadata recorded in the draft graph
Verified in code: `DeepseekV41ROCMAiterSparseSWAMetadataBuilder.supports_draft_decode_metadata_update = _ON_GFX950` (rocm.py:504), so `DFlashSpeculator` (dflash/speculator.py:729) calls `_build_uniform_attn_metadata` eagerly before every draft step, then replays the FULL graph. Per draft SWA cache group (3 draft layers) that is 8 launches (torch.ge, lens zero fill, the non-causal index kernel, row count, cumsum, compaction, 2 copies into graph buffers) plus 3 GPU allocations and the host-side CommonAttentionMetadata.
With the switch the builder reports support, `swa_decode_meta.update` (plain Triton, already used on gfx950) is recorded in the FULL graph (token-to-request kernel + 1 launch up to 32 rows, 2 above), and a replayed step only refreshes the kernel block tables. `update` writes the builder's own buffers, which the metadata of the generic build views, so `build` is unchanged by this switch.

### 2b. `VLLM_DSV41_GFX1250_DECODE_META=1` - fused SWA decode metadata build
`swa_decode_meta._max_rows()` returns "all rows" on gfx1250, so pure-decode batches (target causal rows and the draft block) build SWA metadata in 1-2 launches a SWA cache group instead of 8, as on gfx950. The target's metadata is built eagerly every step for every SWA group (the baseline has about 10 groups), so this removes roughly 60-70 eager launches a decode step. Mixed/prefill batches keep today's build. Independent of 2a.

### 2c. `VLLM_DSV41_GFX1250_DRAFT_MOE_CONFIG=1` - grouped-GEMM rows for the draft MoE
Verified: neither aiter table has an `expert=16` row; gfx1250 rows for hidden 5120 / inter 2304 exist for 24, 48, 96, 97, 192, 384 experts. `expert` is a hard key, so the draft falls back to `tile_m=64 n_warp=4 num_buffers=2` and aiter's kernel defaults (tuned 48-expert rows use tile_m 16 up to 512 tokens, 32 at 1024, 64 at 2048, 128 above, with other tile_n/tile_k/buffers).
The draft model's constructor registers rows for its experts per rank in aiter's in-process table (as `_register_aiter_profile` does for gfx950), copied per (activation format, fused combine) group from the smallest tuned expert count above 16: the 48-expert rows for the unfused a8w4 path (`aiter_flydsl_mxfp4_bf16`), the 24-expert rows for MegaMoE's fp4 / fused-combine path. Copies match any top-k and carry no measured time, so a real aiter row always wins. The tiles are a heuristic, not a tuning.

### 2d. `VLLM_MEGA_MOE_RECV_BOUND_COARSE=1` - source of the `grouped CSV config selected` flood
Finding: with `VLLM_MEGA_MOE_RECV_BOUND=1` the per-step bound (sum of DP token counts) is part of the key of aiter's `_find_grouped_config` (`split_m`, lru_cache 1024). An exact bound is a new key on most Python-executed steps; each new key scans the 696-row table and logs one line. Measured in the image on CPU: 1.16 ms per uncached lookup for 48 experts a rank, 1.98 ms for the draft's 16 (a miss scans twice), 0.7 us cached. Graph replays do not pay it; steps that run the MoE in Python (prefill-carrying steps) do.
The switch rounds the bound up to four significant bits (at most 1/8 more rows, 8 values a power of two), still a function of the DP-agreed counts so every rank passes the same value. aiter accepts any bound in (0, max_recv]; the device-side row count still skips the tail.
MegaMoE's settings agreement check now also covers this switch and 2c (2c changes the draft's compact layout, so hosts that differ are refused at startup).

## 3. Findings not ported, with reasons

a. Fused draft glue and `sampled_rows` (dspark.py:187, :490): both sit behind `monokernel_cdna3_or_4()`, i.e. `--monokernel`, which does not run under data parallelism. Not a gfx1250 gap for DEP8.
b. One-launch Markov chain: gfx950's is the `amd_kernels` route `markov` (package not in the image). `ops/fused_markov.py` is monokernel-only and unrolls at most 8 rows (gfx950 already prefers vLLM's loop from 6 rows). At c256 the ~9 launches x 5 steps are inside the FULL graph, so there is no host cost to remove. Not feasible / not useful here.
c. Gate GEMM (N=384 and N=128, K=5120). Correction to the dive report: the tuned gfx1250 rows are all `outdtype=torch.bfloat16`; vLLM asks for `otype=torch.float32` (`rocm_fp32_router_gemm.py:180`), and outdtype is part of the key, so no M ever matches (M=1, 8, 32, 64 miss too in the log). vLLM does this on purpose to keep fp32 router logits. Using the tuned FlyDSL kernels means bf16 logits, which can change top-k routing of the target, for a few microseconds a layer. Not ported; it would need an accuracy run.
   The "not found tuned config" line is not per call: `get_GEMM_A16W16_config` is lru_cached (4096), one line per distinct M per process. "no grouped CSV config matched" is per Python call (logged outside the cache), but graph replays do not execute it.
d. aiter side note: `_compact_gemm_tiles` keys the fp8 wire as `dtypes.fp8`, which prints as `torch.uint8` in this build, so `MEGA_DISPATCH_WIRE=fp8` can never match a tuned row. fp4 (our default) is fine.
e. DP coordination per step. Correction to the dive report: there is no device all-reduce per forward in this config. Both collectives are CPU (gloo) over TCP:
   1. engine core `sync_dp_state` (core.py:3016-3030): float64 `[2 + 8 x row]`, every step because the prefill hold supplies `scheduler_state`, which bypasses `dp_sync_interval` (default 16, same as ATOM's interval);
   2. worker `sync_cudagraph_and_dp_padding` (v1/worker/gpu/dp_utils.py): int32 `[7 x 8]` (tokens, graph mode, uniform count, max query len, ubatch, reqs, skip-drafts), every step. ATOM gathers the equivalent metadata every step too.
   Both use vLLM's `cpu_all_reduce_` (recursive doubling, 3 rounds for 8 ranks). The only difference from ATOM in count is (1). Existing option: `HOLD=0` restores the 16-step interval but drops the hold. A safe reduction would be to keep (2) and piggyback the hold row on it, or send the hold row every k steps with `done/period/done_tokens` accumulated, but every rank must still feed the policy identical rows; that is a protocol change, so I did not write it. Cost per collective was not measured.

## 4. Files changed
- new `vllm/models/deepseek_v41/amd/gfx1250_draft.py`
- `vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py` (`_max_rows`, docstrings)
- `vllm/models/deepseek_v41/amd/rocm.py` (import line 36, class attribute line 504)
- `vllm/models/deepseek_v41/amd/dspark.py` (import, 6 lines in `DSparkDeepseekV4ForCausalLM.__init__`)
- `vllm/models/deepseek_v4/amd/mega_moe_gfx1250.py`, `vllm/models/deepseek_v4/amd/mega_moe.py` (one argument)
- tests: new `tests/models/deepseek_v41/amd/test_gfx1250_draft.py`, additions to `tests/models/deepseek_v4/amd/test_mega_moe_gfx1250.py`

## 5. Host tests (image, no GPU, full dep8 tree + these commits applied)
- test_gfx1250_draft.py: 17 passed
- test_mega_moe_gfx1250.py: 14 passed (11 existing + 3 new)
- whole tests/models/deepseek_v41/amd/: 258 passed, 1 skipped (the C=1 step tests included)
The registration test runs against the image's real aiter tables (lookups for 16 experts miss before, hit after; the 48-expert rows are unchanged). The Triton kernels and the class attribute on a real ROCm platform are not exercised by host tests.

## 6. GPU check (never run)
    /tmp/rb_port/draft/gpu_check.sh                 # GPU 0; GPUS=2 ./gpu_check.sh for another
    /tmp/rb_port/draft/gpu_check.sh "PARTS=A"       # or PARTS=B
It applies /tmp/rb_port/draft/gpu_check_tree.diff (dep8 tree + these commits) in the image and runs gpu_check.py; log in /tmp/rb_port/draft/out/gpu_check.log.
- Part A: `swa_decode_meta.launch` against the vLLM ops it replaces, draft block (5 rows a request) and target rows, 1-128 requests, with and without padded rows. Pass = `RESULT A PASS 34/34 batches identical` (integer equality), plus eager timings of both.
- Part B: `aiter.fused_moe` with 16 experts (5120 / 2304, MXFP4 weights, FP8 activations) at 40-8192 tokens, default tile against registered rows. Pass = `RESULT B PASS`, each line cos > 0.9999 and the two timings; the speedup column is the evidence for or against 2c.
- Last line `ALL PASS`.
As it has never run, a failure may be a bug in the script rather than in the port; the traceback is in the log. Part B covers only the unfused path. The MegaMoE draft path (2c with `aiter_mega_moe`) and 2d need a multi-rank arena and can only be judged by a server A/B.

## 7. Risks
- 2a/2b: integer metadata only; if Part A passes the attention inputs are identical, no accuracy re-measure needed. Unverified: that these Triton kernels compile on gfx1250, and that recording `update` in the draft FULL graph behaves there as on gfx950 (first failure would show at graph capture or as wrong draft acceptance; real acceptance is hidden by `rejection_sample_method=synthetic`, so check with SYNTHETIC=0 once).
- 2c: changes GEMM tile shapes, so summation order and last-bit bf16 values of the draft MoE may differ. Draft only: affects which tokens are proposed, not the verified output. With MegaMoE it also changes the draft's compact-plan tiles and the stage-1 plan variants compiled at startup; untested, treat as experimental for the MegaMoE run.
- 2d: no numeric change; up to 12.5% larger GEMM grids on bound-limited steps.
- No cache layout change anywhere.

## 8. C=1 (`--monokernel`) paths reachable with switches off
- `swa_decode_meta._max_rows()` runs in every SWA metadata build: on gfx1250 it now reads one environment variable before returning the same value as before.
- rocm.py class attribute: evaluated once at import, same value.
- dspark.py constructor: one environment read; the registration is not called.
- MegaMoE settings: two extra fields, default False; `recv_token_bound` gets `coarse=False`.
With `VLLM_DSV41_GFX1250_DRAFT_META=1` the C=1 fallback proposer (`DSparkSpeculator.propose` when the step kernel does not hand over drafts) would also take the recorded update; with `DECODE_META=1` the C=1 metadata builds would change. Leave both unset for C=1 runs.

## 9. Expected gain
Small against today's 80 ms step, more relevant as the kernels get faster:
- 2a: about 24 eager launches and host metadata work per draft step per rank; my estimate 0.3-1 ms a step, not measured.
- 2b: about 60-70 eager launches per pure-decode step per rank; estimate 0.5-1.5 ms, not measured.
- 2c: unknown until Part B; the default tile pads each expert's rows to 64 where tuned rows use 16 at small batches.
- 2d: 1.2 ms (measured, CPU) per Python-executed MoE step with a new bound, plus the log volume.

## 10. Integration notes
- rocm.py is likely edited by the mla/indexer ports too; my two hunks are the import at line 36 and the attribute at line 504.
- Patch 0002 is independent of 0001 in code (it reads the 2c variable by name).
- Suggested order: Part A, then enable 2a + 2b + 2d + `AITER_LOG_LEVEL=WARNING`; add 2c only if Part B shows a gain.
