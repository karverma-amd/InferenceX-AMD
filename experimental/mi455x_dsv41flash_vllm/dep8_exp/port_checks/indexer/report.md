# Indexer port (gfx1250, DeepSeek-V4.1-Flash): report

## Outcome

aiter's gfx1250 MXFP4 scorer cannot read our indexer K cache, so it is not used. Instead the port adds two
vLLM-side changes on the cache exactly as patches 0022/0023 define it, each behind a switch that is off by default:

- `VLLM_DSV41_GFX1250_INDEXER_NATIVE=1`: decode rows of the layers that score the whole context (2, 8, 14, 20) run
  a new Triton kernel that scores the packed MXFP4 keys directly (`tl.dot_scaled`, which Triton lowers on gfx1250 to
  `v_wmma_scale_f32_16x16x128_f8f6f4`), loads a key tile once for a request's 6 decode rows, and writes `-inf` only
  past each row's length instead of over the whole `[rows, max_model_len / ratio]` buffer.
- `VLLM_DSV41_GFX1250_INDEXER_CANDIDATES=1`: the candidate consumers (layers 24, 28, 32, 36) score only their row's
  candidate keys (2048 blocks x 8 = 16,384 a row) instead of the whole context masked afterwards. Decode rows always;
  prefill chunks whose context has at least `VLLM_DSV41_GFX1250_INDEXER_CANDIDATES_PREFILL_MIN_KEYS` keys (default
  65536, not tuned).

I ran nothing on a GPU. The `dep8` branch already holds a snapshot of this port: commit `abe4315`, made by the
integrator, whose message says the GPU check passed at rows 1 and 32, contexts 4,096 and 65,536 tokens, and prefill
256 rows, with identical top-512 sets. I have not seen that output: my later dry runs overwrote
`out/gpu_check_last.log` (dry runs now write `gpu_check_dry.log`). That message does not cover rows 256 or the
524,288-token context.

## Why not aiter's scorer (task items 1 and 2)

- The only MXFP4 scorer aiter 0.1.31.post1 has for gfx1250 is OPUS `aiter.ops.opus.pa_mqa_logits_mxfp4.mqa_logits_mxfp4`
  (JIT module `module_pa_mqa_logits_mxfp4_opus`, sources in the image under
  `aiter_meta/csrc/kernels/opus_mqa_logits/pa_mqa_logits_mxfp4/`, no prebuilt `.so`). The Triton/Gluon paged kernel
  that vLLM's gfx950 `indexer_sparse_logits` path calls asserts `gfx950 only`; the FlyDSL `pa_mqa_logits_fp4*` kernels
  are gfx950; the FlyDSL gfx1250 paged scorer is FP8 over a preshuffled FP8 cache.
- OPUS on gfx1250 needs three things our cache does not have:
  1. Values and scales as two separate contiguous planes, both addressed by one row index. Our cache is a strided
     slice of the group's block with a block's values followed by its scales. One block table cannot address both.
  2. Block-table entries of whole 64-key tiles (full layers), or 8-key pages (candidate layers). With
     `--block-size 64` the ratio-2 layers have 32-key blocks, which no gfx1250 instance reads. ATOM and the MI355X
     recipe use 128-token pages for this reason.
  3. MXFP4 queries and bf16 weights (we use FP8 queries with fp32 weights).
- A second layout is feasible in principle but I did not implement it: it needs block size 128, the index keys in
  planes of their own outside the shared block (or a shadow copy written by every writer of the cache), the MXFP4
  query quantizer, and OPUS schedules. It would be incompatible with `--monokernel` and would change which tokens are
  selected. I could not complete or verify that without a GPU.
- The two earlier statements do not conflict: aiter does have a gfx1250 MXFP4 scorer, but not one that reads vLLM's
  paged cache.
- Top-k is unchanged (`torch.ops._C.top_k_per_row_decode`). aiter's radix top-k tuning in 0.1.31 is aimed at gfx950
  and I did not switch to it; `AITER_TOPK=1` in the GPU check times it on the same logits for a later decision.

## What the regular path costs, and what the port removes

- Today all 8 index layers score every key of the context for every decode row, each of a request's 6 rows
  separately. At a 300k-token context that is 3 x 150k + 5 x 300k = 1.95M keys per row per step, plus 26 MB of
  `-inf` fill per row per step.
- With both switches: 3 x 150k + 300k + 4 x 16,384 = about 815k keys per row (2.4x fewer), no full-width fill, and
  the four dense layers load each key tile once per 6 rows.
- Compile-time instruction counts for gfx1250 (host build, not a measurement): the regular kernel's loop body is
  2,756 instructions per 64-key tile per row (34 byte loads a lane, FP4 to bf16 conversion, 16 bf16 WMMAs); the new
  one is 198 (two 16-byte loads, 2 scaled WMMAs).
- Prefill: the four consumer layers are 4 of 6.5 context-units of index scoring, so about 61% of key-rows go away for
  contexts above the threshold.
- Expected effect: the indexer is the one component that grows with rows x context, and `t_dec` grows about 3.3 ms
  per sequence, so a large cut in decode step time is plausible. The size is unmeasured.

## Files changed (4)

- `vllm/v1/attention/ops/rocm_gfx1250_mxfp4_indexer.py` (new): the switches, three Triton kernels (dense, candidate,
  remap), startup checks, `decode_rows`, `prefill_candidates`, `prefill_candidate_chunk`.
- `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py`: one import and two hooks in `rocm_aiter_sparse_attn_indexer`
  (before the prefill branch, and at the top of the prefill chunk loop).
- `vllm/models/deepseek_v41/amd/rocm.py`: one import, `check_cache` in `_indexer_cls`, `check_config` in
  `DeepseekV41RocmNaturalMxfp4Indexer.__init__`.
- `tests/models/deepseek_v41/amd/test_gfx1250_mxfp4_indexer.py` (new).

Worktree `/tmp/rb_port/indexer/vllm`, branch `port-indexer`, commit `676018a` (rbrugaro-amd).

## Integration

- `dep8` HEAD (`abe4315`) already contains this port. The hooks there are line-for-line mine, and the module differs
  from the final only by one comment and one line wrap.
- `/tmp/rb_port/indexer/patches/over_dep8_abe4315.diff` brings `dep8` HEAD to the final state (module cosmetics and
  the final tests). I checked that it applies with `git apply` on `dep8` HEAD and reproduces my files.
- `/tmp/rb_port/indexer/patches/0001-gfx1250-indexer-...patch` is the whole port against the original base
  `9eb5443`. It does not apply on today's `dep8` because the same content is already there.
- `rocm.py` and `rocm_aiter_mla_sparse.py` are also touched by the MLA port; that merge is already done in `dep8`.

## Host tests

`tests/models/deepseek_v41/amd/test_gfx1250_mxfp4_indexer.py`: 37 passed, 1 skipped when run alone in the image
without a GPU. The whole `tests/models/deepseek_v41/amd/` folder: 278 passed, 2 skipped.

    /tmp/rb_port/indexer/scratch/pytest.sh        # copies the worktree's vllm python over the image's, no GPU

- The kernels run in Triton's CPU interpreter against a hand decode of the cache: block sizes 16/32/64/128 keys,
  groups of 1/3/6 rows, groups that straddle two requests, garbage block-table entries, any block stride, the
  candidate kernel, the remap, the decode and prefill selection logic, the fallbacks and the startup refusals.
- A subprocess builds all three kernels for gfx1250 and asserts the scorers are the scaled WMMA with no FP4 to bf16
  conversion and no byte-wise key loads.
- When another test module imports Triton first, the in-process tests skip and one wrapper test reruns the file in a
  fresh process, so they are not silently lost in a shared session.

Writing tests against the real metadata builder caught two bugs that would have made the port silently fall back:
decode lengths are `[rows, 1]`, and `local_cu_seq_lens` is always set. Both are fixed and are in `abe4315`.

## GPU check

    cd /tmp/rb_port/indexer && ./gpu_check.sh                       # GPU 0, rows 1,32,256 x ctx 4096,65536,524288, prefill
    GPU=2 ./gpu_check.sh "ROWS=256 CTX=524288"                      # the sizes the integrator's message does not list
    ./gpu_check.sh "AITER_TOPK=1"                                   # also times aiter's top-k
    ./gpu_check.sh "DRY=1"                                          # no GPU, interpreter, tiny shapes (script check only)

- One GPU, no server. The largest case needs about 4 GB.
- Pass: every check line starts with `PASS` and the last line is `ALL PASS` (exit code 0). Output is also written to
  `out/gpu_check_last.log`.
- Per (rows, context) it checks three layer kinds (`full/2`, `full/1+src`, `consumer`) plus `prefill`: logits against
  the regular path and against a float64 reference, the `-inf` tail, the candidate blocks, and the top-512 sets.
- `TIME` lines give regular vs new, for the scorer alone and for the whole layer, and the dense kernel with and
  without row sharing. The prefill `TIME` lines at 65,536 and 524,288 tokens show where
  `..._PREFILL_MIN_KEYS` should sit.
- Tolerances: logits within 1e-4 relative; top-512 overlap at least 0.99 per row and 0.999 on average; any index only
  one path selects must score within 1e-4 relative of the k-th score. Exact equality of the sets is expected on
  almost every row; a swap can only happen between two scores closer than fp32 rounding.

## Correctness and accuracy

- The query format does not change (FP8, scale folded into the weights), and the keys are the cache's own bytes. A
  logit is the same sum as the regular path's in a different fp32 order: about 1e-7 relative in the interpreter. The
  selected tokens can differ only at near-ties at the top-k boundary.
- The cache layout does not change.
- I see no reason to re-measure accuracy for the number format. A recall or GSM8K run with the switches on is still
  worthwhile as an end-to-end check of the integration.
- Residual risks:
  - `-inf` is now written only through the tile past the group's longest row. The readers I found (top-k decode,
    candidate selection, the strided mask) stop at the row's length; a reader that looks further would see stale
    values.
  - A consumer row with fewer than 512 candidate keys but a longer context would get `-1` padding where the regular
    path returns masked positions. The candidate source does not produce such rows.
  - The prefill path relies on `cu_seqlen_ks` being the request's offset. The host tests use the builder's layout,
    and the integrator's message reports the prefill check passing.

## For the integrator

- With the switches off nothing new runs: the hook is one false module flag, `check_cache` and `check_config` return
  immediately, and the regular kernels are untouched. No C=1 path is reached.
- With the switches on under `--monokernel`, the steps the step kernel does not serve would use the new scorers on
  the same cache. That is not refused and not tested.
- Startup refuses the switches without the natural MXFP4 cache, with decode or prefill context parallelism, or with
  shapes the kernels cannot cut. Decode rows that are not flattened one row per block-table row, and ShardQ prefill
  chunks, fall back to the regular path with one log line.
- The new kernels compile at first use (dense for 32- and 64-key blocks, candidate for decode and for prefill, remap).
  They are not in vLLM's JIT warmup, so expect a one-time stall per kernel per rank early in a run.
- For the next run set both switches to 1. `PREFILL_MIN_KEYS=65536` is a guess: below it prefill consumers keep the
  regular path, because aiter's FP8 kernel shares the gathered keys across rows and may win at short contexts.
