# Port `linear`: MXFP8 dense linears on AITER's gfx1250 FlyDSL GEMMs

Status: ported behind `VLLM_DSV41_GFX1250_AITER_LINEAR=1` (default off). 27 host tests pass. Nothing was run on a GPU.

## What the switch does
On gfx1250, `RocmDotScaledMxfp8LinearKernel` makes a (16, 16)-preshuffled copy of each 32x32 block-scaled MXFP8 weight
that has AITER tuned rows, and the existing ops `rocm_mxfp8_block32_gemm` / `rocm_mxfp8_block32_gemm_quant` then run
`aiter.gemm_a8w8_blockscale_bpreshuffle(x, w_preshuffled, x_scale, w_scale[N/32, K/32], bf16, out=)` on it. This is
the entry ATOM calls (`atom/model_ops/linear.py:565,598`) and the code path vLLM already uses on gfx950; only the
`on_gfx950()` gate in the kernel's constructor kept gfx1250 off it.

Layers covered (TP1 shapes, all have gfx1250 / 256-CU rows in the image's table):
- `attn.fused_wqa_wkv` 1792x5120, `attn.wq_b` 32768x1280, `attn.wo_b` 5120x8192
- `ffn.shared_experts.gate_up_proj` 4608x5120, `.down_proj` 5120x2304
- `engram.wkv` 25600x6144, `attn.indexer.wq_b` (4096x1280 / 8192x1280 rows exist)
- the draft model's linears of the same kernel (`main_proj`, `context_wkv_proj`, its 3 layers), where rows exist

Not covered:
- `attn.wo_a`: on gfx1250 the attention output is bf16, so wo_a runs a bf16 einsum on a dequantized copy of the
  row-major weight (`rocm_inv_rope_einsum`), not an MXFP8 GEMM. The switch skips it and logs so. If the sparse-MLA
  port makes the attention output MXFP8 on gfx1250, wo_a can be added (AITER has batched rows for [8, 1024, 4096]).
- Any layer without tuned rows, N % 32 != 0 or K % 64 != 0, per-row (not 32x32) scales, or a non-bf16 output:
  Triton GEMM, one log line per shape.

## Findings (task 1 and 2)
- Selection: `init_mxfp8_linear_kernel` tries `AiterFlyDSLMxfp8LinearKernel`, `AiterTritonMxfp8LinearKernel`,
  `RocmDotScaledMxfp8LinearKernel`, `EmulationMxfp8LinearKernel` in order.
- `VLLM_ROCM_USE_AITER_LINEAR=1` would not move the MXFP8 linears on gfx1250 today. The FlyDSL kernel needs 1x32
  rows (gfx1250 has only 32x32 rows), the AITER Triton kernel needs a shape-specific config (gfx1250 ships only
  `DEFAULT.json`), so both decline and `RocmDotScaled` is chosen with its FlyDSL branch off because of `on_gfx950()`.
  Read from code and tables, not from a run.
- Why it is 0: no reason is written in the experimental folder. The upstream recipe says only "The image's
  DSv4.1-Flash recipe keeps dense linears off AITER on gfx1250"
  (`inferencex-e2e/.../dsv41flash/vllm/mi455x-fp4-mtp/agentic.yaml:57`); `serve.sh` inherited it from commit c6f216fb.
  It is not a `--monokernel` conflict. The flag also switches other things (`InputQuantFP8.use_aiter`, the `quant_fp8`
  custom op default, the MLA quant fusion pass), so my switch does not depend on it and `dep8_serve.sh` can keep 0.
- `--monokernel`: the step kernel reads `linear.weight` in place, row-major with [N/32, K/32] scales
  (`mono/gfx1250/weights.py: fp8_rows`). It checks `weight_is_preshuffled`, which nothing sets, so an in-place shuffle
  would go undetected. The switch therefore never shuffles in place and is ignored under `--monokernel` with a warning.
- The code comments "gemm_a8w8_blockscale_bpreshuffle currently disabled / no working gfx1250 path"
  (`deepseek_v4/amd/model.py:214`, `deepseek_v41/amd/rocm.py:905`) are about a different call: fp32 128-block scales
  with a column-major x_scale. I left those early returns alone.
- AITER 0.1.31.post1 entry points for gfx1250:
  - `gemm_a8w8_blockscale_bpreshuffle(XQ, WQ, x_scale, w_scale, dtype=bf16, out=None)`: x_scale e8m0 [M, K/32]
    row-major; w_scale [N/32, K/32] raw (32x32) or [N, K/32] n32k4-shuffled (1x32); WQ (16, 16)-preshuffled. Ends in
    `flydsl/batched_gemm_a8w8_gfx1250.run_bmm_a8w8_mxfp8_32_gfx1250(..., w_scale_32x32=True)`. bf16 output only.
  - `batched_gemm_a8w8_mxscale_bpreshuffle` (wo_a), `gemm_a8w8_mxfp8_bpreshuffle` (1x32 with shuffled w_scale),
    `gemm_a8w8_mxfp8` (asm). Not used by this port.
  - Tuned rows: `configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv`, gfx1250, cu_num 256,
    32x32, kernelId `bmm`, 47-78 M values per shape (1..16384). Untuned M inside a tuned shape uses AITER's heuristic.

## Files changed
- `vllm/model_executor/kernels/linear/mxfp8/rocm_native.py` (the only runtime file)
- `tests/models/deepseek_v41/amd/test_gfx1250_aiter_linear.py` (new)
Patch: `/tmp/rb_port/linear/patches/0001-gfx1250-MXFP8-linears-AITER-s-FlyDSL-GEMMs-behind-VL.patch`
(branch `port-linear`, commit a509bdf on dep8 9eb5443; checked with `git apply --include='vllm/*' -p1 --check`).
`rocm_native.py` is untouched by patches 0001-0028, so no ordering constraint.

## Host tests
    S=/opt/venv/lib/python3.14/site-packages/vllm; V=/tmp/rb_port/linear/vllm
    F=model_executor/kernels/linear/mxfp8/rocm_native.py; G=models/deepseek_v41/amd/mono/gfx1250
    docker run --rm --name rb_port_linear_t -v $V/vllm/$F:$S/$F:ro -v $V/vllm/$G:$S/$G:ro -v $V/tests:/t:ro \
      -e FLYDSL_GPU_ARCH=gfx1250 --cpus 8 --entrypoint bash rocm/vllm-dev:nightly_455_wip__torch__1216_b499 \
      -lc "cd /tmp && python3 -m pytest -q -p no:cacheprovider /t/models/deepseek_v41/amd/test_gfx1250_aiter_linear.py"
Result: 27 passed. They cover: switch off or any value other than "1" changes nothing; switch on keeps the weight
bit-identical and adds a separate copy that round-trips through the inverse shuffle; the step kernel's `fp8_rows`
still reads a switched layer; the four refusals; wo_a, untuned, misaligned and per-row-scale layers keep Triton; a
broken table keeps Triton; `apply_weights` passes the copy (and None for a non-bf16 output); the image's AITER table
has `bmm` rows for six of this model's shapes; and vLLM's `_aiter_gemm` call reaches AITER's gfx1250 32x32 runner with
the tuned kernel name (runner stubbed, CPU tensors).

## Not verified (everything on a GPU)
- That AITER's gfx1250 kernels compile and give correct results on this hardware at these shapes.
- Speed against the Triton GEMM at any M.
- Behaviour inside vLLM's CUDA graphs (the check replays one graph at M=32).
- That MI455X reports 256 CUs. Inferred: the baseline log hits tuned bf16 rows that exist only for cu_num 256.
- A server start with the switch on.

## GPU check
    /tmp/rb_port/linear/gpu_check.sh                              # all shapes, M=1,32,192,4096; needs one free GPU
    /tmp/rb_port/linear/gpu_check.sh "SHAPES=wq_b,wo_b M=32,192"  # subset
Log: `/tmp/rb_port/linear/out/gpu_check.log`. Expected a few minutes, mostly JIT. It runs the same random MXFP8
weight and activation through the kernel with the switch off (Triton) and on (AITER), compares both with an fp32
reference, times both, and replays the AITER path from a CUDA graph.
Pass looks like:
- `switch refusal: None`
- per shape `routed_to_aiter=True (fallback: None) weight_kept_row_major=True switch_off_is_triton=True`
- per (shape, M) a line ending `| PASS` (AITER cos >= 0.9999 and err <= 0.02 against the reference, pre-quantized and
  raw input), with `us aiter=.. triton=.. x<speedup>`
- last line `RESULT: PASS (29/29)` for the full run
`routed_to_aiter=False` with a fallback reason means the tuned lookup missed on the real device (check `cu_num` in the
first line). An `ERROR` line carries AITER's exception.

## Risks
- Numerics change for the covered layers (different kernel, different accumulation order and split-K), so accuracy
  must be re-measured with the switch on. No cache layout change.
- Memory: the copies cost about 6 GiB per GPU (about 128 MB per target layer x 40, plus engram, indexer and draft),
  counted as model memory at load, so the KV cache shrinks by that much. In-place shuffling would avoid it but is
  unsafe today because wo_a's einsum, the step kernel and MegaMoE's shared-expert load read `weight` row-major.
- At M <= 8 with a raw activation the Triton path fuses quantize + GEMM in one launch; with the switch on it is two
  (quantize, then AITER). Could be slower at very small batches; the check's `raw:` timings at M=1 show it.
- C=1 code paths reachable: `RocmDotScaledMxfp8LinearKernel.__init__`, `process_weights_after_loading` and
  `apply_weights` run for TP4/TP8 `--monokernel` too. With the switch off they add one environment read and a getattr
  wrapper and take the same branches. With the switch on under `--monokernel` it is ignored with a warning.

## Expected gain
Unknown until the check runs; likely small for decode. AITER's tuner times in the table are 4-7 us per GEMM at
M <= 32 and 5-12 us at M=192. With about 200 covered GEMMs per target step that is roughly 1-2 ms of AITER time against
a 79 ms step, so even if Triton is several times slower the saving is a few ms per step. Prefill-sized M may gain more
(compute-bound 256x256 tiles). The check's speedup column is the number to decide on.

## For the integrator
- Enable with `-e VLLM_DSV41_GFX1250_AITER_LINEAR=1`; needs `VLLM_ROCM_USE_AITER=1` (already set) and a bf16 model.
- Startup log to look for: `VLLM_DSV41_GFX1250_AITER_LINEAR=1: 32x32 block-scaled MXFP8 linears ...` then one
  `MXFP8 32x32 block-scaled linear [N, K] on gfx1250: AITER FlyDSL GEMM` (or `Triton GEMM (<reason>)`) per shape.
- Interaction with the mHC port: if it produces MXFP8 seam output as a `QuantizedActivation`, these layers take it
  as is (same row-major [M, K/32] scales).
