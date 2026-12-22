# mhc: fused mHC seam + RMSNorm on gfx1250 — port report

## Result
Feasible and ported, default off. Nothing has run on a GPU.

Switches (read on gfx1250 only):
- `VLLM_DSV41_GFX1250_MHC_FUSED=1` — every delayed mHC seam (post-mix of the finished sublayer, gates + Sinkhorn,
  collapse with the carried pre-mix, RMSNorm) is one AITER Mega-MHC launch, bf16 layer input. Exactly "1" enables.
- `VLLM_DSV41_GFX1250_MHC_FUSED_MXFP8=1` (needs the first; alone on gfx1250 it refuses startup) — the same launch
  also writes the layer input as MXFP8 where the first GEMM reads row-major scales: attention `fused_wqa_wkv`
  always (RocmDotScaledMxfp8LinearKernel, the kernel our run uses), FFN shared expert `gate_up_proj` only under
  `--moe-backend aiter_mega_moe` (existing gfx950 condition, kept).

## What I established (task 1)
- gfx950 calls, per seam: `rocm_aiter_ops.mhc_mega_post_pre_delayed_rms_norm[_mxfp8]` -> `_mega_mhc_seam` ->
  `aiter.ops.mega_mhc.mega_mhc(residual[T,4,H] bf16, fn_packed int32 (from mega_mhc_shuffle_fn), hc_scale[3],
  hc_base[24], eps x3, post_mult, sinkhorn, pre_mix[T,4] f32, sublayer_out/post_layer_mix/comb_res_mix/residual_out,
  norm_weight bf16, norm_eps, w_preshuffle_bf16=True, out_dtype="bf16"|"mxfp8", scale_row_major=(mxfp8))`.
- The SAME function serves gfx1250 in our image's aiter 0.1.31.post1 (checked in the image, no GPU): signature has
  all of those parameters; `_STREAM_HIDDEN_SIZES=(5120, 7168)`; `_prepare_scratch` accepts gfx950/gfx942/gfx1250 and
  picks `gfx1250_split{32,10,8,5,4,3,2}` / `gfx1250_large` (csrc/kernels/mega_mhc_gfx1250.cu); on gfx1250 B0+ with
  256 CUs, no CU mask, H=5120, Sinkhorn 20 it runs the asm kernels `aiter_meta/hsa/gfx1250/mega_mhc/*.co`
  (36 blobs: tiles ns16/ns32/ps x bf16/mxfp8/mxfp8m32k4 x post x identity-pre) unless `AITER_MEGA_MHC_ASM=0`.
  mxfp8 with `scale_row_major=True` writes (T, H/32) uint8 row-major scales on gfx1250, the gfx950 layout.
- No prebuilt .so in the image (aiter/jit holds only core.py): JIT at first use. I built both modules in the image
  for gfx1250 without a GPU: `module_mega_mhc_stream_h5120` 134 s on 8 CPUs, `module_mega_mhc_asm` 2 s; the pybind
  entry `mega_mhc_bf16(...)` has the 31 arguments the Python wrapper passes.
- ATOM (atom/model_ops/deepseek_v41/mhc_pre_delayed.py, `_HIP_ARCHS=("gfx950","gfx1250")`) makes the same call:
  packed fn, `w_preshuffle_bf16=True`, `out_dtype="mxfp8"` with `scale_row_major=True` for fuse_quant.
- vLLM gates: `layers/mhc.py` (`on_gfx950()`), `_aiter_ops.is_mega_mhc_available` (cdna == 4), and through them
  `deepseek_v41/amd/model.py` (`fuse_seam_norm`, `use_mega_mhc`) and `deepseek_v41/amd/mhc.py`
  (`mhc_pre_delayed_mxfp8`). The side-stream overlap (`supports_mhc_overlap`, cdna == 4) and akr_mhc stay off.

## Files changed (one commit, branch port-mhc, patch in /tmp/rb_port/mhc/patches/0001-*.patch)
- vllm/model_executor/layers/mhc.py — `GFX1250_MHC_FUSED` (env read); fused-seam flag = gfx950 or that.
- vllm/models/deepseek_v41/amd/mhc.py — `gfx1250_mhc_fused[_refusal|_mxfp8]`, `gfx1250_mega_mhc_scratch`.
- vllm/models/deepseek_v41/amd/model.py — DeepseekV4DecoderLayer: `__init__` (use_mega_mhc), 
  `process_weights_after_loading` (MXFP8 gating, log line, load-time scratch/build), `forward` and `write_kv`
  (per-stream scratch guard).
- tests/models/deepseek_v41/amd/test_mhc_fused_gfx1250.py (new).
`vllm/_aiter_ops.py` is NOT touched (`is_mega_mhc_available()` still False on gfx1250; the layer ORs the switch in).

Behaviour with the switch: refusal at startup (ValueError) for hc_mult != 4, hidden % 256, non-bf16 model,
microbatching, or an aiter without `scale_row_major`; RuntimeError at load if Mega-MHC does not build/run. One log
line: "mhc_seam on gfx1250: AITER Mega-MHC ... MXFP8 layer input: attention X, FFN Y". Layer 0's attention seam
keeps today's path (TileLang + attn_norm), as on gfx950.
Scratch: aiter keeps one scratch per (device, stream) and raises if it must grow under graph capture. The port
allocates it once per stream (128 and max(2048, max capture size) tokens) at load and in the eager warm-up forward
that vLLM runs on the capture stream before capturing; a host test checks against the image's aiter that those two
sizes cover every count up to 2048.

## Host tests
`/tmp/rb_port/mhc/run_host_tests.sh` -> 33 passed (switch parsing per arch, refusals, scratch once per stream / not
under capture / build failure, dispatch to the Mega-MHC wrappers with the right arguments, MXFP8 attach, layer load
step with/without switches, aiter signature and gfx1250 variant selection). Neighbouring suites
(tests/models/deepseek_v41/amd + deepseek_v4/amd/test_mega_moe_gfx1250.py): 285 passed, 1 skipped.

## NOT verified (everything GPU)
That the gfx1250 Mega-MHC kernels (asm or HIP) run and are correct on this hardware/ASIC revision; that the MXFP8
output is bit-identical to vLLM's `mxfp8_e4m3_quantize`; graph capture/replay; any speed number; a served request.

## GPU check
    /tmp/rb_port/mhc/gpu_check.sh            # one free GPU (GPU=0 default; GPU=n to pick); no server, no patches needed
Two passes (asm kernels = aiter default, then AITER_MEGA_MHC_ASM=0 = HIP kernels), T = 1,6,32,256,1024,1536,4096,
seams with and without a post block. First pass JIT-builds aiter modules into /tmp/rb_port/mhc/jit (several minutes).
Pass = every `T=...` and `graph ...` line says PASS and each pass ends `done: ALL PASS`; the script prints
`exit 0`. Per line: layer_input cosine >= 0.9999 and rel err <= 2e-2 against the existing chain (with both paths'
error against an fp32 reference alongside), residual cosine, gate error, MXFP8 layout + `bitexact_vs_vllm_quant`
(informational: 0 is not a failure if the dequantized error is no worse than vLLM's quantizer), `kernel=` shows
asm tile or HIP variant. `time` lines: us per seam for existing / fused / fused+mxfp8 (x ~80 seams per step).
`graph` lines: the fused seam captured in a CUDA graph and replayed on new inputs must equal eager exactly.

## Risks / accuracy
- Numerics change: the fused kernel does not round the collapsed stream to bf16 before the RMSNorm (and the asm
  kernels read the bf16-rounded residual for the collapse), so layer inputs differ from today's in the last bf16
  bit. Not a cache-layout change (KV cache untouched). Accuracy must be re-measured with the switch on.
- C=1 (`--monokernel`, patches 0001-0026): with the switch off no path changes. With it on, the gfx1250 step
  kernel itself is untouched, but prefill and every step it does not take go through the fused seam — the C=1
  results were not measured that way; do not combine without re-measuring.
- Startup: +~2-3 min per container start for the JIT build (aiter/jit inside the container is not persistent;
  ranks on a host serialize on aiter's file lock). Check any startup timeout.
- asm kernels need gfx1250 B0+, 256 CUs, no HSA_CU_MASK/ROC_GLOBAL_CU_MASK; otherwise aiter uses its HIP gfx1250
  kernels. If the asm pass of gpu_check fails and the HIP pass is fine, serve with AITER_MEGA_MHC_ASM=0.
- Scratch is shared by all seams on a stream: calls must be serial there (they are: no mHC on the aux streams).

## Expected gain
Not measured. Per seam today: module_mhc projection + big-fuse gates + Triton pre-mix collapse + RMSNorm (+ a
separate MXFP8 quant launch at larger M) -> one launch; ~80 seams per target step plus the draft layers. The `time`
lines of gpu_check give the per-seam saving to multiply out before spending a run on it.

## For the integrator
- Apply order: after 0028; touches only the three vllm files above. Likely conflict only if another port edits
  DeepseekV4DecoderLayer's `process_weights_after_loading`/`__init__` around `use_mega_mhc`.
- If the MXFP8 GEMM port moves `fused_wqa_wkv` to aiter's gfx1250 FlyDSL kernel: this seam hands over ROW-MAJOR
  scales (scale_row_major=True), not the gfx1250 m32k4 layout. `takes_rocm_mxfp8_input` must be False for a kernel
  that cannot read that, or leave VLLM_DSV41_GFX1250_MHC_FUSED_MXFP8 off.
- Suggested first run: VLLM_DSV41_GFX1250_MHC_FUSED=1 only, after gpu_check passes; add _MXFP8 once
  `bitexact_vs_vllm_quant=1` (or the dequant error is acceptable).
