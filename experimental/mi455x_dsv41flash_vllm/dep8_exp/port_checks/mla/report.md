# port-mla: sparse MLA attention on gfx1250 (decode and prefill)

Branch `port-mla` in the worktree `/tmp/rb_port/mla/vllm`, rebased on the current `dep8` (30eaf86, which already
holds the linear and mHC ports). Patches: `/tmp/rb_port/mla/patches/0001-*.patch`, `0002-*.patch`.
Nothing ran on a GPU. Host tests: 34 passed.

## 1. Inventory (what is established, by reading code and the image, no GPU)

Our image's aiter (0.1.31.post1) on gfx1250:

| aiter entry | gfx1250? | KV it reads | Q | Notes |
|---|---|---|---|---|
| `aiter.ops.triton.attention.sparse_mla.sparse_mla_fwd` (what vLLM's gfx950 path calls, decode and prefill, in place) | No: `SUPPORTED_ARCHS = ("gfx942","gfx950")`, packed caches `PACKED_ARCHS = ("gfx950",)` | 584 B V4 record `[nb, block, 584]` in place (or flat fp8 with per-tensor scale = `fp8_e4m3`) | bf16 (fp8 with `fp8_e4m3`) | has the inverse-RoPE + MXFP8 output epilogue |
| `aiter.ops.sparse_mla.sparse_mla_fp8_fwd` (HIP) | No: raises unless gfx950 | flat fp8 `[slots, 512]`, scalar scale | bf16/fp8 | H fixed 64 |
| `aiter.ops.triton.attention.pa_decode_sparse` (Gluon) | Yes, fp8 path | a 640 B "aligned" record (448 e4m3, 14 scale bytes, pad, 64 bf16 RoPE) that this vLLM tree does not have; not the 584 B one ("the two fp8 records are NOT interchangeable") | packed fp8 + bf16 `q_rope` | no inverse-RoPE epilogue; carries Triton 3.8 miscompile workarounds at BLOCK_H 16 |
| `aiter.ops.triton.attention.pa_prefill_sparse` (Gluon) | Yes | flat bf16 pools, two sources | bf16 | attention only (needs gathered keys) |
| `pa_sparse_prefill_opus` / `mla_sparse_prefill` -> `opus_mla_v4_prefill_a16w16_gfx1250` | Yes, prebuilt `.co` in `aiter_meta/hsa/gfx1250/mla_opus/` | flat bf16 pools | bf16 | D=512; H 16/32/64-wide tiles; split-K fit table for gfx1250 |
| `mla_sparse_prefill_v4` -> `opus_mla_v4_prefill_a8w8_gfx1250` | Yes, prebuilt | NoPE `[rows,512]` fp8 with scales in the row + bf16 RoPE plane (= the 640 B record) | fp8 NoPE + bf16 RoPE | |
| `mla_sparse_prefill_v41` -> `opus_mla_v41_prefill_a8w8_gfx1250` (what ATOM calls, decode and prefill) | Yes, prebuilt (`opus_mla_v41_prefill_a8w8_16mx1_16nx4.co` H<=32, `..._16mx4_64nx1.co` above) | data `[rows,512]` e4m3 + scale `[rows,16]` E8M0, row strides in bytes ("row_strided": data 16-byte, scales 4-byte aligned) | e4m3 `[T,H,512]` + E8M0 `[T,H,16]` | two CSR sources, no index masking, bf16 out without inverse RoPE; split counts 2/4/8/16 folded in the launch |
| `fused_norm_rope_attn_rope_cast` (fully fused) | No (gfx950 only, as the report says) | | | |

- `module_mla_prefill_opus` (the host launcher of the OPUS kernels) is not prebuilt in our image; I built it there
  without a GPU: 2.7 s (`/tmp/rb_port/mla/build_probe/out.log`). The device code is the prebuilt `.co`.
- No gfx1250 kernel of this aiter reads the existing 584 B record. So preference (a) exists only for prefill
  *attention over gathered bf16 keys*; (b) does not exist (gfx950's kernel is arch-gated and the gfx1250 Gluon one
  wants a 640 B record this vLLM cannot write); (c) is what ATOM does.
- vLLM already has the MXFP8 record ATOM's kernel needs: the V4.1 record (`kv_mxfp8`, 528 B = 512 e4m3 incl. RoPE
  dims + 16 UE8M0), written for the NVIDIA kernels by shared code: the C++ fused insert
  (`fused_deepseek_v4_*_insert(..., kv_mxfp8)`; the image's `_C_stable_libtorch` has the 528-byte branch, seen in
  its strings), the Triton compressed insert (`_rope_quant_insert_mxfp8_kernel`) and gather. ATOM's planes are these
  bytes as two arrays; aiter's launcher takes strided rows, so the record can be read in place.
- Two findings about today's gfx1250 path that the report did not have:
  - Decode does not run a split-K kernel at all: `_rocm_sparse_attn_decode_ragged_triton` sends every arch but
    gfx942/gfx950 to `_sparse_attn_decode_ragged_kernel` ("fallback path for un-tuned architectures"): grid
    rows x 4 head blocks, each workgroup walks all 640 keys 16 at a time. That kernel has no epilogue, which is the
    whole reason for `fuse_inv_rope = not on_gfx1250()` (nothing is missing in aiter); and its output goes through
    `output.copy_()` (`direct_out` is gfx950-only).
  - Prefill gathers, for every layer with compressed keys, the request's whole compressed context to bf16
    (`seq_len / ratio` rows, 1 KB each), although layers 2-19 and 20-39 share 4 caches. That cost grows with the
    context length, not with the chunk.
- wo_a on gfx1250 is a bf16 einsum on the bf16 attention output (`_alloc_attn_out` is gfx950-only), so an MXFP8
  attention output has no consumer there today; I left it alone (it belongs with the linear port).

## 2. What I ported (three switches, all off by default)

Patch 0001 (no cache format change):
- `VLLM_DSV41_GFX1250_MLA_SPLITK=1`: decode on vLLM's split-K partial + reduce kernels (what gfx942 runs) instead of
  the single-pass kernel; the reduce applies the inverse RoPE and writes the caller's buffer. Two launches fewer a
  decode layer (inverse RoPE, copy) and the device is filled at low row counts.
- `VLLM_DSV41_GFX1250_MLA_PREFILL_OPUS=1` (`..._MIN_ROWS`, default 1024): prefill attention over the gathered bf16
  keys on aiter OPUS a16w16 (the gfx950 code path, its arch gate opened). The gather stays.

Patch 0002 (cache format change):
- `VLLM_DSV41_GFX1250_MLA_AITER=1`: V4.1 MXFP8 records (528 B) in the sliding-window and compressed caches, and
  aiter `mla_sparse_prefill_v41` (OPUS a8w8 gfx1250, ATOM's kernel) for decode and prefill, reading both caches in
  place through strided plane views; MXFP8 queries from a new Triton kernel; no prefill gather. It reuses the
  gfx950 aiter plumbing (`_use_aiter_sparse_mla`: ragged SWA and top-k lists, `_forward_prefill_aiter`). When set it
  takes over decode and prefill, so the two switches of patch 0001 then have no effect.
  `VLLM_DSV41_GFX1250_MLA_AITER_CHECK=1` adds a host check (syncs) that no row id is out of range.
- Refused at startup (ValueError): `--monokernel`, `--kv-cache-dtype` other than fp8 (fp8_e4m3, nvfp4_ds_mla),
  PCP/DCP, a KV connector that may load foreign KV, heads per rank not a multiple of 16 (TP8), aiter without the op.

Files changed:
- `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py` (the two switches of 0001)
- `vllm/models/deepseek_v41/amd/rocm.py` (0001: `fuse_inv_rope`; 0002: the OPUS dispatch in the builder, the layer
  init, `forward_mqa`, `_forward_decode`, `_aiter_sparse_mla`)
- `vllm/models/deepseek_v41/attention.py` (0002: `_use_v41_mxfp8_kv_record()` asks the switch on ROCm)
- `vllm/models/deepseek_v41/amd/gfx1250_mla.py` (new, 0002)
- tests: `tests/models/deepseek_v41/amd/test_gfx1250_mla.py`, `test_gfx1250_mla_switches.py`,
  `test_gfx1250_mla_compile.py`, `gfx1250_mla_compile.py`

C=1 code paths the change can reach with the switches off (each evaluates to what it did): the gate
`_can_use_aiter_sparse_prefill_opus` (restructured, same result), `direct_out` and the fallback gate in the decode
driver, `fuse_inv_rope` in `_forward_decode`, `end` in `forward_mqa`, the builder's and layer's
`_use_aiter_sparse_mla`, and `_use_v41_mxfp8_kv_record()` (on ROCm it now imports `gfx1250_mla` and returns False as
before). These are the non-step-kernel paths of a `--monokernel` run (prefill, fallback steps).

## 3. Host tests

    V=/tmp/rb_port/mla/vllm
    docker run --rm --name rb_port_mla_t -v $V:/v:ro -e FLYDSL_GPU_ARCH=gfx1250 --cpus 16 --entrypoint bash \
      rocm/vllm-dev:nightly_455_wip__torch__1216_b499 -lc "S=/opt/venv/lib/python3.14/site-packages/vllm; \
      cp -r /v/vllm/. \$S/ && cd /tmp && python3 -m pytest -q -p no:cacheprovider \
      /v/tests/models/deepseek_v41/amd/test_gfx1250_mla.py /v/tests/models/deepseek_v41/amd/test_gfx1250_mla_switches.py \
      /v/tests/models/deepseek_v41/amd/test_gfx1250_mla_compile.py"

Result: 34 passed (28 + 5 + 1). (The worktree's python files are copied over the image's because the tests need the
dep8 patches; mounting single files over the unpatched image does not import.) The whole
`tests/models/deepseek_v41/amd/` directory plus the MegaMoE test passed with my changes before the rebase (282
passed, 1 skipped).
- The compile test builds 11 Triton kernels for the gfx1250 target without a GPU (a fake Triton driver reporting
  gfx1250): the split-K partial and reduce kernels at this model's shapes with and without the fused inverse RoPE, my
  two kernels, and vLLM's three V4.1-record kernels that gfx1250 has never run. It proves they compile, not that
  they are right.
- The call into aiter is tested against a host re-implementation of the launcher's argument checks (transcribed from
  the image's `opus_mla_prefill_fwd.cu`) and of the attention, over a cache laid out as interleaved pages.
- `amd/rocm.py` cannot be imported without a GPU; I imported it once with a faked gfx1250 device (imports clean),
  but its edited methods are not executed by any host test.

## 4. Not verified (everything GPU)

- That the OPUS v41 `.co` of aiter 0.1.31.post1 runs correctly on this hardware, with strided rows, at H=64.
- That the split-K kernels are correct and faster on gfx1250 (they are gfx942/gfx950-tuned Triton).
- That OPUS a16w16 beats the Triton prefill kernel on gfx1250 (the 1024-row gate is gfx950's).
- The V4.1 writers on gfx1250 (C++ insert with `kv_mxfp8`, Triton compressed insert).
- The serving wiring of patch 0002 end to end: startup with the 528 B record, KV cache layout, CUDA graph capture
  with the ctypes launch, DSpark draft steps, mixed prefill/decode steps. The GPU check is kernel-level only.
- Any speed number. I have no timing of any kernel.

## 5. GPU check

    /tmp/rb_port/mla/gpu_check.sh                 # GPU 0, about 2-4 minutes, no server needed
    GPU=2 /tmp/rb_port/mla/gpu_check.sh "ROWS=1,32,256 PREFILL=8192 REPS=10"

It needs one idle MI455X. It copies the worktree's vLLM python over the image's inside the container and runs
`/tmp/rb_port/mla/gpu_check.py`; the full log is `/tmp/rb_port/mla/out/gpu_check.log`. The script has never run, so a
harness mistake is possible: it shows as `CHECK <section>: raised FAIL` with a traceback in the log.

Pass means the last line is `RESULT: PASS`. The CHECK lines (cosine, max abs error, relative error, threshold):
- decode at 1, 32, 256 rows and a ragged 32-row batch: A (today) and B (split-K) each against a torch reference and
  against each other, B with the fused inverse RoPE against rotate(A); C (OPUS v41) against a torch reference built
  from the same MXFP8 Q and records (tight: cos >= 0.9999, rel <= 0.02) and against A (loose, cos >= 0.98, two
  quantizations of the same rows).
- prefill, 8192 tokens: D (today) vs reference, E (OPUS a16w16) vs D and reference, F (OPUS v41 in place) vs its
  reference and vs D.
- writers: V4.1 record vs V4 record of the same rows, for the C++ sliding-window insert and the Triton compressed
  insert; my two Triton kernels against their torch references.
TIME lines give ms per call for A/B/C (decode, including the separate inverse RoPE where a path needs one), the
gather, D/E/F (prefill), and the ratios. The gather in the check covers 98,304 records; in serving it is the
request's context, so scale it.

## 6. Risks

- Numerics. `MLA_AITER`: MXFP8 queries instead of bf16, keys with a scale per 32 dims and quantized RoPE dims
  instead of per 64 with bf16 RoPE dims. Accuracy must be re-measured. `MLA_SPLITK` and `MLA_PREFILL_OPUS`: same
  operand precision, different summation order, and the fused inverse RoPE rotates before the bf16 rounding; small,
  but not bit-identical, so a short accuracy check is still due.
- Cache layout. `MLA_AITER` changes the record (528 B instead of 584 B, page alignment 512 instead of 576, also for
  the indexer page). The plane view needs the block stride to be a multiple of 528; with the BLHNC layout our log
  shows the stride is rounded to the lcm of every spec's alignment and the SWA spec asks for 528, so it should hold,
  but I did not run the planner. If it does not, the first forward raises a ValueError naming the stride (not at
  startup).
- The OPUS kernel masks no index. A negative slot inside a ragged list would read a wrong record silently. vLLM's
  builders compact or fill exactly (`_pack_topk_ragged_from_lens` relies on the indexer filling `row_lens` entries);
  run the first server start with `VLLM_DSV41_GFX1250_MLA_AITER_CHECK=1` for a few requests (it syncs, so not for
  the measured run).
- First use builds `module_mla_prefill_opus` (2.7 s) and JIT-compiles two Triton kernels, in every rank, during
  serving or graph capture, like the kernels the baseline log already shows compiling late.
- `MLA_AITER` prefill runs all prefill tokens of a step in one kernel call (no 4-request chunking) and allocates an
  fp8 copy of Q (1 GiB at 32,768 tokens).

## 7. Expected gain (reasoned, not measured)

- `MLA_AITER`: the largest. Prefill loses the per-layer dequantize-and-gather entirely and both phases run the
  kernel ATOM runs. Still short of ATOM per layer by: a separate Q quantize launch (ATOM fuses RoPE + quant), a
  separate inverse RoPE and a bf16 wo_a (ATOM: `inverse_rope_group_quant` + MXFP8 batched GEMM), one or two tiny
  slot-to-row launches per list.
- `MLA_SPLITK`: two launches fewer per decode layer and split-K at low rows per rank. Whether the Triton partial
  kernel beats the single-pass one at 32-256 rows on gfx1250 is exactly what TIME A/B shows.
- `MLA_PREFILL_OPUS`: only the attention kernel of prefill; the gather remains. TIME D/E and the gather line show
  the split.

## 8. For the integrator

- Order: 0001 then 0002; both apply on dep8 at 30eaf86. No file overlaps the linear/mHC ports. Other ports that
  touch `amd/rocm.py` (indexer) may conflict textually in `_forward_decode` / the layer `__init__`.
- Suggested sequence: run the GPU check; if B and E pass and are faster, they are safe to add to a run with no
  format change. `MLA_AITER=1` needs its own start (KV cache is re-planned), `AITER_CHECK=1` once, then an accuracy
  run. Do not combine `MLA_AITER=1` with `--monokernel` (refused).
- Left for later, with where: MXFP8 attention output into an MXFP8 wo_a (`_alloc_attn_out`, `_o_proj`,
  `rocm_inverse_rope_mxfp8_rows`; aiter `inverse_rope_group_quant` + `batched_gemm_a8w8_mxscale_bpreshuffle`);
  fused Q RoPE + MXFP8 quant (aiter `dsv4_rotate_quant`) in `_fused_qnorm_rope_kv_insert`; sharing one gather per
  compressed cache across its consumer layers if the 584 B path is kept; a startup-time check of the block stride.
