# gfx1250 (MI455X) mono decode for DeepSeek-V4.1-Flash in vLLM: port design

Status: patches 0001-0004 (kernels, refusals, vLLM cache formats, synthetic acceptance) are written
and pass their host-only tests (`./run_tests.sh`, 118 passing). The host binding and the runner
seam are not written, so the step cannot serve yet, and nothing has been launched on a GPU.

Goal: `--monokernel` at TP4, concurrency 1, on 4x MI455X in vLLM, by porting ATOM's gfx1250
single-launch step (ATOM `cb55b491b`, `atom/models/deepseek_v41/mono/gfx1250/`) and applying the
lessons from vLLM's MI355X mono decode and the NVIDIA latency_specialized path.

Patches are cut against the image's vLLM (`7203c6da0`, `rocm/vllm-dev:nightly_455_wip__torch__1216_b499`)
and land in `patches/`; `serve.sh` applies them and `MONO=1` turns the path on.

## What is being ported

One decode step is two persistent FlyDSL launches per rank (256 CTAs x 256 threads, wave32, 16-CTA
clusters):

1. target: 40 layers (mHC, attention, indexer, compressor, sparse MLA, Engram, MoE), LM head,
   sampling, DSpark block verification, and the draft context KV;
2. draft: 3 DSpark stages, draft head, Markov block sampling.

Cross-rank all-reduces and the sampling exchange are tagged pushes into fine-grained HIP-IPC peer
buffers; nothing in the step uses RCCL. The host fills a few step tables, captures "prep + target
launch" in a CUDA graph, and reads back `outtok[bs,6]`, `verdict[3,bs]` and `mids[bs,5]`.

## Feasibility probes (done)

| Probe | Result |
|---|---|
| FlyDSL in the image | 0.5.5 (the version ATOM's TP8 branch targets) |
| ATOM step kernels import in the image | all 13 modules import; they depend only on each other and FlyDSL |
| Routed-expert layout | the image's `aiter_flydsl_mxfp4_bf16` MoE backend builds the gate/up-interleaved, shuffled MXFP4 layout the kernel reads in place; not yet run on DSv4.1 here |
| Stock mono gate | refuses on CDNA5, on the W4A4 MoE backend, and on the gfx950-only fused mHC seam |
| MXFP4 indexer | refused on gfx1250 (aiter's MQA kernel asserts gfx950), so the index cache is FP8, which is what the kernel expects |

## Gaps between ATOM's kernel and vLLM on gfx1250

| Area | ATOM kernel expects | vLLM (image) has | Plan |
|---|---|---|---|
| Routed experts | aiter FlyDSL layout, per-rank intermediate padded to 640 | default recipe uses Triton W4A4, padded to 768 | require `--moe-backend aiter_flydsl_mxfp4_bf16`; verify the pad |
| KV rows (done, 0003) | bf16 512-wide rows | 584-byte `fp8_ds_mla` records (448 e4m3 + 64 bf16 RoPE dims + 7 UE8M0 scales), the format the MI355X TP lanes serve | keep `fp8_ds_mla`, no bf16 mode. Port the record reader and writer from vLLM's gfx950 mono (`mono/attention/back.py` `stage_split`: a key's record dequantized once into the QK operands, PV from the raw row; `mono/attention/front.py` `stage_qkv`: the window record write) onto the gfx1250 kernel's wave32 WMMA stages `stage_D` and `stage_kv`. The compressed-row and draft-context writers get the same record encoder. FP4 KV follows as a second format (ATOM #4542 has the gfx1250 FP4 main-row and MXFP8 window stages) once vLLM has an FP4 record on ROCm. |
| Window keys | per-request ring of 133 rows in a STATE slot | per-layer paged SWA cache, 32-token blocks, own block table | replace ring arithmetic with a per-row slot table (as `ksel` already is for selected keys); `VLLM_KV_CACHE_LAYOUT=LBNHC` so a layer's cache is contiguous |
| Compressed rows | one arena, 4 owners per page | one cache per kv-source layer (2, 8, 14, 20) | per-owner base and rows-per-page; values are already runtime table entries |
| Index rows | 8-row 1056-byte tiles, f32 power-of-two scales | 16x16 tiles, f32 scales after the block | change the tile addressing in the writer and scorer |
| Compressor ring | [7][512] kv and score per owner, ratio 1 too | 8 rows of [kv 512, score 512] f32, ratio 2 only | modulus 8, new stride, drop the ratio-1 ring write |
| Candidate indexer | layer 20 selects 2048 blocks for layers 24-36 | off on ROCm without the MXFP4 indexer | match vLLM: dense scoring at every index source, or enable candidates for both paths |
| Engram | staged embedding rows from ATOM's staging | vLLM hashes and all-gathers before the layers | feed vLLM's gathered rows into `engemb`; lookback stays runner-side |
| DSpark taps | layers 36-38 outputs | entry streams of layers 37-39 (same tensors) | confirm bit-equality in check mode |
| Runner hooks | `step_override`, wrapped `propose` | image lacks upstream's `take_draft_counts` and related hooks | `custom_sampler` + `compute_sample_logits` (the MonoLmHead precedent) and a wrapped `propose` |
| Sampling | kernel seeds, no top-k | per-request seeds, penalties, logprobs | serve greedy and temperature/top-p; everything else takes the stock path |

## Rules carried over from MI355X, Vera Rubin and TRT-LLM

- Default-deny refusals at config, device and admission (all 256 CTAs resident, no `HSA_CU_MASK`,
  code-object ISA and wave width), agreed across ranks with a MIN all-reduce.
- Fail closed: bounded polls, a sticky timeout word, and no token handed out from a timed-out step.
- The mono step writes every cache the stock path reads, bit-compatibly, because prefill and
  refused steps interleave with it.
- Fixed addresses for everything a graph captures; every width compiled before the first capture.
- fp32 accumulation in every reduction; acceptance length treated as a correctness gate.
- A check mode where the stock path serves and the kernel runs alongside for comparison.

## Order of work

1. Confirm the FlyDSL MoE backend serves DSv4.1 here (needs GPUs; deferred).
2. Vendor the kernels under `vllm/models/deepseek_v41/amd/mono/gfx1250/` with provenance; build all
   widths and pass admission on this host (compile and occupancy only).
3. Binding layer: weight tables, step tables, peer buffers, with the addressing changes above.
4. Check mode on live traffic: compare hidden states, selections, cache writes, tokens.
5. Serve: sampler and proposer bypass, graph capture, refusals, fail-closed.
6. Validate: GSM8K with real block rejection, then AgentX TP4 C1 against the baseline.

TP8 spans two trays and needs ATOM's cross-tray fabric work (#4542, still a draft); it follows TP4.

## What comes from where

- From ATOM gfx1250: the single-launch structure, wave32 WMMA GEMV/attention/MoE stages, in-kernel
  indexer, compressor, Engram projection, head, sampling, verification, draft stages and Markov,
  the cross-rank exchange, admission and fail-closed checks.
- From vLLM's MI355X mono: the cache formats and their bit-exact encoders/decoders (`fp8_ds_mla`
  records, vLLM's MXFP8 activation quantization), the runner seam (`MonoLmHead`, sampler and
  rejection sampler replacements, draft counts), gating in `MonoDecode.create`, and the stage tests.
  vLLM's gfx950 mono leaves the indexer and compressor to vLLM's own kernels between launches; the
  single launch cannot, so those two writers are new work in vLLM's formats.

## Baseline (stock path, this host)

AgentX TP4 C1, 3600 s, synthetic acceptance 3.51: interactivity p50 228.0 tok/s/user, ITL p50
4.39 ms, TTFT p50 0.15 s, 4,026 total tokens/s per GPU, 0 failed of 240 requests.

## Patches so far (`patches/`, against the image's vLLM)

| Patch | Content | Verified (no GPU) |
|---|---|---|
| 0001 | ATOM's gfx1250 step kernels, vendored unchanged under `amd/mono/gfx1250/kernels/` | all 8 widths x 2 launches compile under FlyDSL 0.5.5 |
| 0002 | `config.py` (deployment, device, admission refusals), `device_query.py`, `code_objects.py`, `poll_watch.py` | every refusal one at a time; the checkpoint's config accepted; code objects are gfx1250, wave32 |
| 0003 | The kernel reads and writes vLLM's caches: `fp8_ds_mla` records, paged window keys through the block table, vLLM's index tiles, the 8-row compressor ring, vLLM's fp32 RoPE table; `records.py` is the same arithmetic on the host | all widths still compile; `records.py` held to the formulas of vLLM's writers (record bytes, scale codes, addresses, windows) |
| 0004 | Synthetic acceptance in the verify stage | compiles; gate accepts `block` and `synthetic` |

What "verified" means here: the kernels compile and the host arithmetic matches vLLM's formulas.
The device stages themselves have not run; their first proof is check mode on the GPU.

Finding from the build test: the target launch spills VGPRs to scratch under this toolchain (8
bytes a lane at 6 and 12 rows, up to 92 at 48 rows); the draft launch spills none. vLLM's gfx950
mono refuses any build with scratch. To settle on the GPU: whether the spill costs time at 6 rows.

## Tuned for MI455X, not MI355X

The launch structure, tiling and scheduling are ATOM's gfx1250 kernel's, unchanged: one persistent
launch of 256 CTAs x 256 threads (8 wave32 waves), 16-CTA hardware clusters, WMMA 16x16x128
f8f6f4 GEMV tiles, LDS-kept residual streams, device-scope hand-offs. Nothing of the gfx950 path's
wave64 MFMA tiling, 512-thread CTAs or two-launches-a-layer structure is carried over. From MI355X
come only the cache formats (so the step shares vLLM's caches) and the runner seam.

One MI455X-specific consequence of the format change: a key is now 584 bytes of memory traffic
instead of 1024, and the attention decodes it in registers instead of an async global-to-LDS copy.
Whether that is a net gain at 6 rows is a GPU measurement.

## Remaining patches

| Patch | Content | Notes |
|---|---|---|
| 0005 | Host binding: weight tables against vLLM's module tree, step tables (`kmeta`, positions, request rows, `ibat`, `ibound`, block tables, state blocks, `srate`), scratch catalog | the kernel's table names (`step.FPTRS` / `ATAB` / `LKEYS`, `tail.TPTRS`, `draft_ctx.CTPTRS`) are the contract; refuse cache bases or strides that are not 16-byte aligned, non-power-of-two records a block, a block-table address that moves |
| 0006 | Fine-grained HIP-IPC peer buffers, runner (builds, admission, graph of prep + target launch, draft launch), Engram rows from vLLM's gathered embeddings | vLLM's `PeerBuffer` is uncached memory; the step's few-word pushes need fine-grained |
| 0007 | Runner seam: `--monokernel` on CDNA5 in `mono_decode.py`, sampled ids and draft counts through the `MonoLmHead` seam, DSpark `propose` returning the kernel's drafts, `VLLM_DSV41_MONO_CHECK` / `_TIMELINE` | every refusal leaves vLLM's path untouched |
| later | TP8 | needs the second tray and ATOM's cross-tray work |

Open points to settle with the binding or in check mode:

- The candidate indexer: the checkpoint enables it and ATOM's kernel implements it; vLLM's ROCm
  path scores densely. Build the step dense (no `lflags` candidate bits) to match the stock path.
- The ratio-1 compressor value: ATOM rounds the GEMM output to bf16; confirm against vLLM's.
- A scale code can differ from vLLM's by one when a block's maximum sits within a float of a
  power of two times 448 (vLLM takes `log2`, the kernel an exact quotient). The record stays
  self-describing, so both paths read either.
- Vendored `sample.build` / `sample_common.build` are ATOM's standalone sampler fixtures; the
  step does not use them. Drop them or keep them for a kernel-level test.

## Switches and environment

| ATOM | vLLM port | Notes |
|---|---|---|
| `ATOM_MONO_ENABLE` (default on) | `--monokernel` (off by default; an opt-in that cannot run is an error) | same switch as MI355X |
| `ATOM_MONO_CHECK=1` | `VLLM_DSV41_MONO_CHECK=1` (to add with the runner) | stock path serves, the step runs beside it and is compared |
| `ATOM_MONO_TIMELINE=<prefix>` | `VLLM_DSV41_MONO_TIMELINE=<prefix>` (to add with the runner) | per-stage stamps of a served step |
| `SLOAD_INV` | `SLOAD_INV` (kernel build switch, kept) | scalar-load invalidate behaviour |
| `HSA_CU_MASK` | refused when set | clusters of 16 do not dispatch on a masked device |
| `FLYDSL_GPU_ARCH` / `ARCH` | must be unset or `gfx1250` | compile target; tests set `FLYDSL_GPU_ARCH=gfx1250` |
| `FLYDSL_RUNTIME_CACHE_DIR` | kept | disk cache of the 16 builds a rank |
| `kv_cache_dtype bf16`, `index_cache_dtype fp8` | `--kv-cache-dtype fp8` (`fp8_ds_mla`), default FP8 indexer | KV format follows vLLM's MI355X lane |
| aiter FlyDSL fused MoE | `--moe-backend aiter_flydsl_mxfp4_bf16` | required; the Triton W4A4 backend is refused |

Serving environment carried over from the MI355X AgentX recipe: `VLLM_ROCM_USE_AITER=1`,
`VLLM_ROCM_USE_AITER_MOE=1`, `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE`,
`AITER_TRITON_LOG_LEVEL=ERROR`, `VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=True` (no effect on gfx1250),
`VLLM_USE_BREAKABLE_CUDAGRAPH=1`, `OMP_NUM_THREADS=1`, `VLLM_USE_RUST_FRONTEND=1`, plus the gfx1250
image's `VLLM_ROCM_USE_AITER_LINEAR=0`. Not carried over: `--attention-config` MXFP4 indexer and
`--block-size 128` (both refused on gfx1250).
