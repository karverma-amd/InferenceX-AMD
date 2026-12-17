# gfx1250 (MI455X) mono decode for DeepSeek-V4.1-Flash in vLLM: port design

Status: the port is written end to end as patches 0001-0014 on ATOM's C1 kernels (draft pull
request 4542) and passes its host-only tests (`./run_tests.sh`, 182 passing); the series applies
to the image's vLLM and every touched module compiles there. **Nothing has been launched on a
GPU.** The kernels are compile-checked, the host side is tested against stand-in modules, and the
seam with vLLM's model runner is written from reading vLLM's code, not from running it. The first
GPU session is bring-up, not a benchmark: see "First GPU session" below.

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

## Kernel base

| | ATOM `main` (`cb55b491b`) | ATOM pull request 4542 (`c7217c23f`, draft) |
|---|---|---|
| Context | 64K tokens (131K with larger buffers) | 1M tokens (3-level selection tree) |
| Requests a step | up to 8 | 1 |
| CTA | 256 threads | 512 threads (8 step waves, 8 helpers) |
| KV formats | bf16 | bf16, or FP4 main rows with MXFP8 window rows |
| Engram | host-staged embedding rows | in-kernel lookup against ATOM's host shards |
| Kernels | 5.8K lines | 12.5K lines |

AgentX at concurrency 1 needs the right-hand column. `patches_main_base/` keeps the series written
on `main` first: its 0003 (vLLM cache formats) and 0004 (synthetic acceptance) are the template
for redoing those changes on the new kernels.

## Patches so far (`patches/`, against the image's vLLM, on the pull request 4542 base)

| Patch | Content | Verified (no GPU) |
|---|---|---|
| 0001 | ATOM's C1 step kernels, vendored under `amd/mono/gfx1250/kernels/`; TP size from vLLM's TP group | both launches compile under FlyDSL 0.5.5 |
| 0002 | `config.py` (deployment, device, admission refusals), `device_query.py`, `code_objects.py`, `poll_watch.py` | every refusal one at a time; the checkpoint's config accepted |
| 0003 | One request a step and 512-thread CTAs in the refusals; the build test | code objects are gfx1250, wave32; scratch recorded |
| 0004 | `records.py`: vLLM's cache arithmetic on the host | held to the formulas of vLLM's writers |
| 0005 | `kv_rec="fp8"`: the kernel reads and writes vLLM's `fp8_ds_mla` caches (records staged in LDS and decoded there, window keys through the block table, vLLM's index tiles, 8-row state ring, fp32 RoPE table) | compiles; ATOM's bf16 and FP4 builds still compile |
| 0006 | Synthetic acceptance: vLLM's rates mapped to the verify stage's forced acceptance (an acceptance length is exactly the shape it takes) | mapping tested; other curves refused |
| 0007 | `kv_rec="fp4"`: the kernel reads and writes vLLM's `nvfp4_ds_mla` family (528-byte V4.1 window records, 288-byte NVFP4 compressed records) | compiles; a different build from the fp8 one |
| 0008 | vLLM's regular gfx1250 path serves `nvfp4_ds_mla`: gating, a portable E2M1 packer for the NVFP4 writer, decode over a BF16 gather of the records (`amd/ops/v41_records.py`); prefill already gathers both records | host arithmetic and the workspace layout tested; the Triton kernels are untested until a GPU run |
| 0009 | `weights.py`: the kernel's weights by table name from vLLM's modules (FP8 linears and FlyDSL MXFP4 experts in place; fp32 norms, mHC halves, folded router gate, shared-expert plane, MXFP8 head tiles and the TP-gathered embedding, Markov head and Engram projection as copies); `buffers.py`: every table name's owner and the scratch sizes | layouts tested on CPU (head tiles decode to the weights, the plane holds every byte once); other layouts refused; the catalog covers every kernel table name |
| 0010 | `tables.py`: `StepTables` binds FPTRS / ATAB / LKEYS / TPTRS / CTPTRS to vLLM's sliding-window, compressed, index and compressor-state caches and RoPE tables; layer flags from the checkpoint topology; block tables bound per step, refilled only on a change | rows checked against stand-in modules for both formats; wrong record size, unaligned base or stride, non-power-of-two block refused |
| 0011 | `inputs.py`: `fill_step` (windows, visible rows, compress and write plans, draft RoPE rows; fixed-shape device operations a CUDA graph captures), `SamplingRows` (temperature, top-p, seeds, kernel draft distribution, forced acceptance), `step_refusal` (1M-token index bound, block-table reach) | plans equal the compressor arithmetic at even, odd and zero positions; a seeded request repeats its noise |
| 0012 | `runner.py`: `StepRunner` (builds with `kv_rec`, fine-grained HIP-IPC receive buffers, tables, the step as a CUDA graph a cluster rotation, draft launch after the outputs are handed out, STOP word and stamp timeout, xnack-off code generation, per-request rotation vote); `PeerBuffer(fine_grained=True)` | the host decisions (code generation, rotation classes and vote, timeout reading, receive layout); rank-local failures are agreed over the TP group before any collective |
| 0013 | The seam: `--monokernel` on CDNA5 (`seam.py`, `mono_decode.py`), `ModelState.step_runs_eagerly` (new hook; `model_runner.py`), `DeepseekV4Model.forward` -> the step, samplers and `DSparkSpeculator.propose` return the kernel's tokens, verdict and drafts; `VLLM_DSV41_MONO_CHECK` | which batches are taken, whose outputs are returned, with a stand-in runner; the series applies and compiles in the image |
| 0014 | `VLLM_DSV41_MONO_TIMELINE`: each served step's target-launch GPU time and rotation, a file a rank | file format |

What "verified" means here: the kernels compile and the host arithmetic matches vLLM's formulas.
No device stage has run.

## FP4

| | KV cache | Indexer cache |
|---|---|---|
| ATOM pull request 4542 | FP4 main rows + MXFP8 window rows (two planes each) | FP4 |
| vLLM, MI355X | fp8 (`fp8_ds_mla`, `fp8_e4m3`) | MXFP4 |
| vLLM, NVIDIA SM100 | `nvfp4_ds_mla`: NVFP4 compressed records + V4.1 MXFP8 window records | MXFP4 |
| vLLM, MI455X today | fp8 (`fp8_ds_mla`) only | fp8 only |

vLLM's `nvfp4_ds_mla` records carry the same encodings as ATOM's FP4 KV (E2M1 with an E4M3 scale a
16 dims; E4M3 with a UE8M0 code a 32 dims), with a record's values and scales adjacent. So the FP4
target for MI455X is vLLM's own `--kv-cache-dtype nvfp4_ds_mla`, and the kernel side is patch 0007.

What vLLM's regular gfx1250 path needed for FP4 (prefill and refused steps share the cache), all
in patch 0008:

1. Accept `nvfp4_ds_mla` and the V4.1 window record on gfx1250 (they were gated to SM100 / Ampere).
2. A portable E2M1 packer: the NVFP4 writer packed nibbles with NVIDIA PTX inline assembly.
3. A decode reader: the ROCm Triton sparse decode reads only the 584-byte record in place, so a
   decode step over V4.1 records gathers its keys into a BF16 workspace first. Prefill's gather
   already dequantizes both records, and the window writer (a HIP op) already takes the V4.1 record.

Still fp8: the indexer cache. The image's AITER scores MXFP4 index rows on gfx950 only.

Accuracy is not established: ATOM validated fp8 KV against bf16 on GSM8K, lists FP4 KV as
accepted without a result, and lists the gfx1250 FP4 index as unvalidated. FP4 becomes the default
only after GSM8K with real block verification and the draft acceptance length hold against fp8.

## Tuned for MI455X, not MI355X

The launch structure, tiling and scheduling are ATOM's gfx1250 kernel's, unchanged: one persistent
launch of 256 CTAs of wave32 waves, 16-CTA hardware clusters, WMMA 16x16x128 f8f6f4 GEMV tiles,
LDS-kept residual streams, device-scope hand-offs. Nothing of the gfx950 path's wave64 MFMA
tiling or two-launches-a-layer structure is carried over. From MI355X come only the cache formats
(so the step shares vLLM's caches) and the runner seam.

## How a step is served

| Stage | Who | Where |
|---|---|---|
| Is this batch the kernel's? | host, alike on every rank: one request, no prefill, five drafts, sampling the kernel holds (temperature, top-p, seed) | `seam.StepSeam.takes`, asked through `ModelState.step_runs_eagerly`; a taken step runs outside vLLM's CUDA graph |
| Inputs | vLLM's attention metadata: 43 sliding-window block tables, the kv sources' block tables and state blocks, Engram rows from vLLM's own lookup and gather | `seam.StepSeam.forward` -> `runner.StepRunner.step` |
| Target launch | 40 layers, head, sampling, verification; cache writes in vLLM's formats | the runner's own graph, one a cluster rotation |
| Tokens and verdict | `SamplerOutput` from the kernel's output slot | `seam.step_sampler` |
| Draft launch | draft context KV, 3 draft layers, draft head, Markov | `DSparkSpeculator.propose` -> `seam.StepSeam.drafts` |
| Anything else | vLLM's regular path, same caches; the kernel forgets its draft distribution | prefill, more requests, top-k / logprobs / penalties / logit bias / min_tokens / structured outputs / thinking budget |

A deployment the step is not built for is an error at load (`--monokernel on gfx1250: ...`). A
model or cache layout it cannot bind turns it off with a warning at the first decode step, on every
rank together, and vLLM's regular path serves.

## First GPU session (bring-up, in this order)

Each item is something only a device can settle. None is known to fail; none is known to pass.

1. `MONO=1 KV_DTYPE=fp8 SYNTHETIC=0 CHECK=1 ./serve.sh`, one short request. Expect the load to
   pass the deployment check, the first decode step to build (two compiles a rank) and bind.
   A refusal message names what did not match (cache record size, alignment, a module layout).
2. Check mode's log line a step: the hidden states' distance from the regular forward. This is
   the first evidence that the weights, tables and cache formats are bound right. The candidate
   indexer (layers 24-36 score layer 20's blocks) is expected to differ from vLLM's dense
   scoring at long contexts, not at short ones.
3. The same with `KV_DTYPE=nvfp4_ds_mla` (default). This also compiles patch 0008's Triton
   kernels for the first time.
4. GSM8K with block verification (`SYNTHETIC=0`), fp8 and fp4, against the stock path.
5. `TIMELINE=/out/step`: the target launch's GPU time a step, and whether the rotation vote
   settles. Then AgentX TP4 C1 (`bench.sh`) against the baseline above.

Things to look at first if a step is wrong or slow:

- The seam assumes a taken step reaches the model unpadded (6 rows). If vLLM pads eager batches,
  the seam turns itself off with "a served step's inputs"; the fix is to slice the rows.
- The index cache and the compressed cache of a kv source must share a block table (one cache
  group). The seam checks the address and turns itself off otherwise.
- With `--monokernel`, vLLM keeps MXFP8 linears off AITER's shuffled layout (the step reads
  32x32 block scales in place). Prefill then runs the other linear backend; compare TTFT with
  the baseline.
- The Engram rows are vLLM's lookup and TP gather, run eagerly before each launch. ATOM does
  this lookup inside the kernel's entry; if the gather shows in the step time, that is the next
  port (`ENG_ENTRY`, lflags bit 512, against vLLM's GPU-resident FP8 table).
- The target launch spills VGPRs to scratch (688 B at `kv_rec="fp8"`; ATOM's own build: 632 B).
- FP4 KV accuracy has no reference: ATOM validated FP8 KV only.

## Remaining

| Item | Notes |
|---|---|
| GPU bring-up and validation | the list above |
| FP4 indexer cache | vLLM's MXFP4 indexer is gfx950-only (AITER's MQA FP4 kernel); the step has `index_fp4`, vLLM's regular path on gfx1250 has no writer |
| Engram lookup in the kernel's entry | only if the eager gather costs step time |
| TP8 | needs the second tray; `dims.TP` follows vLLM's TP group, the receive layout is TP-sized, `config.TP` admits 4 |
| Push `karverma-dsv4-vllm` | the available GitHub account has read-only access to `karverma-amd/InferenceX-AMD`; the branch is local |

Facts settled while reading vLLM for the binding:

- Routed experts: `--moe-backend aiter_flydsl_mxfp4_bf16` runs the same aiter shuffles as ATOM
  (gate/up row interleave, 16x16 tile shuffle, n32k4 scales) and pads the rank's 576 columns to 640.
- The final hidden state has no learned head mix in V4.1; both models collapse with the carried
  pre-mix and apply the final norm.
- The compressor has no position embedding in V4.1 (ATOM's is a zero buffer).
- The Engram gate weight is `q_weight * k_weight`; `wkv` is TP-sharded in vLLM and whole in ATOM,
  so the binding gathers it once at load.
- Keep the candidate indexer on in the step (layer 20 selects blocks for layers 24-36): at
  400K tokens dense scoring at five more layers is the cost it exists to avoid. vLLM's regular
  ROCm path scores densely; the two paths then select differently but share every cache byte.

## Switches and environment

| ATOM | vLLM port | Notes |
|---|---|---|
| `ATOM_MONO_ENABLE` (default on) | `--monokernel` (off by default; an opt-in that cannot run is an error) | same switch as MI355X |
| `ATOM_MONO_CHECK=1` | `VLLM_DSV41_MONO_CHECK=1` (`CHECK=1 ./serve.sh`) | the regular forward runs before each served step; the hidden states' distance is logged |
| `ATOM_MONO_TIMELINE=<prefix>` | `VLLM_DSV41_MONO_TIMELINE=<prefix>` (`TIMELINE=... ./serve.sh`) | a served step's target-launch GPU time and rotation, `<prefix>.rank<r>.csv` |
| `SLOAD_INV` | `SLOAD_INV` (kernel build switch, kept) | scalar-load invalidate behaviour |
| `HSA_CU_MASK` | refused when set | clusters of 16 do not dispatch on a masked device |
| `FLYDSL_GPU_ARCH` / `ARCH` | must be unset or `gfx1250` | compile target; tests set `FLYDSL_GPU_ARCH=gfx1250` |
| `FLYDSL_RUNTIME_CACHE_DIR` | kept | disk cache of the 2 builds a rank |
| `LLVM_GFX1250_ANY_XNACK_CODEGEN` | set by the runner | xnack-off code where the device and driver retry nothing |
| `kv_cache_dtype fp4` / `bf16`, `index_cache_dtype fp8` | `--kv-cache-dtype nvfp4_ds_mla` (default with `MONO=1`) or `fp8` (`fp8_ds_mla`), default FP8 indexer | the step is built for the format served (`kv_rec`) |
| aiter FlyDSL fused MoE | `--moe-backend aiter_flydsl_mxfp4_bf16` | required; the Triton W4A4 backend is refused |

Serving environment carried over from the MI355X AgentX recipe: `VLLM_ROCM_USE_AITER=1`,
`VLLM_ROCM_USE_AITER_MOE=1`, `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE`,
`AITER_TRITON_LOG_LEVEL=ERROR`, `VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=True` (no effect on gfx1250),
`VLLM_USE_BREAKABLE_CUDAGRAPH=1`, `OMP_NUM_THREADS=1`, `VLLM_USE_RUST_FRONTEND=1`, plus the gfx1250
image's `VLLM_ROCM_USE_AITER_LINEAR=0`. Not carried over: `--attention-config` MXFP4 indexer and
`--block-size 128` (both refused on gfx1250).
