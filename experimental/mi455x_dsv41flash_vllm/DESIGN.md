# gfx1250 (MI455X) mono decode for DeepSeek-V4.1-Flash in vLLM: design

## What it is

On MI455X, ATOM serves a DSpark decode step of DeepSeek-V4.1-Flash as one persistent FlyDSL kernel
a TP rank: 256 workgroups that stay resident for the whole step and hand work to each other and to
the other ranks through device memory. `patches/` port that kernel (ROCm/ATOM pull request 4540,
the TP4 kernel restructured for one request a step) into vLLM, behind `--monokernel`.

vLLM keeps everything else: prefill, the scheduler, the KV cache manager, the tokenizer and the
frontend. The kernel reads and writes **vLLM's own caches**, so a request moves between the two
paths freely: prefill and any step the kernel does not take run on vLLM's regular kernels, over the
same blocks.

## A served step

Three launches on vLLM's main stream:

1. **Preparation** (`kernels/prep.py`, 16 small workgroups): the step's inputs from vLLM's step
   tensors. Row positions, tokens and windows; the compress and write plans of the two compression
   ratios; the draft context's RoPE rows; the sampling words (read from page-locked host memory);
   each request's compressor state block; Engram's lookback snapshot; the zeroed hand-off counters.
   The pointers come from one small table the host refills only when an address changes.
2. **Target**: Engram's hash and lookup for both Engram layers, the 40 layers, the LM head,
   sampling and block verification. Its outputs are the emitted tokens and the verdict.
3. **Draft**: the draft context, the 3 draft layers, the draft head and the Markov sampler: the
   next step's five drafts.

The preparation and target launches read fixed addresses only, so the runner captures them as one
CUDA graph on the second step with the same addresses and replays it from then on.

## The seam with vLLM (`mono/gfx1250/seam.py`)

- `ModelState.step_runs_eagerly(batch)`: a decode batch of one request with its five drafts, whose
  sampling the kernel holds, runs outside vLLM's own CUDA graph.
- `_build_attn_metadata`: for such a batch vLLM's attention-metadata builders are skipped. The
  kernel takes the block tables straight from the runner (each cache group's table, mapped to
  kernel blocks as the builders map it).
- `DeepseekV4Model.forward` is the kernel's step; the hidden states it returns are the kernel's.
- The sampler and the rejection sampler return the kernel's verified tokens for that batch; the
  DSpark proposer returns the kernel's drafts.
- A step the kernel declines once the forward has it (unexpected rows, a launch the runner
  refuses) falls back: the skipped builders run then, and vLLM's regular forward serves the step.
  After that the kernel serves nothing more (`gfx1250 step: off, ...` in the log).

vLLM's asynchronous scheduling already overlaps the host's work for the next step with the GPU's
work on the current one, so between a draft launch and the next target launch the GPU is idle for
about 20 microseconds.

## vLLM's caches under the kernel (`step.build(kv_rec=...)`)

ATOM's kernel reads its own BF16 pool. Here every cache access goes to vLLM's layout instead:

| Cache | vLLM layout the kernel reads and writes |
|---|---|
| Sliding window | `fp8_ds_mla` records (448 E4M3 dims with a UE8M0 scale a 64, then 64 RoPE dims as BF16), found through the cache group's block table |
| Compressed | The same record, addressed by the selection's slot |
| Index keys | vLLM's 16-key by 16-dim FP8 tiles with an fp32 scale a key |
| Compressor state | The request's ring: 8 rows of raw kv and score, the first block of its table |
| RoPE | vLLM's fp32 `cos_sin_cache` |
| Engram | This rank's shard of vLLM's table (256 FP8 bytes and 8 scale bytes a row), on the GPU |

The routed experts are read in place in the FlyDSL MXFP4 layout (patch 0001); the other weights are
laid out once at startup (`weights.py`) and gathered over the TP group where vLLM shards them.

## What is checked before the kernel serves (`config.py`, `runner.py`, `tables.py`)

- **Deployment**: gfx1250, TP4, one request, DSpark with 5 drafts, the cache dtypes and block size,
  no data or pipeline parallelism, a context limit the scorer holds.
- **Device**: the compiled code objects are gfx1250 wave32 and all 256 workgroups stay resident
  (asked of the runtime with the built binaries).
- **Model**: the layer topology, every cache's record size, alignment and block size, the Engram
  tables' shard and format, the pointer catalog against the kernel's tables.

Each check is agreed over the TP group, so every rank serves or none does.

## Failure

A wait that runs out inside the kernel (a hand-off or a peer's message that never came) writes a
STOP word on every rank's receive buffer. It is copied behind each target launch and read at the
next step, which raises `StepTimeout`: the outputs of a step computed on stale data are not valid.
Before it raises, a rank waits 60 s (a peer still in its stuck launch ends it: every wait is bounded,
and its buffers stay mapped until then), then logs the wait sites whose expiry words the launch
wrote, its STOP area, and the CTAs that never stamped their exit or stamped it last.

## Diagnostics

- **Statistics line** (always on): every 256 steps, the step period, the target launch's GPU time
  and the tokens a step emitted, from the launch's own stamps and the verdict in page-locked
  memory.
- **Check mode** (`VLLM_DSV41_MONO_CHECK=1`): the regular forward runs beside every served step;
  the log has the kernel's distance from it, top-token agreement, whether the step's tables are
  those of vLLM's metadata and whether the preparation launch wrote the inputs as their host
  definition (`inputs.fill_step`). It also writes each rank's address map, to place a device
  memory fault.
- **Timeline** (`VLLM_DSV41_MONO_TIMELINE=<prefix>`): a CSV row a step with the host's way to the
  launch. It waits for every launch, so its idle time is not a real run's.

## Differences from ATOM's product

- vLLM's caches, block tables and Engram tables, as above; `kernels/prep.py` is written for
  vLLM's step tensors.
- No device-side advance of the next step from the previous verdict: vLLM's scheduler lays the
  step out.
- No output guard, safe drain or launch watchdog on a timed-out step.
- The scorer is sized for 1M tokens of context; ATOM ships 512K.
