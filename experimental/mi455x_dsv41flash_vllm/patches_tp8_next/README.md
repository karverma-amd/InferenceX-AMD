# Work past the TP8 runs: the MXFP4 indexer K cache

Three patches on top of `../patches_tp8/`. None of the results in `../README_TP8.md` used them; the runs below did
(2026-12-19, the same two hosts, image and model).

| Patch | Content |
|---|---|
| 0022 | vLLM: `--attention-config '{"indexer_kv_dtype":"mxfp4"}'` on gfx1250 for DeepSeek-V4.1. The indexer K cache holds MXFP4 keys in aiter's natural order (a block's keys' 64 E2M1 bytes in key order, then four E8M0 codes a key: 68 bytes a key against the FP8 cache's 132). aiter's `k_norm_rope_mxfp4_cache` writes it. vLLM's own scoring stays on its FP8 kernels: the prefill gather decodes each key into the FP8 key and scale aiter's MQA-logits kernel takes (exact), and a Triton paged kernel scores decode rows in place |
| 0023 | The step kernel scores and writes that cache (`index_fp4` in `kv_rec` builds): ATOM's native FP4 index path, addressed through vLLM's block layout. The build follows the model's caches; the FP8 build is byte-identical to `patches_tp8/`'s |
| 0024 | `VLLM_DSV41_MONO_NOFENCE_EVENT=1`: the event behind the target launch is a HIP event without the system-scope memory fence (SGLang's gfx1250 step runs with the same). Off by default, and off in every run below |

`serve.sh` takes `INDEX_DTYPE=mxfp4` (default `fp8`); `tp8_two_node.sh` passes it on and adds this folder with
`NEXT=1`.

## Results

AgentX, concurrency 1, 20 minutes (`AIPERF_EXPERIMENTAL_FAST=1`), InferenceX's scoring, the three host switches
(`VLLM_DSV41_MONO_TABLE_REUSE=1 VLLM_DSV41_MONO_ROUND=1 VLLM_DSV41_MONO_HOLD_OUTPUT=1`), synthetic acceptance 3.51:

| Run | Index keys | Interactivity p50 (tok/s) | Interactivity P90 (tok/s) | ITL p50 (ms) | TTFT p50 (ms) | Step period (ms) | Target launch (ms) | Requests / errors |
|---|---|---|---|---|---|---|---|---|
| TP8, two hosts | MXFP4 | 1,649 | 1,588 | 0.610 | 146 | 2.113 | 1.903 | 183 / 0 |
| TP4, one host | MXFP4 | 1,579 | 1,520 | 0.630 | 145 | 2.207 | 1.994 | 181 / 0 |
| TP4, one host, same session | FP8 | 1,392 | 1,332 | 0.718 | 147 | 2.523 | 2.310 | 85 / 10 |
| TP8, two hosts, one hour, 12-18 (`../README_TP8.md`) | FP8 | 1,476 | 1,381 | 0.678 | 147 | 2.425 | 2.211 | 524 / 0 |

The FP8 run of this session is the reference that the gain is the index format and not the session (both hosts were
rebooted, and the driver reloaded with the settings of `../README_TP8.md`, before it). It did not finish: after
about 11 minutes of traffic target launch 18803 ran out a device wait on all four ranks (`StepTimeout`, STOP
`0x92e4`) and 10 requests failed. That build is `patches_tp8/`'s kernel byte for byte; the cause is not found.

GSM8K (the full test split, `gsm8k.py`, real verification):

| Run | Index keys | Correct | Accuracy |
|---|---|---|---|
| TP8, two hosts | MXFP4 | 1,257 / 1,319 | 95.30% |
| TP8, two hosts, 12-18 | FP8 | 1,257 / 1,319 | 95.30% |
| TP4, one host | MXFP4 | 1,251 / 1,319 | 94.84% |
| TP4, one host, 12-17 (the TP4 series) | FP8 | 1,264 / 1,319 | 95.83% |

One run's noise is several questions (greedy decoding on this kernel is not bit-repeatable: the two FP8 runs differ
by 7, with 21 questions answered differently). There is no same-session FP8 GSM8K run at TP4: the one started was
stopped by the queue's guard after 220 questions when another user's job came onto a GPU (211 of those right, as in
the MXFP4 run's first 220).

Recall over long contexts (`../recall.py`, 20 questions each, real verification). A wrong key, slot or scale shows
here as a record that is not found:

| Check | Keys read | TP8: kernel's path | TP8: vLLM's regular path (`--logprobs`) | TP4: kernel's path | TP4: regular path |
|---|---|---|---|---|---|
| 3,000 records in the prompt (26.4K tokens) | prefill's | 20 / 20 | 20 / 20 | 20 / 20 | 20 / 20 |
| 1,000 records (8.1K tokens) | prefill's | not run | not run | 20 / 20 | 20 / 20 |
| 150 records the model wrote, asked in the next turn | the decode steps' | 20 / 20 | 20 / 20 | 20 / 20 | 20 / 20 |

Checks of the cache on one GPU (`../index_cache_check.sh`, half a minute, no server: the store, the gather and both
logits against a torch reference):

| Check | Result |
|---|---|
| aiter's store, at the addresses and with the bytes the step kernel's codec gives (`records.encode_index_fp4`) | byte-equal on 766 of 766 keys (ratio 2 with 32-key blocks, ratio 1 with 64-key blocks) |
| The prefill gather: FP8 key x scale against the MXFP4 key | equal on 2,068 of 2,068 keys |
| aiter's FP8 MQA logits over the gathered keys | max relative error 3.0e-05 |
| The paged decode logits (6 rows a request, per-request and per-row lengths) | max relative error 1.6e-07; -inf past each row's length |

## Why

The index scorer is the compute-bound part of an indexer layer (`../README_TP8.md`, the layer profile), and SGLang's
port of this same kernel builds it with `index_fp4=True` over an MXFP4 index cache. Here the kernel had the FP4 path
all along (the query, the `wmma_f4f4` scorer, the compressor's key) but the vLLM build read FP8 tiles, because the
cache was vLLM's FP8 one.

vLLM's existing `indexer_kv_dtype="mxfp4"` path on ROCm is gfx950's: aiter's paged kernels over a preshuffled page,
refused on gfx1250. aiter's gfx1250 MXFP4 scorer (OPUS) needs the keys and the scales as two contiguous planes, which
vLLM's paged cache (a strided slice of the block every cache of a group shares) is not. So the cache keeps aiter's
natural order, which the step kernel addresses as it does the FP8 tiles (a block at `iplane + block * istr`), and
vLLM's regular path reads it through a conversion instead of a new scorer.

## Not done

- No one-hour run with MXFP4 index keys, and no repeat of any run above.
- 0024's switch has not been on in a result run.
- vLLM's regular path scores decode rows of an MXFP4 cache with a Triton kernel, not a tuned one: fine for the steps
  the kernel does not serve at concurrency 1, slower than the FP8 cache's scorer for a server that decodes many
  requests on the regular path.
- The `StepTimeout` of the FP8 reference run is not explained.

## Host tests and the runs' files

`VLLM_TREE=<a tree with patches_tp8 and these> ../run_tests.sh`: 238 pass with the kernels sized for TP4, and 238 with
`TP=8`.

| Run | Files |
|---|---|
| TP8 AgentX, MXFP4 | [`dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_mxfp4_index_agentx_20min_20261219.zip`](../results/dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_mxfp4_index_agentx_20min_20261219.zip) |
| TP8 GSM8K and recall, MXFP4 | [`dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_mxfp4_index_gsm8k_accuracy_20261219.zip`](../results/dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_mxfp4_index_gsm8k_accuracy_20261219.zip) |
| TP4 AgentX, MXFP4 and the FP8 reference | [`dsv41flash_mi455x_vllm_tp4_monokernel_c1_mxfp4_index_agentx_20min_20261219.zip`](../results/dsv41flash_mi455x_vllm_tp4_monokernel_c1_mxfp4_index_agentx_20min_20261219.zip) |
| TP4 GSM8K and recall, MXFP4 | [`dsv41flash_mi455x_vllm_tp4_monokernel_c1_mxfp4_index_gsm8k_accuracy_20261219.zip`](../results/dsv41flash_mi455x_vllm_tp4_monokernel_c1_mxfp4_index_gsm8k_accuracy_20261219.zip) |
