# Work past the TP8 runs: the MXFP4 indexer K cache

Three patches on top of `../patches_tp8/`. None of the results in `../README_TP8.md` used them. What ran with them
is TP4 on one host (`ctheliosr-1b112-b09-2`, 2026-12-19); TP8 has not run with them, and there is no AgentX number yet.

| Patch | Content |
|---|---|
| 0022 | vLLM: `--attention-config '{"indexer_kv_dtype":"mxfp4"}'` on gfx1250 for DeepSeek-V4.1. The indexer K cache holds MXFP4 keys in aiter's natural order (a block's keys' 64 E2M1 bytes in key order, then four E8M0 codes a key: 68 bytes a key against the FP8 cache's 132). aiter's `k_norm_rope_mxfp4_cache` writes it. vLLM's own scoring stays on its FP8 kernels: the prefill gather decodes each key into the FP8 key and scale aiter's MQA-logits kernel takes (exact), and a Triton paged kernel scores decode rows in place |
| 0023 | The step kernel scores and writes that cache (`index_fp4` in `kv_rec` builds): ATOM's native FP4 index path, addressed through vLLM's block layout. The build follows the model's caches; the FP8 build is byte-identical to `patches_tp8/`'s |
| 0024 | `VLLM_DSV41_MONO_NOFENCE_EVENT=1`: the event behind the target launch is a HIP event without the system-scope memory fence (SGLang's gfx1250 step runs with the same). Off by default. **Not run on a GPU yet** |

`serve.sh` takes `INDEX_DTYPE=mxfp4` (default `fp8`); `tp8_two_node.sh` passes it on and adds this folder with
`NEXT=1`.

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

## What ran (TP4, one host, `patches_tp8/` + 0022 + 0023, the three host switches)

Checks of the cache on one GPU (`../index_cache_check.sh`, half a minute, no server: the store, the gather and both
logits against a torch reference):

| Check | Result |
|---|---|
| aiter's store, at the addresses and with the bytes the step kernel's codec gives (`records.encode_index_fp4`) | byte-equal on 766 of 766 keys (ratio 2 with 32-key blocks, ratio 1 with 64-key blocks) |
| The prefill gather: FP8 key x scale against the MXFP4 key | equal on 2,068 of 2,068 keys |
| aiter's FP8 MQA logits over the gathered keys | max relative error 3.0e-05 |
| The paged decode logits (6 rows a request, per-request and per-row lengths) | max relative error 1.6e-07; -inf past each row's length |

Recall over long contexts (`../recall.py`, 20 questions each, real verification, one `--monokernel` server with
`INDEX_DTYPE=mxfp4`). A wrong key, slot or scale shows here as a record that is not found:

| Check | Keys read | Step kernel's path | vLLM's regular path (`--logprobs`) |
|---|---|---|---|
| 400 records in the prompt (3.3K tokens) | prefill's | 20 / 20 | not run |
| 1,000 records (8.1K tokens) | prefill's | 20 / 20 | 20 / 20 |
| 3,000 records (26.4K tokens) | prefill's | 20 / 20 | 20 / 20 |
| 150 records the model wrote, asked in the next turn | the decode steps' | 20 / 20 | 20 / 20 |

GSM8K (the full test split, `gsm8k.py`, real verification): **1,251 / 1,319 = 94.84%** with MXFP4 index keys.
The FP8 runs before it: 95.83% at TP4 (2026-12-17, the TP4 series) and 95.30% at TP8 (2026-12-18). The FP8 run of
this session, same patches and switches, was stopped by the queue's guard after 220 questions (another user's job
came onto a GPU): 211 of those 220 right, and the MXFP4 run also has 211 of its first 220 right. So there is no
same-session FP8 number for the full split yet, and one run's noise here is several questions (the two FP8 runs
differ by 7, with 21 questions answered differently).

Step times of those two servers, GSM8K traffic (short contexts: the indexer's fixed cost, not its context scan):

| Index keys | Step period (ms) | Target launch (ms) | Statistics lines |
|---|---|---|---|
| FP8 (220 questions) | 2.493 | 2.266 | 81 |
| MXFP4 (the whole run) | 2.314 | 2.088 | 451 |

The FP8 line agrees with the TP4 AgentX runs on FP8 keys (2.500 / 2.263 in `../README.md`).

## Not done

- No AgentX run with MXFP4 index keys, at TP4 or TP8: the numbers above are not interactivity numbers, and the long
  contexts' index scan is not in them. `../index_ab.sh` (one host) and `../tp8_next_queue.sh` (both hosts) run them.
- No full same-session GSM8K pair; no repeat of the MXFP4 run.
- TP8: the MXFP4 build compiles for it (a 281,184 B target launch) and the host tests pass with the kernels sized
  for TP8, but no TP8 server has started with these patches.
- 0024 has not run on a GPU.
- vLLM's regular path scores decode rows of an MXFP4 cache with a Triton kernel, not a tuned one: fine for the steps
  the kernel does not serve at concurrency 1, slower than the FP8 cache's scorer for a server that decodes many
  requests on the regular path.

## Host tests and the run's files

`VLLM_TREE=<a tree with patches_tp8 and these> ../run_tests.sh`: 238 pass with the kernels sized for TP4, and 238 with
`TP=8`.

The GSM8K run, the recall checks and the stopped FP8 run:
[`dsv41flash_mi455x_vllm_tp4_monokernel_c1_mxfp4_index_gsm8k_accuracy_20261219.zip`](../results/dsv41flash_mi455x_vllm_tp4_monokernel_c1_mxfp4_index_gsm8k_accuracy_20261219.zip).
