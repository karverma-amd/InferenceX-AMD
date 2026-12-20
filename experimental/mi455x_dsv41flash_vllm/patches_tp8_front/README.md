# Two orderings inside a layer

Two patches on top of `../patches_tp8/` and `../patches_tp8_next/` (`NEXT=1 NEXT_DIR="$PWD/../patches_tp8_next $PWD"
../tp8_two_node.sh start`). Both switches are off by default, and with them off the step builds are byte-identical to
`../patches_tp8_next/`'s. `../README_TP8.md`'s results use them; `../README.md`'s (TP4) do not yet.
`../patches_tp8_wip/` is a different set on the same base and does not combine with this one. Both patches are merged
into the `main` of [karverma-amd/vllm](https://github.com/karverma-amd/vllm) as
[#24](https://github.com/karverma-amd/vllm/pull/24) and [#25](https://github.com/karverma-amd/vllm/pull/25).

| Patch | Content |
|---|---|
| 0025 | `VLLM_DSV41_MONO_WQKV_EARLY=1`: the 160 column-owner CTAs prefetch the next layer's stage-A weights while the TP sum of the layer's output is in flight, instead of after their attention post (both launches; a cache hint). `VLLM_DSV41_MONO_INDEX_FRONT=1\|2`: on the target launch's indexer layers the index front (the index query, the head weights, their count) runs before the attention's stage C, and C runs while those stores drain; 2 also runs the compressor GEMM past C |
| 0026 | Measurement build: stamps of the indexer's stages (the scorer's start and end, before D), as `../patches_tp8_wip/`'s 0026, on this base |

Both orderings are ports from SGLang's gfx1250 port of the same kernel (its plugin of 2026-12-20). The stages and
their arithmetic do not change; what moves is when a CTA runs them.

## Measured (2026-12-20, TP8 over two hosts, MXFP4 index keys, both orderings with `INDEX_FRONT=2`)

AgentX, concurrency 1, 20 minutes, back to back in one session:

| Run | Interactivity p50 (tok/s) | Interactivity P90 (tok/s) | ITL p50 (ms) | Step period (ms) | Target launch (ms) | Requests / errors |
|---|---|---|---|---|---|---|
| Without the orderings | 1,648 | 1,597 | 0.607 | 2.109 | 1.896 | 183 / 0 |
| With both | 1,663 | 1,608 | 0.601 | 2.094 | 1.883 | 183 / 0 |

On the 182 requests both served, each request is about 1% faster at every input length. The P90 difference is about
what two runs of one build differ by; the per-request comparison is the evidence.

The one-hour run with both (`../README_TP8.md`): p50 1,651, P90 1,595, 537 requests, 0 errors. Accuracy with both, two
runs: GSM8K 1,255 and 1,257 of 1,319 (1,257 without them), `recall.py` 20 of 20 in each of its four checks, no step
failure. Each ordering alone, and the stage profile with them, have not been run.

In SGLang's TP4 runs of the same two changes (its run files): target launch 2.131 to 2.114 ms with both in 20-minute
runs; in short slices 2.234 to 2.212 ms with the first, 2.238 to 2.208 (mode 1) and 2.193 ms (mode 2) with the second.

On the CPU:

- The default builds' hashes are unchanged (MXFP4 index keys: TP4 target `a72c2c181523`, TP8 `f15d8ccd7ddd`; FP8:
  `e07f9c9e2993`, `474a67e21e40`; the draft launch `bf0806d6666e`, `dc583e49d30e`).
- The builds with either switch, with both, and with the stage stamps compile at TP4 and TP8 for the first and the
  last rank, within the scratch bounds. The target launch is about 4 KB longer with the index front (the indexer
  layers' own copy of stage C).
- With the index front, stage C runs over LDS the compressor GEMM and the iquant words also use. The build asserts
  that no two of those regions are live in the same stage (`step.index_front_lds`), and a test holds it to that.
- `VLLM_TREE=<a tree with the three sets> ../run_tests.sh`: 242 pass with the kernels sized for TP4, and 242 with
  `TP=8`.

## To run

```bash
# TP8: the recall checks and GSM8K with both, then a same-session baseline and the 20-minute run with both
tmux new -d -s mi455x_test "STAGES='front_gsm8k run front' ./tp8_next_queue.sh"
# one ordering at a time, and the stage profile with both
STAGES='wqkv ifront1 ifront2 front_profile' ./tp8_next_queue.sh
# TP4, one host
ARMS='mxfp4 front' ./index_ab.sh
```

The queue checks that every rank built the orderings the stage names (the build line of `server.log` says ", the
next layer's stage-A weights prefetched early" and ", index front before stage C (mode 2)").
