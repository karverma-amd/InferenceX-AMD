# Parked: the indexer's row split (not yet measured)

Three patches on top of `../patches_tp8/` (`NEXT=1 NEXT_DIR=$PWD ../tp8_two_node.sh start`; slices `xcheck` and
`split` of `tp8_slices.sh`), from the evening of 2026-12-18. None of the results in `../README_TP8.md` used them.

They are for FP8 index keys and do not apply on top of `../patches_tp8_next/` (the MXFP4 indexer K cache, which came
after and touches the same lines of the scorer and the runner): the split's build refuses `index_fp4`. Whether a row
split is still worth its exchange once the scorer reads MXFP4 keys is a question for a layer profile of that build.

| Patch | Content |
|---|---|
| 0022 | Measurement build: stamps of the indexer's stages (the scorer's start and end, before D) |
| 0023 | `VLLM_DSV41_MONO_INDEX_SPLIT=1`: each verify row's index scores and top-512 come from one rank (a row each for ranks 0–5 at TP8; 2, 2, 1, 1 at TP4), which sends its picks to the others through the receive buffers. Off by default: the default builds are byte-identical |
| 0024 | `VLLM_DSV41_MONO_INDEX_SPLIT=check`: every rank still selects every row, receives the owners' picks and compares them with its own, as sets, on the host |

Why: with 0022's stamps, at TP8 and 340K-token contexts the scorer is the part of an indexer layer that grows with the
context: about 25 µs on layers 2, 8 and 14 (170K keys each) and 60 µs on layer 20 (340K keys), 135 µs a step, against
6 and 13 µs for the selection. It is compute, and every rank does all of it: each rank scores every verify row
against every key.

What ran: one `xcheck` slice (2026-12-19 00:36 UTC). On its five sampled steps every rank's own picks equalled the
owners' for every indexer layer and row (0 of 200 sets differing on ranks 0–5, 0 of 240 on ranks 6 and 7), and the
exchange had no timeout. The slice was cut short: the leader's container was stopped from outside after 70 s of
traffic, and another job was on one of its GPUs, so its step times mean nothing.

Not done: the split itself (`=1`) has not served a token. No speed number, no accuracy run. The host tests pass with
it (230 at TP4 and TP8), and its builds compile for a rank with rows, a rank without and the check build.
