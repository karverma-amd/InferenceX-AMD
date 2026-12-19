# Not in use: the indexer's row split, the one-launch output path

Five patches on top of `../patches_tp8/` and `../patches_tp8_next/` (`NEXT=1 NEXT_DIR="$PWD/../patches_tp8_next $PWD"
../tp8_two_node.sh start`; stages `splitcheck`, `split`, `split_gsm8k`, `onestream` of `../tp8_next_queue.sh`). Both
switches are off by default, and with them off the step builds are byte-identical to `../patches_tp8_next/`'s. No
result in `../README_TP8.md` or `../patches_tp8_next/README.md` used them; one profile slice there used 0026's stamps.

| Patch | Content |
|---|---|
| 0025 | `VLLM_DSV41_MONO_ONE_STREAM=1`: a step's results (widened), its STOP area and its stamps leave in one Triton launch on the step's own stream, into page-locked host memory, instead of an add and two copies on a side stream |
| 0026 | Measurement build: stamps of the indexer's stages (the scorer's start and end, before D) |
| 0027 | `VLLM_DSV41_MONO_INDEX_SPLIT=1`: each verify row's index scores and top-512 come from one rank (a row each for ranks 0–5 at TP8; 2, 2, 1, 1 at TP4), which sends its picks to the others through the receive buffers |
| 0028 | `VLLM_DSV41_MONO_INDEX_SPLIT=check`: every rank still selects every row, receives the owners' picks and compares them with its own, as sets, on the host |
| 0029 | The split with MXFP4 index keys too (it is in the scorer's bounds, not in the key format) |

## The row split (2026-12-19, TP8 over two hosts, MXFP4 index keys)

Why it was tried: every rank scores every verify row against every key of the context on layers 2, 8, 14 and 20, the
same work eight times, and the index stages are about 220 µs of a step (`../patches_tp8_next/README.md`).

| Run | Interactivity p50 (tok/s) | Interactivity P90 (tok/s) | ITL p50 (ms) | TTFT p50 (ms) | Step period (ms) | Target launch (ms) | Requests / errors |
|---|---|---|---|---|---|---|---|
| Without the split (`../patches_tp8_next/`, same session) | 1,649 | 1,588 | 0.610 | 146 | 2.113 | 1.903 | 183 / 0 |
| `VLLM_DSV41_MONO_INDEX_SPLIT=1` | 1,604 | 1,540 | 0.623 | 147 | 2.180 | 1.962 | 183 / 0 |

AgentX, concurrency 1, 20 minutes, the three host switches, synthetic acceptance 3.51. **The split is slower: 59 µs
more a target launch.** What a rank saves in scores it more than loses waiting for the other ranks' picks. Where in
the layer the time goes is not measured: no layer profile of the split build was taken.

The check build ran first (a 3-minute slice): on all 8 ranks none of the pick sets compared with their owners'
differed (up to 720 a rank), with no timeout in the exchange. No accuracy run was made with the split.

## The one-launch output path

On one GPU (a unit check outside the server) the launch's stores arrive in page-locked memory and its widened results
equal the add's; it costs 14.1 µs of host time a call against 11.3 µs for the add and the two copies. It has not
served a token: its 20-minute run was stopped as it started, because the hosts were needed by someone else. The host
waits 1.49 ms a step for the previous target launch (`../patches_tp8_next/README.md`), so no gain is expected from it.

## Host tests and the runs' files

`VLLM_TREE=<a tree with the three sets> ../run_tests.sh`: 242 pass with the kernels sized for TP4, and 242 with `TP=8`.

| Run | Files |
|---|---|
| The check slice and the split's AgentX run | [`dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_mxfp4_index_row_split_agentx_20min_20261219.zip`](../results/dsv41flash_mi455x_vllm_tp8_two_node_monokernel_c1_mxfp4_index_row_split_agentx_20min_20261219.zip) |
