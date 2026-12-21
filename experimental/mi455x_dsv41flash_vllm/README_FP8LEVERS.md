# fp8 levers toward P90 1,660 (branch `gfx1250-mono-tp8-fp8levers`)

A staging branch for the optimizations that push the TP8 C1 P90 interactivity from today's **1,595** (one hour, fp8
KV, `README_TP8.md`) toward **1,660**, all on the **fp8** KV cache we already serve (no bf16 / fp4 KV switch). It is
cut from the working branch tip (the two layer orderings, `patches_tp8_front/`, the 1,595 result) and adds the fp8
levers on top, each off by default so the baseline is byte-identical until a switch is set.

This file is for running on either host while the cluster goes on and off: run the **baseline** first (it is the
`README_TP8.md` setup, known good), then each lever as a short A/B against it, and fold the ones that win back into
the working branch with the notes at the end.

- Working branch (baseline): `gfx1250-mono-tp8-front` — the 1,595 result, patches `patches_tp8_front/`.
- This branch: `gfx1250-mono-tp8-fp8levers` — adds `patches_tp8_fp8levers/` (0026+).
- SGLang source these are ported from (read-only, on B09-1/B09-2): `/data/billhe12/dsv41_helios/mono_noshpf/plugin/sgl_amd_mono/deepseek_v41/gfx1250/` — `plan/width_plan.py` (the `KNOBS` table and `plan/WIDTH_PLAN.md`), `kernels/attention.py`, `kernels/step.py`.

## The levers, and which apply to fp8

Each is a **bit-identical** c1 reorder in the same family as the two we already merged (`wqkv_early` = PR #24,
`idx_front` = PR #24): same math, same LDS, same order — only *when* work is issued changes. The gating below is read
straight from SGLang's `plan/width_plan.py` / `kernels/step.py`.

| Lever | SGLang knob | fp8? | Gating (SGLang) | What it moves | Est. P90 | Status |
|---|---|---|---|---|---|---|
| **prime_draft** | — (ours) | **yes** | `ROUND=2` (reuses the existing flag) | a request's first round runs the kernel's draft launch, not the eager DSpark proposal (~2.5 ms GPU that contends with the first target step) | +15–20 | runner **done** (patch 0026); proposer hook + aux contract **TODO (needs GPU recall)** |
| **router_fast** | `YF_ROUTER_FAST` | **yes** | one pass (TR≤8), rtk top-k, `not sgs/x8g/b6` — no KV-dtype gate | the c1 FFN Sinkhorn CTA sums the NL1 `mix_l1` blocks itself (no shared-UG wait); the 15 shared CTAs prefetch weights before their x8 wait | part of +10–15 | **spec'd, port TODO** |
| **x8_row** (shug_split) | `YF_X8_ROW` | **yes** | one pass (TR≤8), `not sgs/x8g/b6` — no KV-dtype gate | the c1 `x8_self` issues iteration 0's `x1`/`nw` loads with the rstd partials, one round-trip past the owners' flags (the load-overlap core). The publisher-row-first reorder is deferred — our publish-CTA layout differs from SGLang's | part of +10–15 | **coded (patch 0027, `VLLM_DSV41_MONO_X8_ROW`), host tests 242 pass TP4 + TP8 (B09-2); GPU recall pending** |
| **idx_sel** (index trim) | `YF_IDX_SEL` (1/2) | **yes** | `MT==1`, no index rank split, `TRI≤8` — no KV-dtype gate | the selection's score-independent reads moved before the SCORE handoff; (2) group counts read from the counted data | +15–25 | **spec'd, port TODO** |
| ~~d_early~~ | `YF_D_EARLY` | **no** | `_d_early`: `kv_fp4_of(c)` — **FP4 KV only** | staged-key D path (ids under the kv poll) | 0 on fp8 | **excluded** — no-op on our fp8 cache; only pays off if KV moves to fp4 |

**Why `d_early` is out:** in `kernels/attention.py:_d_early`, `on = "dearly" in c and kv_fp4_of(c) and not (AP or
D1P or D1E)`. `kv_fp4_of` is true only for an FP4 KV cache (or the staged-record path); on `--kv-cache-dtype fp8` it
is false, so the `dearly=1` kwarg resolves to a no-op. The fp8 D path (`_kg_rows_wave` + gathers) is a different
structure; an fp8 analogue would be new, un-proven work, not a port. So the fp8-portable set is **router_fast +
x8_row + idx_sel + prime_draft**.

## 0. Setup (both hosts)

Image `rocm/vllm-dev:nightly_455_wip__torch__1216_b499`, model `/data/DeepSeek-V4.1-Flash`, this folder at the same
path, key-based ssh leader→follower. Host settings after a reboot / before a run:

```bash
sudo modprobe amdgpu gpu_recovery=0 halt_if_hws_hang=1 mtype_local=0 noretry=1 no_system_mem_limit=Y
sudo sysctl -w kernel.numa_balancing=0
sudo cpupower frequency-set -g performance
```

Get this branch's patches onto both hosts (the scripts apply them to the image's vLLM at container start):

```bash
git checkout gfx1250-mono-tp8-fp8levers
./tp8_two_node.sh sync      # scripts + all patches_tp8* folders to the follower
./tp8_two_node.sh check     # idle GPUs, settings, the pod's 8 accels, image, mesh port
./tp8_two_node.sh fabric    # cross-host peer memory smoke
```

## 1. Baseline (do this first, on each machine)

Identical to `README_TP8.md` — the two orderings, MXFP4 index, fp8 KV. This is the 1,595 number to beat.

```bash
# TP8, two hosts, 20 min (A/B reference); FAST=0 for the full hour
tmux new -d -s mi455x_test "STAGES=front ./tp8_next_queue.sh"
tail -f runs/tp8/next_*/front/bench.out | grep --line-buffered -E "intvty|done="
```

```bash
# TP4, one host (for a machine with 4 GPUs): the same build, single node
tmux new -d -s mi455x_test "ARMS=front ./index_ab.sh"
tail -f runs/index_ab_*/queue.log
```

Record `interactivity p50 ... P90 (p10 of the requests) ...` — that is the baseline for every lever below.

## 2. Each lever as an A/B (validate, then measure)

**Always validate correctness before a perf run** — these are bit-identical by construction but that is proven only
on a GPU. Run recall + GSM8K first; a wrong reorder shows up as a recall miss or a GSM8K drop, not a crash.

```bash
# correctness (single host, ~15 min): recall's 4 checks (expect 20/20) + full GSM8K (expect ~1,257/1,319)
curl -fL -o gsm8k_test.jsonl https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
RECALL=1 GSM8K=$PWD/gsm8k_test.jsonl ARMS='<arm>' ./index_ab.sh
```

```bash
# perf, TP8 20 min, baseline vs the lever back to back:
tmux new -d -s mi455x_test "STAGES='front <stage>' ./tp8_next_queue.sh"
```

The per-lever switch / stage once ported (reuse the same pattern as `front`):

| Lever | TP4 `index_ab.sh` arm | TP8 `tp8_next_queue.sh` stage | Switch set on top of `front` |
|---|---|---|---|
| prime_draft | `front_prime` | `front_prime` | `VLLM_DSV41_MONO_ROUND=2` (instead of `=1`) |
| router_fast | `front_rfast` | `front_rfast` | `VLLM_DSV41_MONO_ROUTER_FAST=1` |
| x8_row | `front_x8row` | `front_x8row` | `VLLM_DSV41_MONO_X8_ROW=1` |
| idx_sel | `front_idxsel` | `front_idxsel` | `VLLM_DSV41_MONO_IDX_SEL=2` |

(The arms/stages are added to `index_ab.sh` / `tp8_next_queue.sh` as each lever lands — same shape as the existing
`front` arm, which sets `WQKV_EARLY=1 INDEX_FRONT=2` on top of the MXFP4 patches.)

## 3. What is on the branch now

- `patches_tp8_fp8levers/0026-*.patch` — `StepRunner.prime_draft`: the kernel's draft launch for a request's first
  round (the runner half). It does nothing until the proposer hook calls it (see TODO below); the default build is
  unchanged, so the baseline above is byte-identical.
- `patches_tp8_fp8levers/0027-*.patch` — `x8_row` (`VLLM_DSV41_MONO_X8_ROW`, default off): the c1 shared CTAs' `x8_self`
  issues iteration 0's `x1`/`nw` loads with the rstd partials. Host tests: 242 pass at TP4 **and** TP8 on B09-2 (the
  default build is byte-identical; the `x8_row` build is valid, within scratch). **GPU recall still pending** — run the
  §2 recall + GSM8K before any perf. Load-overlap core only; the publisher-row-first reorder is deferred.
- Baseline patches unchanged: `patches_tp8/` (0001–0021), `patches_tp8_next/` (0022–0024), `patches_tp8_front/`
  (0025 orderings, the stamp build).

## 4. Remaining work per lever (for the GPU-available session)

**prime_draft hook** (`vllm/.../gfx1250/seam.py`, `vllm/v1/worker/gpu/spec_decode/dspark/speculator.py`):
- Parse `ROUND` as a mode: `1` = today's round-fill, `2` = round-fill **+** prime.
- In `DSparkSpeculator.propose`, when `seam.drafts()` returns `None` (a prefill/first-round batch) and `ROUND==2`,
  call a new `seam.prime(input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
  num_sampled, last_sampled, temperature, seeds)` **before** `super().propose(...)`; on any `MonoUnsupported` /
  mismatch return `None` and fall back to the DFlash eager path (baseline-safe).
- `seam.prime` maps the request's kernel tables from `attn_metadata[prefix].block_table` (as `seam._check_inputs`
  already reads them), anchors row 0 at the last prefilled position, and calls `runner.prime_draft(...)`.
- **The aux contract is the correctness risk.** `runner._prime_aux` expects `[rows, 3*HID]` fp32 = the three CTX_TAPS
  layers' (NL-4..NL-2) input residual, mean-pooled over the four hc streams. vLLM's `aux_hidden_states` are the
  tapped layers' outputs; confirm the orientation + hc-mean on a device with `recall.py` before trusting it (the
  runner docstring flags this). Do **not** ship prime on until recall is 20/20 and GSM8K matches baseline.

**router_fast / x8_row / idx_sel** (kernel reorders, mirror PR #24's pattern):
- Add the switch (`VLLM_DSV41_MONO_ROUTER_FAST` etc.) to `runner.layer_orderings`-style env reads → `step.build`
  kwargs → the stage predicate, exactly as `wqkv_early` / `index_front` already do.
- Port the reorder from SGLang: `router_fast` from `kernels/step.py:_rfast` + the FFN front it guards; `x8_row` from
  `kernels/step.py:_x8row`; `idx_sel` from `kernels/step.py` (ISEL, ~lines 1892–2230) and the index selection reads.
- Add a host build-identity test (default off ⇒ byte-identical ISA, like
  `test_the_two_layer_orderings_are_builds_of_their_launches`) so the baseline is provably unchanged.
- Validate on a GPU (recall 20/20, GSM8K ≈ baseline), then the 20-min A/B.

## 5. Merge back into the working branch

For each lever that wins its A/B (P90 up, recall 20/20, GSM8K unchanged):

```bash
# in /data/karverma_mi455/vllm455
git checkout gfx1250-mono-tp8-front
git cherry-pick <the lever's commit(s) from gfx1250-mono-tp8-fp8levers>
# regenerate its patch into patches_tp8_front/ (next number after 0026) and add its arm/stage:
git format-patch gfx1250-mono-tp8-front~1..gfx1250-mono-tp8-front -o <...>/patches_tp8_front --start-number <n>
```

- Keep the default **off** so the merge is byte-identical until the switch is set; the 242 host tests must still pass
  at TP4 and TP8 (`run_tests.sh`, `TP=8 run_tests.sh`).
- Open a PR on `karverma-amd/vllm` continuing the #1–#25 series (#26 = prime_draft, then the reorders), each with its
  A/B numbers in the description.
- Update `README_TP8.md`'s result table and the patch list once the combined run beats 1,595.

## Commit / push identity

```bash
GH_CONFIG_DIR=/data/karverma_mi455/gh \
GIT_AUTHOR_NAME=karverma-amd GIT_AUTHOR_EMAIL=karverma-amd@users.noreply.github.com \
GIT_COMMITTER_NAME=karverma-amd GIT_COMMITTER_EMAIL=karverma-amd@users.noreply.github.com \
git -c credential.helper='!gh auth git-credential' push
```
