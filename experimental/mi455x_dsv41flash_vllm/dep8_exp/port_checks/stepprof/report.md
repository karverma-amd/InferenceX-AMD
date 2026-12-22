# stepprof: where the regular decode step's time goes (round 2, no GPU)

Nothing here has run on a GPU. Three deliverables: an opt-in step breakdown inside the server
(`VLLM_DSV41_GFX1250_STEP_PROFILE=1`, one patch), a one-layer microbenchmark plus a MegaMoE timing mode
(standalone scripts), and a launch inventory from code reading (section 6).

## 1. What to run in a GPU window

Order: (a) 1 minute, (b) 5-10 minutes on one GPU, (c) a few minutes on four GPUs, (d) one server start.
(a)-(c) need no server and must not share a GPU with one.

### (a) The profiler's device-dependent parts, one GPU, about 1 minute
```
cd /tmp/rb_port/stepprof && ./gpu_check.sh            # GPU=2 ./gpu_check.sh for another GPU
```
Pass: the last line is `RESULT: PASS`. It checks HIP timing events (the span of queued work read without
waiting), that the timers' keys add up to the wall time, that a timed section inside a graph capture does not
synchronize, and that a break called through the class (what a breakable-graph replay does) reaches the
wrapper. It also prints what an idle `torch.cuda.synchronize` costs (a timed section pays two).

### (b) One decoder layer, component by component, one GPU, 5-10 minutes
```
cd /tmp/rb_port/stepprof/microbench
GPU=0 ./layer_bench.sh                                   # rows 6,48,150,192; contexts 4096,32768,131072
GPU=0 ./layer_bench.sh "" --only mhc,linear,shared --rows 150     # a subset (mhc linear shared router attn indexer meta)
```
Output: a progress line a cell, then ONE table (component x switch setting x context; `sync` and `b2b`
microseconds per row count: `sync` = median of calls each followed by a synchronize, `b2b` = 20 calls then one
synchronize, divided by 20), then a projected per-step total for the 40 target layers with all switches off and
with the round-1 switches on, and the list of what the projection leaves out. Also `out/layer_bench.log`,
`out/layer_bench.json`. A failing component is a `FAILED: ...` row, not the end of the run (`TB=1` in the first
argument for tracebacks). Most of the time is the Mega-MHC module build (2-3 minutes) and kernel compiles.

### (c) MegaMoE timing, four GPUs, a few minutes (script timeout 900 s)
```
./mega_moe_repro.sh "TIME=1"                                    # 4 ranks
./mega_moe_repro.sh "TIME=1 NPROC=8 N=6,48,150,192 ITERS=50"    # 8 ranks, two a GPU: the DEP8 expert split
```
Output: `mega time:` lines, one row per tokens-a-rank (6,48,150,192,512,1024), one column per receive bound
(`none`, `exact`, `exact-fresh`, `coarse`), each cell "rank 0 median / slowest rank median" in microseconds.
`exact-fresh` passes a bound aiter has not seen on every call: what `VLLM_MEGA_MOE_RECV_BOUND=1` costs when the
step's rows change every step, which is the case the coarse bound (0036) exists for. Without `TIME=1` the script
is the original correctness check.

### (d) The in-server breakdown: one server start, about 10 minutes to healthy + 5-10 minutes of load
Put `/tmp/rb_port/stepprof/patches/0001-gfx1250-regular-path-a-step-breakdown-...patch` into `patches_dep8/` as
0037, `./dep8.sh sync`, then start as the README does with one more variable (both hosts get EXTRA_ENV):
```
EXTRA_ENV="<the all-five switches> VLLM_DSV41_GFX1250_STEP_PROFILE=1" ./dep8.sh start
O=$(cat runs/dep8/last_run); until curl -sf localhost:8000/health >/dev/null; do sleep 15; done
grep "gfx1250 step profile" $O/node0/server.log | head -20      # per rank: engine timed, installed, "armed after N DP syncs"
# AgentX c256 through the router as usual for 5-10 minutes (AIPERF_EXPERIMENTAL_FAST=1); not a scored run
grep "gfx1250 step profile: rank 0 steps" $O/node0/server.log | tail -8
touch $O/node0/step_profile.dump; ssh $PEER "touch $O/node1/step_profile.dump"     # JSON now (also every 256 steps)
scp "$PEER:$O/node1/step_profile_*.json" $O/node1/ 2>/dev/null
python3 /tmp/rb_port/stepprof/tools/step_profile_report.py $O/node*/step_profile_dp*.json $O/node*/step_profile_engine_dp*.json
python3 /tmp/rb_port/stepprof/tools/step_profile_report.py --max-prefill 0 --max-dp-tokens 1024 --min-decode-rows 100 $O/node*/step_profile_dp*.json
```
What it looks like. At startup, a line a rank:
```
gfx1250 step profile (VLLM_DSV41_GFX1250_STEP_PROFILE=1): DP rank 0 of 8, every 64 steps slots 'gep', detail 2, draft eager False, <N> call sites wrapped, 0 not found; JSON: /out/step_profile_dp0.json (also on SIGUSR1 or `touch /out/step_profile.dump`)
gfx1250 step profile: rank 0 armed after <N> DP syncs (every 64 steps, slots 'gep', an idle device sync <x> us)
```
`0 not found` matters: a non-zero count lists the call sites the installer did not find (their time then lands
in the enclosing key). While serving, every 256 steps one line per class of step from the worker, and one
from the engine process of each rank:
```
gfx1250 step profile: rank 0 steps 1024-1279 piecewise/decode: 120 steps; period 41.20 ms (p90 55.10); in runner 6.30 ms; gpu span 39.80 ms; rows 148 decode (24.7 reqs) + 0 prefill, 192 padded; ms a step: forward.target 3.10, engine.between_steps 2.20, dp_sync 0.91, ...
gfx1250 step profile: rank 0 steps 1024-1279 eager-forced+timers/decode: 4 steps; period 55.00 ms ...; ms a step: moe.mega 14.20 (40x), attn.decode_kernel 9.10 (40x), mhc.seam 4.40 (80x), ...
gfx1250 step profile: engine of DP rank 0, 256 turns: period 41.30 ms (p90 55.00); ms a turn (mean): step 30.10 (of it schedule 0.40, update_from_output 0.30), dummy batch 0.00, DP state sync 9.80 (p50 9.10, p90 15.20)
```
(the numbers above are made up). The report tool prints, per class: rows, period / in-runner / GPU-span p50, the
phases (DP sync; input prep + metadata; target forward; draft step; sampling; runner other; engine), for timed
classes the target forward by component (embedding + Engram, mHC seams, attention Q path / kernel / output,
indexer K+Q / scorer+top-k, router + top-k, MegaMoE, shared expert, glue + tail, captured segments), the ranked
keys with calls a step and microseconds a call, per-layer inclusive milliseconds, and a side-by-side of the
decode-only classes. Its `--selftest` runs on fake data (passes here).

How to read the classes (`<mode>[+timers]/<kind>`; kind = decode | mixed (this rank has prefill rows) | dummy):
- mode `full`: every rank a uniform 6-row decode, the target forward is ONE FULL graph (no Python inside);
  `piecewise`: some rank has a prefill row or a non-uniform request, up to 1,024 padded tokens: 41 captured
  segments with the 40 `_sparse_indexer_and_attn` breaks issued from Python between them; `eager`: some rank
  has more rows than any graph (organic); `eager-forced`: a profile slot. The server log of the last run has
  both `Capturing CUDA graphs (FULL)` and `(PIECEWISE)` progress lines. The class counts give the share of
  each kind of step at c256, which is not known today.
- Untimed classes: keys are HOST time only (a launch returns before the GPU is done); `gpu span` is the step's
  GPU time from two HIP events that nothing waits for; `period - gpu span` is GPU idle. A large host key here
  is host time or a hidden device wait (`.item()`, `.tolist()`, a D2H copy) inside that phase. `engine.*` is
  everything outside the worker process (the engine's scheduling, its own DP state all-reduce, the calls to the
  worker); the engine's own line splits it.
- `piecewise+timers/...`, `full+timers/...` (slot `g`): the step as dispatched, a synchronize around every
  section. PIECEWISE: `indexer.*`, `attn.decode_kernel`, `attn.topk_ragged`, `attn.mqa_other` (the standalone
  inverse RoPE of padded rows) are measured by themselves and `forward.target` is the 41 captured segments
  together. FULL: `forward.target` is the whole graph.
- `eager-forced+timers/...` (slot `e`): the full component split of every layer. Slower than a graph step by
  eager execution and by the timers.
- `eager-forced/...` (slot `p`): forced eager, no timers. `full` vs `eager-forced` = what graph replay saves;
  `eager-forced` vs `eager-forced+timers` = what the timers add.
- The engine's line: `DP state sync` is the engine's own gloo all-reduce every turn (the prefill hold's
  scheduler state rides in it). Every rank waits there for the slowest rank's turn, so on a fast rank it is
  mostly waiting; compare its p50 across ranks with the runner's `dp_sync` key (the second collective a step).

Knobs (all `VLLM_DSV41_GFX1250_STEP_PROFILE_*`): `EVERY` (64; three profiled steps a period), `SLOTS` (`gep`;
`g` alone never forces an eager step), `LOG_EVERY` (256), `RANKS` (`all`, or e.g. `0`: only those ranks time,
log and write; all ranks still vote), `DETAIL` (2; 1 = a layer's components only, fewer synchronizes),
`DRAFT_EAGER` (0; 1 also runs the draft step eager in slot `e` so `draft.*` splits like the target - see risks),
`DIR` (`/out`).

## 2. What was built, and the switch

Patch (one commit on branch `port-stepprof`):
`/tmp/rb_port/stepprof/patches/0001-gfx1250-regular-path-a-step-breakdown-behind-VLLM_DS.patch`. `dep8` moved
while I worked (8c99b7f -> cda50ec, the MegaMoE shared-expert commit); the branch is rebased onto cda50ec and
the patch passes `git apply --check --include='vllm/*' -p1` there. It also applied cleanly on 8c99b7f.

Files changed:
- `vllm/v1/worker/gpu/gfx1250_step_profile.py` (new): the profiler.
- `vllm/v1/worker/gpu/model_runner.py`: one import and one call at the end of
  `GPUModelRunner._init_runtime_state` (`self.step_profile = gfx1250_step_profile.maybe_install(self)`).
- `vllm/v1/engine/core.py`: one import and one call at the end of `DPEngineCoreProc.__init__`
  (`self.step_profile = gfx1250_step_profile.maybe_install_engine(self)`): host timers on the engine's loop.
- `tests/models/deepseek_v41/amd/test_gfx1250_step_profile.py` (new).
No other shared file is touched (not `rocm.py`, not `rocm_aiter_mla_sparse.py`, not `dp_utils.py`).

Switch: `VLLM_DSV41_GFX1250_STEP_PROFILE=1`, default off. Off, `maybe_install` and `maybe_install_engine`
return None before they read the runner / engine: nothing is wrapped, no flag is checked in any forward. The
only C=1 (TP4/TP8 `--monokernel`) code this reaches is the one call returning None in `_init_runtime_state`
(`DPEngineCoreProc` is not built without DP).

How it hooks in (all at load, when on): instance attributes replace methods on the runner (`execute_model`,
`sample_tokens`, `_dummy_run`, `capture_model`, `gather_batch_req_state`, the request-state calls,
`prepare_inputs`, `prepare_attn`, `sample`, `postprocess_sampled`, `shutdown`), the model state, the speculator,
the graph managers, and on every decoder layer of the target and the draft model (layer, mHC ops, Engram,
attention and its parts, indexer, compressor, MoE gate / routed / experts / shared expert); three kinds of
module-level names are replaced (`dispatch_cg_and_sync_dp` in the runner's module, `mhc_pre_delayed_mxfp8` in
the model's, four indexer functions in `rocm_gfx1250_mxfp4_indexer`, `_select_candidate_blocks` in
`sparse_attn_indexer`). Model-level wrappers cost one attribute
read outside a timed step; host-level ones (about 25 a step) read the clock.

Steps and agreement:
- A step is counted by the runner's DP sync (the gloo all-reduce in `dispatch_cg_and_sync_dp`); every rank
  takes part in every one, so the count is the same on every rank. Slots are a function of the count:
  `count % EVERY == 0` -> `g`, `== EVERY//3` -> `e`, `== 2*EVERY//3` -> `p`.
- Eager on all ranks or none: a rank asks for an eager step through the sync's own `cg_mode` vote
  (`need_eager=True`; the smallest mode wins), so the step is eager everywhere whatever the other ranks'
  profilers think. That is the existing mechanism by which one rank's large prefill makes the step eager.
- Which steps are *timed* (and, with `DRAFT_EAGER`, run the draft eager) is agreed in the same collective: each
  rank adds one row to the sync's 7-row tensor carrying (its count, the slot it asks for); a slot counts only if
  every rank sent the same non-zero code, and a rank asks only if every rank voted in the previous sync. So a
  rank that has not armed yet or whose profile stopped costs the others at most one forced eager step, and
  ranks with different counts (cannot happen without a restart) stop for good, all at the same step.
- Arming: at the return of `capture_model` (or the engine's first idle dummy batch). Startup steps are counted
  but neither profiled nor forced.
- Robustness: every bookkeeping call is in a try/except that logs once and stops that rank's profile; the
  wrapped call still runs. The row in the DP sync is kept by a stopped rank (the shapes must match). A timed
  section does not synchronize while a stream is capturing. Refused at startup with a message: pipeline
  parallel, PCP, fault tolerance, elastic EP, microbatching.

Standalone scripts (not in the patch): `/tmp/rb_port/stepprof/gpu_check.{py,sh}`,
`/tmp/rb_port/stepprof/tools/step_profile_report.py`, `/tmp/rb_port/stepprof/microbench/layer_bench.{py,sh}`,
`/tmp/rb_port/stepprof/microbench/mega_moe_repro.{py,sh}` (copies of `dep8_exp/tools/` with `TIME=1`; the
originals are untouched).

## 3. Host tests (no GPU) and what ran dry

```
S=/opt/venv/lib/python3.14/site-packages/vllm; V=/tmp/rb_port/stepprof/vllm
docker run --rm --name rb_port_stepprof_t -v $V/vllm:/v:ro -v $V/tests:/t:ro -e FLYDSL_GPU_ARCH=gfx1250 --cpus 16 \
  --entrypoint bash rocm/vllm-dev:nightly_455_wip__torch__1216_b499 -lc "cp -r /v/. $S/ && cd /tmp && \
  python3 -m pytest -q -p no:cacheprovider --show-capture=no /t/models/deepseek_v41/amd/test_gfx1250_step_profile.py"
```
- The new file: **57 passed** (on 8c99b7f and on cda50ec). The whole folder (COMMON's command) on the
  8c99b7f base: **435 passed, 36 skipped** (base 378 / 36); on the rebased tree (cda50ec): **466 passed, 36 skipped**.
- What the tests cover: the off switch (the runner is neither read nor written, the runner module's dispatch is
  the imported function); slots and vote codes; agreement through the REAL `dispatch_cg_and_sync_dp` with 4 and
  8 threads as DP ranks and a barrier-based all-reduce (same slots and same eager/graph mode on every rank; one
  tensor shape per collective; a late-arming rank; a rank whose profile is killed mid-run; organic eager steps
  unchanged); the timers' exclusive accounting adding up to the period; classes, row counts, aggregation, the
  log lines, the JSON, the trigger file and the dump request; GPU spans from fake events; a bookkeeping failure
  stopping the profile but not the call; the wrappers on real `nn.Module`s (including a call through the class,
  as a replayed break makes); `maybe_install` end to end on a stand-in runner; the engine's timers on a
  stand-in engine; and that every method/attribute name the installer takes hold of exists in this tree's
  sources.
- Dry runs on CPU in the image: `gpu_check.sh --dry` -> `RESULT: PASS`; `layer_bench.sh "" --dry` exits 0 and
  prints its table and projection (tiny shapes, Triton interpreter: MXFP8 linears, shared-expert chain, router
  GEMM, the three native indexer paths really run; aiter/FlyDSL paths, attention kernels, router top-k, the
  unfused mHC chain and the metadata rows print "skipped in dry mode: needs GPU");
  `mega_moe_repro.sh "SELFTEST=1"` passes (bound arithmetic and the table on fake timings);
  `step_profile_report.py --selftest` passes.

## 4. Not verified (everything on a GPU)

- The profiler in a real server: not started once. In particular not verified: that `torch.cuda.Event` timing
  works on this HIP build (gpu_check (a) tests it; on failure the profile of that rank stops with one log
  line); that a forced-eager decode-only step behaves as the organic eager steps do (same code path, but never
  run deliberately with every rank decode-only); the synchronize cost (about 800 timed sections a step at
  detail 2, two synchronizes each; if the idle synchronize is 10-20 us that is 16-32 ms of distortion, which the
  `eager-forced` vs `eager-forced+timers` pair shows - use `DETAIL=1` if it is too much).
- The model's module does not import without a GPU, so the wrappers were tested on stand-in modules plus a
  source check of the names; the real layers' call paths were read, not run.
- `layer_bench.py`'s GPU branches (fused mHC, AITER linear, all attention decode kernels, regular indexer path,
  router top-k, metadata rows) and `mega_moe_repro.py TIME=1`'s timed loop: first run will be on the GPU. They
  are copies of round 1's gpu_check builders, which passed on GPU, with small changes; the window-only
  attention variant is new.
- `DRAFT_EAGER=1`: the draft's eager path runs today only in profile/warmup dummy runs.

## 5. Risks, numerics, what the integrator must know

- Numerics: none with the switch off. On, a forced-eager step computes what an organic eager step computes
  (the graphs replay the same kernels); no cache layout change; accuracy need not be re-measured, but do not
  score a run with the switch on (2 of 64 steps run eager, 2 of 64 are synchronized).
- The switch must be set on BOTH hosts (dep8.sh passes EXTRA_ENV to both): the sync tensor has 8 rows instead
  of 7 on every rank or the first DP sync fails.
- `DRAFT_EAGER=1` is the one place where agreement matters for correctness (a rank running the draft eager
  while others replay a padded graph would give the draft MoE different row counts); it is gated on the
  unanimous slot, off by default, and best left for a second start.
- Timers measure a rank's time inside a collective MoE call including waits for peers; all ranks synchronize
  at the same sections in a timed step, so `moe.mega` is the collective's time, not one GPU's.
- With `RANKS=0` only rank 0 synchronizes; its `moe.mega` then includes less self-inflicted waiting by peers.
- Conflicts: none expected; `model_runner.py` gets 5 lines (an import beside `pcp_manager`, the call after the
  STOCK_TORCH_COMPILE block). If another patch renames a wrapped method, the startup line reports it under
  "not found" and `test_wrapped_names_exist` fails.
- With the new shared-expert-in-the-combine switch of cda50ec on, the shared expert is no longer a separate
  call: `moe.shared_expert` disappears and its time is inside `moe.mega`.
- The wrappers hold the names listed in `test_wrapped_names_exist`; nothing else in the series is touched.
- Expected gain: none by itself; it is the measurement that pending item 5 of the README asks for.

## 6. Launch inventory (code reading only)

From reading the code of branch `port-stepprof` (vLLM paths under `vllm/`) and aiter 0.1.31.post1 under
`/tmp/rb_dive/kernels/vsrc/`. Nothing was traced. Parts A and C were read by a helper agent; I checked the FULL /
PIECEWISE finding against the dispatch code and the last run's log, the eager-break nesting, and the names; the
line numbers and the per-row launch counts are the helper's and are not re-verified. Part B is my own, coarser
reading. Deployment assumed: the "all five" switches, `amd_kernels` off, no `--monokernel`, decode-only step.

### 6.0 Findings that change how the numbers should be read

1. **Layer types** (config.json `compress_ratios`: 0 for layers 0-1, 2 for 2-19, 1 for 20-39; 40 target layers
   + 3 DSpark draft layers). Compressor + compressed KV + own index K cache: layers 2, 8, 14, 20. Indexer:
   2, 8, 14, 20, 24, 28, 32, 36 (24-36 share layer 20's K cache and score only its candidate blocks; 20 writes
   the candidates). The other 30 compressed layers have no indexer and no compressor: they reuse the last
   index source's top-k. Engram: layers 1 and 14.
2. **A step where every DP rank is a uniform 6-row decode replays ONE FULL graph**; PIECEWISE (41 segments, 40
   eager breaks) applies only when some rank has a prefill row or a non-uniform request, up to 1,024 padded
   tokens; above that the step is eager (`v1/worker/gpu/cudagraph_utils.py:557-600`,
   `v1/worker/gpu/dp_utils.py`; the run log has 67 `Capturing CUDA graphs (FULL)` and 85 `(PIECEWISE)` progress
   lines). In FULL mode `eager_break_during_capture` runs inline (`compilation/breakable_cudagraph.py:113-116`).
   The launch counts are the same in both modes; only where they are issued from changes.
3. **Layer 20's candidate selection works at `max_model_len` width every step**: `select_candidate_blocks`
   fills `[rows, 131072]` fp32 block scores over the full width and runs `torch.topk(2048)` over them
   (`model_executor/kernels/attention/dsa/candidate_blocks.py:186-219`); about 78 MB written and sorted at 150
   rows, whatever the context. Not timed anywhere yet; the profiler has it as `indexer.candidates` and layer
   `L20`'s inclusive time.
4. **A Triton MXFP8 linear below 256 rows is 1 launch on a pre-quantized input and 2 on a bf16 one** (the
   in-kernel quant is for 8 rows or fewer; no 32x32-block shape of this model has a tuned row, so 9-255 rows
   take one `_block32_tiled_kernel`; `kernels/linear/mxfp8/rocm_block32_gemm.py:676-684, 912-926, 982,
   1020-1025`). 1 launch: `fused_wqa_wkv` and the shared `gate_up` (MXFP8 from the mHC seam), shared `down_proj`
   (MXFP8 from `silu_and_mul_mxfp8`). 2 launches (quantize + GEMM): `wq_b`, the indexer's `wq_b` (it
   re-quantizes the same `qr`), `wo_b`, layer 0's `fused_wqa_wkv`. `VLLM_DSV41_GFX1250_AITER_LINEAR` does
   nothing below 256 rows.
5. **The draft's SWA metadata is rebuilt eagerly every step** unless `VLLM_DSV41_GFX1250_DRAFT_META=1`
   (`supports_draft_decode_metadata_update`, `amd/rocm.py:512`; the server logs "cannot update draft decode
   metadata in place").
6. **Two CPU collectives a step**, both gloo over TCP across the two hosts: the engine's DP state all-reduce
   (`v1/engine/core.py`, `_has_global_unfinished_reqs`, every turn with the prefill hold) and the runner's
   dispatch sync (7x8 int32). The engine and the worker of a rank are different processes.
7. Not active here: every `akr_*` branch, `self.mono`, the step glue, `mhc_overlap` (CDNA4 only), aiter sparse
   MLA (gfx950 only), `fused_q_kv_rmsnorm_quant` (CUDA only), `dsv4_topk` (gfx950 only).

### 6.A One target decoder layer

"captured" = inside a graph segment (PIECEWISE) or the FULL graph; "break" = in the layer's one eager break
(Python at every PIECEWISE replay; captured too in FULL).

Common to every layer:

| # | What | Kernel | Issued by | Where |
|---|---|---|---|---|
| 1 | attention seam: post-mix + gates + Sinkhorn + collapse + RMSNorm + MXFP8 layer input | aiter `mega_mhc`, 1 launch | `amd/model.py:620-636` -> `amd/mhc.py:300-320` | captured |
| 2 | `fused_wqa_wkv` GEMM on the seam's MXFP8 | Triton `_block32_tiled_kernel` | `amd/rocm.py:1002-1005` | captured |
| 3 | q / kv RMSNorm | Triton `FusedQKVRMSNormKernel` | `attention.py:940-946` | captured |
| 4 | `wq_b` input quantize | Triton MXFP8 quant | `rocm_block32_gemm.py:1050` | captured |
| 5 | `wq_b` GEMM | `_block32_tiled_kernel` | `attention.py:1069` | captured |
| 6 | Q pad + KV RoPE + FP8 quant + SWA cache insert | C++ `_C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert` | `attention.py:1234-1248` | captured |
| 7 | the eager break `_sparse_indexer_and_attn` | - | `amd/rocm.py:1249` | break |
| 8 | decode attention partials, split-K | Triton `_sparse_attn_decode_partial_kernel` | `v1/attention/ops/rocm_aiter_mla_sparse.py:5328` | break |
| 9 | reduce + inverse RoPE | Triton `_sparse_attn_decode_reduce_kernel` | `rocm_aiter_mla_sparse.py:5380` | break |
| 10 | inverse RoPE of rows past this rank's decode rows (padded graph only) | Triton `_inverse_rope_gptj_kernel` | `amd/rocm.py:1568-1578` | break, 0 or 1 |
| 11 | `wo_a`, bf16 | `torch.einsum("tgd,grd->tgr")`: 1 batched GEMM + 0-2 copies (UNCERTAIN) | `amd/rocm.py:1398-1408` | captured |
| 12 | `wo_b` input quantize | Triton MXFP8 quant | `amd/rocm.py:1427` | captured |
| 13 | `wo_b` GEMM | `_block32_tiled_kernel` | same | captured |
| 14 | FFN seam, MXFP8 out | aiter `mega_mhc`, 1 launch | `amd/model.py:691-708` | captured |
| 15 | router gate, bf16 -> fp32 | aiter `tgemm.mm` (untuned shape) | `fused_moe/router/gate_linear.py:381` | captured |
| 16 | top-6 sqrt-softplus | C++ `topk_hash_softplus_sqrt` | `router/fused_topk_bias_router.py:338-364` | captured |
| 17 | MegaMoE compact plan | FlyDSL `tdm_compact_plan` | aiter `mega_moe_gfx1250/stages/dispatch_compact.py:557` | captured |
| 18 | wire quantize to MXFP4 (S1F off) | aiter `dynamic_per_group_scaled_quant` | `stages/base.py:341` | captured |
| 19 | compact dispatch | FlyDSL dispatch over the MoRI arena | `dispatch_compact.py:585-603` | captured |
| 20 | expert GEMM1 + GEMM2 with fused scatter | aiter `fused_moe` -> `_grouped_a8w4_tdm_moe`: 2-5 launches (UNCERTAIN) | `mega_moe_gfx1250/mega_moe.py:553-590` | captured |
| 21 | cross-device barrier | FlyDSL 1-block kernel | `stages/combine_fused.py:263` | captured |
| 22 | combine reduce | FlyDSL reduce | `combine_fused.py:284` | captured |
| 23 | shared `gate_up` on the seam's MXFP8 | `_block32_tiled_kernel` | `deepseek_v4/amd/model.py:260-261` | captured |
| 24 | SiLU-mul + MXFP8 quant | Triton `_silu_and_mul_mxfp8_kernel` | `deepseek_v4/amd/model.py:269` | captured |
| 25 | shared `down_proj` | `_block32_tiled_kernel` | `deepseek_v4/amd/model.py:277` | captured |
| 26 | routed + shared | torch add | `deepseek_v4/amd/model.py:971-984` | captured |

26 launches with rows 11 and 20 at their minimum, 2 of them in the break.

Additions per layer type:

| Layer type | Extra launches | Where |
|---|---|---|
| layer 0 | `expand().contiguous()`; `mhc_pre_delayed` with the broadcast `x` (TileLang op or the torch reference, UNCERTAIN); separate `attn_norm`; bf16 input to `fused_wqa_wkv` (+1 quantize); replaces row 1 (`amd/model.py:553-570, 638`) | captured |
| SWA-only (0, 1) | `torch.zeros` for the empty extra indptr (`rocm_aiter_mla_sparse.py:5164`) | break |
| Engram (1, 14) | `mhc_post_aiter` (the post cannot fold into the seam), `RocmEngram.forward` (NOT READ: `wkv` linear + gate kernels), the seam without a post (`amd/model.py:599-618`) | captured |
| KV + index source (2, 8, 14, 20) | one fork to two aux streams (captured graph edges): `torch.mm` kv_score, `fused_save_compress_norm`, `weights_proj`; after the join `wk`, the natural MXFP4 K store, indexer `wq_b` quantize + GEMM, `fused_indexer_q_rope_quant`: 8 (`amd/rocm.py:1109-1153`) | captured |
| same | fill -1; `_mxfp4_native_paged_logits_kernel`; `_C.top_k_per_row_decode`; ragged pack (`_compute_topk_lens_kernel`, `zeros`, `cumsum`, `_pack_global_topk_ragged_kernel`): 7 | break |
| layer 20 only | `_block_scores_kernel`, `torch.topk`, `_store_candidates_kernel`: +3 (`candidate_blocks.py:196-219`) | break |
| candidate consumers (24, 28, 32, 36) | one fork to one aux stream: `weights_proj`, indexer `wq_b` quantize + GEMM, `fused_indexer_q_rope_quant`: 4 (`amd/rocm.py:1175-1200`) | captured |
| same | fill -1; `_mxfp4_candidate_logits_kernel`; `top_k_per_row_decode`; `_remap_candidate_topk_kernel`; ragged pack x4: 8 | break |
| the other 30 layers | none: the ragged top-k is read from the source's cache (`amd/rocm.py:1615-1625`) | - |

Eager breaks reached (PIECEWISE only): `DeepseekV41ROCMAiterMLAAttention._sparse_indexer_and_attn`
(`amd/rocm.py:1249`), once a layer, 40 a step; the base class's function and `rocm_aiter_sparse_attn_indexer`
are decorated too but run nested inside that break; `DecoderReplayLayers._run_in_graph_break` is not reached
below 768 padded tokens. Segments per PIECEWISE step: 41. FULL: 1.

Host work in a break that is not a launch (PIECEWISE replay): three `torch.empty` for the split-K partials
(`rocm_aiter_mla_sparse.py:5281-5289`), the Python split search `_decode_num_splits` (`:4788-4853`), on index
layers a workspace-manager call and 3-4 `torch.empty` in the ragged pack, on layer 20 the `[rows, 131072]`
`new_empty` and the `topk` results. No `.item()` / `.tolist()` found on the decode path of the break. HIP
events: only on the 8 index layers and only as captured graph edges. `dp_metadata...tolist()` and the MegaMoE
recv bound (`deepseek_v4/amd/mega_moe.py:396-407`) run at capture and in eager steps only; a replayed graph
uses the capture-time bound.

Target totals per decode step (minimum counts for the UNCERTAIN rows, Engram forward and row 10 not counted):

| Layer type | Layers | Launches a layer | In the break |
|---|---|---|---|
| plain compressed | 30 | 26 | 2 |
| layer 0 | 1 | 30 | 3 |
| layer 1 (Engram) | 1 | 28 + Engram forward | 3 |
| KV + index source (2, 8) | 2 | 41 | 9 |
| layer 14 (source + Engram) | 1 | 42 + Engram forward | 9 |
| layer 20 (source + candidate write) | 1 | 44 | 12 |
| candidate consumer (24-36) | 4 | 38 | 10 |
| **sum** | 40 | **1,158** | **145** |

PIECEWISE: 1,013 captured + 145 issued from Python, 41 segments. FULL: all 1,158 captured. Upper end of the
uncertain rows: +120 if `fused_moe` is 5 launches, +80 if the einsum makes 2 copies, +40 if every layer has
padded rows, plus the two Engram forwards.

### 6.B The DSpark draft step and one draft layer (my reading, coarser; counts approximate)

Three draft layers, the same `DeepseekV4DecoderLayer` class as the target's, SWA-only (no compressor, no
indexer), with their own MoE (128 experts, top-3, MegaMoE); 5 query rows a request. `dflash/speculator.py`
`propose` runs the query pass as one FULL graph when a decode graph of that request count was captured (the
normal case), else eagerly.

| When | What | Issued by | Where |
|---|---|---|---|
| before | `prepare_propose`: `observe_verification`, `draft_logits.assign` | `spec_decode/speculator.py:704-720` | eager, every step |
| before | `prepare_dflash_inputs`, one Triton launch (+ pad programs) per draft KV group: input ids, positions, slot mappings, sample indices, temperatures, seeds | `dflash/speculator.py:635-668, 827-1033` | eager |
| before | the dispatch: no collective (it reuses the target's sync); host only | `dflash/speculator.py:689-699` | host |
| before | `_prepare_graph_replay`: `torch.cat` of the 3 aux hidden states into the staging buffer, `num_rejected` copy, slot-mapping fill (or `_precompute_context_kv` for rows past the graph's, when the rank has prefill) | `dflash/speculator.py:249-278` | eager, 3 launches |
| before | **the draft's attention metadata, rebuilt** (`_build_uniform_attn_metadata`): the SWA builder's 8 launches per draft KV group, because the gfx1250 builder cannot update in place | `dflash/speculator.py:731-741` | eager; **moves into the graph with `DRAFT_META=1`** (then only `_map_kernel_block_tables`) |
| graph | `_prepare_graph_forward`: `combine_hidden_states` (`main_proj` 15360->5120 MXFP8 linear: quantize + GEMM, `main_norm`), `_precompute_context_kv` (`context_wkv_proj` linear, then per layer `kv_norm` + the fused KV RoPE insert) | `dflash/speculator.py:229-247`, `amd/dspark.py:224-280` | FULL draft graph, about 10 |
| graph | embedding (2), `repeat` to 4 hc copies (1) | `amd/dspark.py:296-311` | FULL draft graph |
| graph | 3 draft layers: each the target's common rows 1-26 of 6.A with SWA-only attention (+1 `zeros`), i.e. 2 seams, 3 GEMMs + 2 quantizes on the Q path, KV insert, 2 split-K attention launches, `wo_a`, `wo_b`, router + top-3, MegaMoE (6-9 launches), shared expert (3) | `amd/model.py:464-749` | FULL draft graph, about 27 a layer |
| graph | tail: `mhc_post`, `hc_collapse` | `amd/dspark.py:327-339` | FULL draft graph, 2 |
| graph | sampling: gather the sampled rows, `head_norm` + LM head over `5 x requests` rows (aiter `gemm_a16w16`, 129,280 wide), then 5 sequential Markov steps, each `markov_embed` + `markov_bias` + Gumbel sample + store (UNCERTAIN whether `ops/fused_markov.py` takes them in one launch on gfx1250 without `--monokernel`) | `dspark/speculator.py:263-362`, `amd/dspark.py:445-506` | FULL draft graph, about 3 + 20 |
| after | store the drafts into the request states; `set_draft_tokens` | `model_runner.py` `sample_tokens` | eager, 1-2 |

Draft total: about 120 launches in the FULL graph, about 5 + 8 x (draft KV groups) eager before it. The three
draft switches (all off by default, `amd/gfx1250_draft.py`): `DRAFT_META` moves the metadata build into the
graph; `DECODE_META` cuts the SWA metadata of every group from 8 launches to 1-2 for the target too (6.C row
9), where the slot mapping and the decode token count have the same length; `DRAFT_MOE_CONFIG` registers
grouped-GEMM tile rows for the 16-experts-a-rank draft MoE (changes row 20's kernel shape, not the count).
With `VLLM_DSV41_GFX1250_STEP_PROFILE_DRAFT_EAGER=1` the profiler measures this split on a GPU.

### 6.C Per-step work outside the layers (one rank)

Before the forward, eager, every step, in FULL and PIECEWISE alike:

| # | What | Kernel / kind | Issued by | Count |
|---|---|---|---|---|
| 1 | the engine's DP state sync (carries the prefill hold's scheduler state) | gloo all-reduce over TCP | `v1/engine/core.py` `_has_global_unfinished_reqs` | 1 |
| 2 | graph dispatch + DP padding | gloo all-reduce, 7x8 int32 | `dp_utils.py:71-80` | 1 |
| 3 | staged block-table writes; zero new KV blocks | `_apply_write_kernel`; H2D + `_zero_kv_blocks_kernel` | `model_runner.py` `execute_model` | 0-1 each |
| 4 | MoE padding mask | `fill_` | `prepare_inputs` | 1-2 |
| 5 | `idx_mapping`, `cu_num_logits`, `query_start_loc` | H2D memcpy | `prepare_inputs` | 3 |
| 6 | logits-row mapping; positions + seq_lens; input ids from sampled + drafts | 3 Triton kernels | `prepare_inputs` | 3 |
| 7 | block tables and slot mappings, all 11 KV groups in one launch each | `_gather_block_tables_kernel`, `_compute_slot_mappings_kernel` | `prepare_attn` | 2 |
| 8 | replay-start upload; token-to-request map | device copy; Triton | `nvidia/model_state.py:416-421` | 2 |
| 9 | **SWA metadata, per SWA KV group**: `torch.ge`, zero fill, `_compute_swa_indices_and_lens_kernel`, `_count_valid_row_entries_kernel`, `cumsum`, `_compact_dense_row_to_ragged_kernel`, 2 `copy_` | 8 launches a group | `amd/rocm.py:545-618` | 9 groups x 8 = **72** |
| 10 | compressed-KV metadata | 3 launches | `sparse_mla.py:221-236` | 3 |
| 11 | indexer metadata | 7 + 4 on the uniform branch; about 27 when the graph has padded requests | `indexer.py:1300-1368` | 11 or about 27 |
| 12 | compressor ring metadata | `_ring_slot_mapping_kernel` | `compressor.py:148` | 1 |
| 13 | Engram lookback window | `_gather_lookback_kernel` | `nvidia/model_state.py:357` | 1 |

About 97 launches before the forward, 88-89 of them attention metadata (the profiler's `prep.attn_metadata`).
`VLLM_DSV41_GFX1250_DECODE_META=1` would cut row 9 to 18 or 9, in FULL mode only.

Inside the graph, outside the layers: embedding (2), image / lookback masks (3), `_hash_ids_kernel` (1), the
Engram hash gather if the tables are head-shared (0-1, UNCERTAIN), `_engram_lookup_kernel` x2, the DSpark aux
states after layers 36-38 (`mhc_post_aiter` + `mean` each: 6; this repeats the post-mix the next seam also
does), final post-mix + HC collapse + norm (3), output copies to persistent buffers in FULL (4): 17-22.

After the forward (`sample_tokens`), eager, every step: logits-row gather (1), LM head about 150 x 129,280
(aiter Triton `gemm_a16w16`, 1), draft token / position gathers (2), synthetic rejection (4 kernels), sampled /
rejected and drafted / verified counts (7), the async output (4 D2H copies to pageable memory, event record),
request-state update and draft store (2): 18 launches + 4 D2H.

### 6.D Totals per decode step, one rank

| | PIECEWISE | FULL |
|---|---|---|
| target layers, captured | 1,013 | 1,158 |
| target layers, issued from Python in breaks | 145 | 0 |
| graph segments | 41 | 1 |
| outside, captured | 17-18 | 21-22 |
| outside, eager before the forward | about 97 | about 97 |
| outside, eager after the forward | 18 + 4 D2H | 18 + 4 D2H |
| draft step | about 120 in its FULL graph + about 5 + 8 a draft KV group eager | same |
| CPU collectives | 2 gloo all-reduces over TCP | 2 |
| **issued from Python each step** | **about 270-290** | **about 125-145** |
| **replayed from graphs** | **about 1,150** | **about 1,300** |

So a decode step is about 1,400 launches a rank, of which 125-290 are issued from Python. At 11 ms a step
that would be 8 us a launch; at 40 ms, 28 us.

### 6.E UNCERTAIN, and what settles each

| Item | What settles it |
|---|---|
| launches inside `fused_moe` / `_grouped_a8w4_tdm_moe` (2-5 assumed) | reading `aiter/ops/flydsl/grouped_moe_gfx1250.py:802-1925`, or a kernel trace of one MoE call |
| `RocmEngram.forward` (layers 1, 14) | reading `amd/engram.py`, `common/engram.py` |
| layer 0's `mhc_pre_delayed` with `x`: TileLang op or the torch reference (dozens of launches) | `python -c "import tilelang"` in the image |
| `torch.einsum` for `wo_a`: copies | a kernel trace |
| `torch.topk(2048)` over `[rows, 131072]` on layer 20: count and time | the profiler's `indexer.candidates` |
| C++ ops taken as 1 launch each (`fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert`, `top_k_per_row_decode`, `topk_hash_softplus_sqrt`, `fused_save_compress_norm`, the K store, `fused_indexer_q_rope_quant`) | their source is not under `vllm/`; kernel trace |
| whether FULL capture goes through the breakable wrapper (decides the shared expert's aux stream) | `run_fullgraph` |
| share of FULL / PIECEWISE / eager steps at c256 | the profiler's class counts |
| whether the 4 D2H copies to pageable memory block the step thread | the profiler's `sample_tokens.other` host time |
| part B's counts, the Markov steps' path on gfx1250 | `DRAFT_EAGER=1`, or reading `ops/fused_markov.py` |
| line numbers in 6.A / 6.C | the helper's; spot-check before quoting |
