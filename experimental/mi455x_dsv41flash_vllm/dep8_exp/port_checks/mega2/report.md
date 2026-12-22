# mega2: MegaMoE on gfx1250, round 2 (shared expert, S1F at EP8, what else ATOM's driver does)

Nothing here ran on a GPU. Host tests pass (409 passed, 36 skipped on the whole folder; base 378/36). One commit
on `port-mega2` (from `dep8`), patch: `/tmp/rb_port/mega2/patches/0001-MegaMoE-on-gfx1250-the-shared-expert-in-the-combine-.patch`.

## Switches (all default off; with them off the call into aiter has the same recipe and arguments as today)

| Switch | What it does | Launches a layer |
|---|---|---|
| `VLLM_MEGA_MOE_SHARED_ADD=1` | The combine adds the shared expert's output (`shared_add=`, `shared_ready=` on the side stream), as ATOM does | -1 (the add) |
| `VLLM_MEGA_MOE_MAX_TOKENS=N` | Arena of N tokens a rank instead of `--max-num-batched-tokens`; wider steps run as several MegaMoE calls, the same number on every rank. This is what makes S1F launchable at 8 ranks | 0 by itself; with `AITER_MEGA_S1F` on: -3 |
| `VLLM_MEGA_MOE_DECODE_MAX_TOKENS=N` | Second small arena for steps where no rank has more than N tokens | 0 (a different plan kernel variant) |
| `VLLM_MEGA_MOE_PLAN_PREFETCH=1` | Compact plan launched after the router, before the shared expert. Needs SHARED_ADD, compact dispatch, `AITER_MEGA_S1F=0` (refused otherwise) | 0 (overlap only) |
| `VLLM_MEGA_MOE_COMBINE_WIRE=fp4\|fp8` (+ `_MIN_TOKENS`, default 2048) | Quantized return trip on wide steps | 0 |
| `VLLM_MEGA_MOE_PLAN_LDS_LIMIT` | Overrides the LDS limit of the new startup check | - |

Launch count of the FFN a layer, from reading the code (not counted on a GPU): router 2, shared expert 3, add 1,
MegaMoE with S1F off 8 (plan, quant, dispatch, row scatter-copy, GEMM1, GEMM2, cross-device barrier, reduce) = 14.
SHARED_ADD: 13. S1F on: MegaMoE is 5 (plan with the quant, stage-1 kernel, GEMM2, barrier, reduce) = 10 with both.
Over 41 layers that is 574 -> 410 FFN launches a step, plus the same change on the draft layers.

**Turn on first:** `VLLM_MEGA_MOE_SHARED_ADD=1` alone (smallest change, numerics unchanged by aiter's statement).
**Second:** S1F: drop `AITER_MEGA_S1F=0` from `EXTRA_ENV` and add `VLLM_MEGA_MOE_MAX_TOKENS=16384` (keep `MAX_BATCHED=32768`).
Then A/B `VLLM_MEGA_MOE_DECODE_MAX_TOKENS=1024` (with S1F off and on), and `VLLM_MEGA_MOE_PLAN_PREFETCH=1` (S1F off only).
The combine wire is not recommended: ATOM's own recipe notes say within +-2%, no gain, and it changes numerics.

## 1. Shared expert

(a) `shared_add` / `shared_ready`: supported by aiter 0.1.31 in our image (`MegaMoEGfx1250.forward`, the fused combine
has an `add_shared` reduce variant for every wire). ATOM uses exactly this on its MoRI v2 path
(`FusedMoE.forward_maybe_comm_fused` -> `MoriV2ModularKernel.forward`). Implemented:
`DeepseekV4MoE._forward_mega_moe_shared_add`. Order: (side-stream event) -> router -> optional plan prefetch ->
shared expert (on the side stream under the same conditions as today: events exist, tokens <=
`VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD`, not `akr_serial_shared`, not inside a breakable capture) -> routed call
with the rows and the event. Inside a capture it is one stream, shared first. The shared expert is still called with
the same tensor object, so 0031's MXFP8 layer input (carried as an attribute on it) is still read. A shared output
that is not bf16 [tokens, hidden] falls back to the plain add with one log line.

(b) Shared expert as a LOCAL_REPLICA local expert (49 a rank, top-7): **not implemented; our aiter lacks it at EP8.**
- `dsv41_flash_tuned_grouped_fmoe.csv` has fp4 rows for 24, 48, 96, 97 (= EP4 + shared) and 192 experts a rank. None
  for 49: the lookup misses and every bucket runs 64/64 tiles, decode included (48 has 16 up to 512, 32 at 1024).
- `_S1F_MAX_RECV_BY_SHAPE` has (2,7) and (4,7), not (8,7): S1F would stop above a receive bound of 4096.
- vLLM side: the constructor refuses it on gfx1250, and the shared expert would have to be requantized MXFP8 -> MXFP4
  (`load_shared_expert` exists for gfx950); that changes numerics for every token.
- It would need: 49-expert rows tuned on GPUs (or 48's rows copied, as 0036 does for the draft; untuned), an
  `AITER_S1F_MAX_RECV` override, and an accuracy run. Gain over (a): the shared expert's 3 launches.
Aside: aiter's S1F defaults (`AITER_S1F_SHARED_FIRST=1`, `AITER_PLAN_SHAGG=1`) assume the last local expert is that
shared expert. With our 48 routed experts they only reorder and count differently; 16 tokens a rank computed correctly.

## 2. S1F at EP8

**The hardware exception is expected with two ranks on a GPU, and is not evidence against 8 GPUs.** From the log
(`dep8_exp/tools/out/mega_last.log`) and the kernel source:
- The kernel is the 64-row variant (`t64x256x256 ... b3`), 512 workgroups x 133,888 B of LDS. Two fit a CU
  (267,776 of ~327,680 B); a second rank's 512 cannot be resident beside them.
- Its design note: "a consumer waits only on producers (of any rank), which are the lowest block ids of an
  all-resident grid; every spin has a limit that traps" (`s_trap 2`; flag poll limit 2^22 polls).
- A consumer's first GEMM1 item is static. At 1,024 tokens a rank every expert gets about 128 rows from all 8
  sources, so every one of the first rank's 512 workgroups waits on the co-tenant's flags, none exits, the
  co-tenant's producers never get a slot: deadlock until the poll limit traps.
- The log shows exactly that signature: four exceptions, one per GPU (GPU index 3, 2, 1, 0), not eight.
- At 16 tokens an expert gets about 2 rows, most tiles have none from the co-tenant, those workgroups finish and
  free slots. That is my explanation of why 16 passed; it is inferred, not observed.
- EP4 at 1,024 passed on the 128-row variant (bound 4096). The 64-row variant with 8 sources has not run on our
  GPUs with one rank a GPU. aiter's own comment in this image quotes EP8 measurements (1014 vs 1207 us a layer at
  8192 tokens a rank), which is the only evidence for it. `gpu_check.sh "N=512,2048 SMALL=1024"` runs the 64-row
  kernel at one rank a GPU on 4 GPUs.

**Correction to `s1f_ep8.md`:** "any `MAX_BATCHED` <= 24576" is not right. A wide prefill step uses up to 16 plan
blocks, and when the arena's routes / blocks <= 8192 the plan adds a route table: 20480 tokens a rank needs 339,968 B
(15 blocks). At 8 ranks: 16384 -> 290,816 B worst (12 blocks), 18432 -> 313,056, 20480 over, 22528-25173 fit, 32768 ->
418,816. I compiled the plan for gfx1250 on CPU and read 222,208 and 290,816 B from the launch op; my arithmetic
matches both.

**Made usable two ways; I recommend the first.**
1. `VLLM_MEGA_MOE_MAX_TOKENS=16384` (implemented). No aiter change, keeps every tuned tile, same arena as ATOM's
   recipe (3.6 GiB a rank instead of 7.2). Steps with more than 16384 tokens on some rank run as 2 MegaMoE calls a
   layer, laid out from the DP group's counts so all ranks make the same calls; a rank with no rows left sends one
   zero row. Without DP counts such a step is refused. Launcher: in `EXTRA_ENV` remove `AITER_MEGA_S1F=0`, add
   `VLLM_MEGA_MOE_MAX_TOKENS=16384`.
2. The aiter backport, applied only when asked. `git apply --check` passes against the image's aiter. Put the patch
   in `$PATCHES_DIR/aiter/` (in `/patches` itself the vLLM loop's `--include='vllm/*'` silently skips it) and add
   after the existing patch loop in `dep8_serve.sh`:
   ```
       if [ \"\${AITER_S1F_LDS_CAP:-0}\" = 1 ]; then
         for p in \$(ls /patches/aiter/*.patch 2>/dev/null | sort); do
           echo \"applying \$p (aiter)\"; (cd \"\$SITE\" && git apply --include='aiter/*' -p1 \"\$p\")
         done 2>&1 | tee -a /out/patches.log
       fi
   ```
   and pass `AITER_S1F_LDS_CAP=1` in `EXTRA_ENV`. Caveat: torch 2.13 in the image does have
   `shared_memory_per_block`, but its value on MI455X is unread. If it is 0 the backport falls back to 160 KiB and
   would also raise EP4's 16-row tiles. `gpu_check.sh` prints the value on its first line; check it before using this.

**New startup check.** With S1F requested, an arena whose plan exceeds the LDS limit is refused when the MegaMoE is
built, with the numbers and the three ways out, instead of `hipErrorInvalidValue` from a later torch call. It uses
aiter's own tile resolution, so it follows `AITER_TDM_TILE_M` and the backport. Limit: the env override, else the
device's `shared_memory_per_block` if at least 221,632 (what has launched), else 327,680. If aiter's internals
cannot be read it logs a warning and does not block.

## 3. What else ATOM's driver does

- **Next layer's plan (`next_topk_ids`)**: ATOM does not use it (no call in ATOM), aiter drops it under S1F, and the
  next layer's routes do not exist yet. Not applicable. The related `prefetch_compact_plan` is what
  `VLLM_MEGA_MOE_PLAN_PREFETCH` uses.
- **`warmup_compact_plan`**: ATOM does not call it either. A JIT inside capture is not possible today: vLLM runs
  every capture size eagerly first (`VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME` is off), and aiter raises rather than
  compiling inside a capture. If that variable is ever set to 1, startup fails loudly with aiter's message.
- **Combine wire**: ported (`VLLM_MEGA_MOE_COMBINE_WIRE`), chosen per step from the group's widest rank. ATOM's
  DSV4.1 recipe sets fp4 and its notes say no gain.
- **Decode fast path (`ATOM_MEGA_DECODE_FAST_PATH` / `_MTPR`)**: that is ATOM's gfx950 MegaMoEV2 code, not its
  gfx1250 path. The idea still applies: with S1F off aiter compiles the plan for the arena, and only an arena of at
  most 8192 routes (1365 tokens at top-6) keeps the plan's route table in LDS (compiled: 41,472 B of LDS for a
  1024-token arena, 16,896 B for 16384). With S1F on the per-arena table shrinks from 222 KB to 87 KB. Ported as
  `VLLM_MEGA_MOE_DECODE_MAX_TOKENS`; whether it is faster is unmeasured.
- **Settings agreement**: extended with the new switches and the aiter variables that pick tiles and the stage-1
  kernel (`AITER_MEGA_S1F`, `AITER_S1F_MAX_RECV`, `AITER_TDM_TILE_M*`, `AITER_CONFIG_GROUPED_FMOE`, ...). The error
  now names the differing fields.
- Observation, not acted on: a decode step of 150 rows a rank has a bound of 1200, which falls in the 2048 bucket:
  64-row tiles (48 experts x 64 = 3072 padded rows for about 900 real ones). The table has 32 at 1024 and 16 up to 512.

## Files changed
- `vllm/models/deepseek_v4/amd/mega_moe_gfx1250.py` (settings, `plan_step`, `arena_capacities`, S1F plan check, recipe wires)
- `vllm/models/deepseek_v4/amd/mega_moe.py` (`_forward_gfx1250` reworked: chunks, small arena, `shared_add`; `prefetch_plan`; `combine_adds_shared`)
- `vllm/models/deepseek_v4/amd/model.py` (`_forward_mega_moe_shared_add`; the router lifted out of `_forward_mega_moe_routed` into `_mega_moe_topk`, same behaviour)
- tests: `tests/models/deepseek_v4/amd/test_mega_moe_gfx1250.py` (extended), `test_mega_moe_gfx1250_step.py`,
  `test_mega_moe_gfx1250_compile.py` + `gfx1250_mega_moe_compile.py` (new)
No edits to `deepseek_v41/amd/rocm.py` or `rocm_aiter_mla_sparse.py`.

C=1 paths reached: none on gfx1250 (TP4/TP8 monokernel do not use `aiter_mega_moe`). On gfx950 `aiter_mega_moe`,
`_forward_mega_moe_routed` now calls `_mega_moe_topk` (same code moved) and `forward` has two optional arguments.

## Host tests
Whole folder in a fresh container: **409 passed, 36 skipped**. New: settings and refusals; `plan_step` over random
token counts (same calls on every rank, each row once, bound covers what is sent); the forward against a stand-in
MegaMoE with aiter's argument checks and its single output buffer; the MoE block's stream order; the S1F check
against aiter's real tile tables; a gfx1250 compile of 14 kernels (combine reduce with and without shared rows for
top-6 and top-3, fp4/fp8 reduces, plans for 1024- and 16384-token arenas) with the S1F plan's LDS compared.

## GPU check (not run)
`/tmp/rb_port/mega2/gpu_check.sh "AITER_MEGA_S1F=0"` then `/tmp/rb_port/mega2/gpu_check.sh` (S1F on, 4 ranks). More
variants are in the script header. Full log: `/tmp/rb_port/mega2/out/gpu_check_last.log`. Pass = every `check ...`
line ends in `PASS` and the last line is `done: all passed`. `time n=150 ...` lines give us a call for base, base +
add, shared_add, prefetch, small arena / split. Do not run 8 ranks on 4 GPUs with S1F on.
The script was only syntax-checked and its call layout dry-run (`DRY=1`); expect to fix small things on first run.

## Not verified (everything GPU)
- That `shared_add` is bit-identical to adding afterwards (aiter's docstring says so; the check reports it).
- S1F at 8 ranks on 8 GPUs with a 16384 arena, including the 64-row kernel.
- The 327,680 B limit and `shared_memory_per_block` in this image's runtime.
- A zero-row filler call in a split step, and any speed figure for any switch.

## Risks
- **SHARED_ADD returns MegaMoE's output buffer** instead of a fresh tensor. I read the V4.1 layer loop: the FFN
  output is consumed by the next seam / `mhc_post` before the next MoE call on that runtime, and split steps copy.
  If anything else holds an FFN output across layers it would see it overwritten. This is the one to watch.
- Split steps and the combine wire only touch prefill steps; the combine wire changes numerics (accuracy rerun
  needed if used). SHARED_ADD, MAX_TOKENS, DECODE_MAX_TOKENS, PLAN_PREFETCH should not change numerics; S1F is
  aiter's own path and warrants one accuracy run.
- No cache layout change. Two more cco windows when the decode arena is on (target and draft, about 0.25 GiB each).
