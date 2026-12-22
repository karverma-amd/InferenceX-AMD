# Why S1F fails at expert-parallel world size 8 in image A (aiter 0.1.31.post1)

Read-only investigation, no GPU. Everything below marked "computed" comes from image A's own code, either by
arithmetic or by compiling the kernels on CPU (`COMPILE_ONLY=1`, a container of image A started without devices).
What was not verified is listed at the end.

## 1. Root cause

The launch that HIP rejects is not the stage-1 (dispatch + GEMM1) kernel. It is the **S1F compact plan kernel**
(`tdm_compact_plan..._s1f`, `compact_plan.py`), which runs just before GEMM1 in the same step. Its dynamic LDS
(the `smem` argument of `hipModuleLaunchKernel`) grows with the arena, and at world size 8 with
`max_tokens_per_rank=32768` it is larger than one workgroup may have.

- With S1F on, the plan allocates `t2e` in LDS: one i32 per flag tile of the **whole arena**
  (`t2e_ptr = smem.allocate(tile_cap * 4, 16)`, `tile_cap = ceil(compact_cap / flag_tile)`).
- `compact_cap = world * max_tokens_per_rank * topk + experts_per_rank * tile - topk`, rounded up to the tile.
  It scales with world size times tokens per rank, not with the step.
- Decode-size steps (receive bound <= 512) use GEMM1 tile 16 from the tuned CSV, so the flag tile is 16 rows.

| Case | Arena rows | Flag tile | `t2e` bytes | Plan LDS (smem) | vs 327,680 B |
|---|---|---|---|---|---|
| EP4, 96 experts/rank, 32768 tok/rank | 811,008 | 16 | 202,752 | **221,632** | fits |
| EP8, 48 experts/rank, 32768 tok/rank | 1,575,936 | 16 | 393,984 | **418,816** | **rejected** |
| EP8, same | 1,575,936 | 32 | 196,992 | 221,824 | fits |
| EP8, same | 1,575,936 | 64 | 98,496 | 123,328 | fits |
| EP8, 16384 tok/rank | 789,504 | 16 | 197,376 | 222,208 | fits |
| EP8, 24576 tok/rank | 1,182,720 | 16 | 295,680 | 320,512 | fits (7 KB spare) |
| EP8 draft MoE (128 experts, top-3) | 787,456 | 16 | 196,864 | 205,152 | fits |

The EP8 16/32/64, the EP4 16, and the EP8 16384 and 24576 figures are read from the launch op of image A's
compiled plan (`dynamic_shared_memory_size`), launch grid 129 blocks (1 plan + 128 fused-quant) x 256 threads at
EP8. The rest come from the same arithmetic (`tools/plan_lds.py`). The arithmetic reproduces the number the newer
aiter quotes for its own case (EP16 x 16384 at tile 16: 430,624 B).

HIP returns `hipErrorInvalidValue` when `sharedMemBytes` exceeds the device's LDS per workgroup
(`hip_module.cpp`: `sharedMemBytes > device->info().localMemSizePerCU_`). The newer aiter builds state the limit
as 327,680 B on MI455X and describe this exact failure:

> "The S1F plan keeps one t2e entry per flag tile of the arena, so at EP16 decode (arena 16 x 16384 rows) a 16-row
> tile needs ~420 KiB and the launch fails with hipErrorInvalidValue; 32 rows fit."
> (`_s1f_plan_lds_tile`, `stages/dispatch_compact.py`, images B, C and D)

Our EP8 x 32768 arena has the same size as their EP16 x 16384 one.

**Why the traceback points at `_precompile`.** FlyDSL's launch wrapper only prints
`'hipModuleLaunchKernel(...)' failed with 'hipErrorInvalidValue'` and continues. The exception
("CUDA error: invalid argument") is raised by the next torch call that checks the HIP error state, which is
the `torch.zeros(...)` at the top of `_Stage1Fusion._precompile`. The log has one failed launch per rank, then
the exception, which fits.

**Why `AITER_MEGA_S1F=0` works.** Only the S1F plan allocates `t2e`.

**Confidence: high (about 90%)** that this is the cause. The remaining doubt is that the failing kernel is not
named in the log, and that the 327,680 B limit was not read from image A's runtime.

### What was ruled out: the stage-1 kernel itself

The stage-1 launch is identical at world size 4 and 8. Computed from image A's code and confirmed by compiling
both variants on CPU:

| Quantity | Value | Source |
|---|---|---|
| CU count | 256 (assumed) | `get_cu_num()` parses `rocminfo`; not available here. 256 is what the DSV4.1 CSV rows and aiter's comments use |
| Grid (workers) | `ctas_per_cu * cu` = 2 x 256 = **512** for tiles 16/32/64/128; 1 x 256 = 256 for tile 256 | `_S1F_VARIANTS` |
| Block | **128 threads** (4 waves x 32), always | `known_block_size` |
| Producers | 64 for every bucket | `S1F_PRODUCERS = (64, 64, 64, 64)` |
| Block runs for tok 1 / 129 / 1025 / 2049 | 4 / 2 / 2 / 8 | `S1F_BLOCK_RUNS = (4, 2, 2, 8)` |
| Ticket span | `cu * lcm(2,2,2,2,1)` = 512 | `arm()` |
| group_m | 8 | `_S1F_GROUP_M` |
| smem, tile 16 (4 buffers) | 149,760 B | compiled, both world sizes |
| smem, tile 32 (4 buffers) | 160,000 B | compiled, both world sizes |
| smem, tile 64 (3 buffers) | 133,888 B | compiled (EP8) |
| Static LDS, private segment | 0, 0 | kernel descriptor, both world sizes |

The only differences between the EP4 and EP8 stage-1 kernels are the flag polling code (`poll1` vs `poll0`) and
125 vs 123 VGPRs. Neither is visible to HIP's launch checks. The tiles EP8 precompiles (16, 32, 64) are a subset
of EP4's (16, 32, 64, 128, 256).

The `Vector.from_elements requires at least one element` error with `AITER_MEGA_S1F_WARPS=4x1` is unrelated: a
4x1 warp grid leaves a 16-row tile with 4 rows per wave, below the 16-row WMMA unit.

## 2. Which build is newer

| Image | aiter | Date of aiter code | Plan LDS cap | Notes |
|---|---|---|---|---|
| A `rocm/vllm-dev:nightly_455_wip__torch__1216_b499` | wheel `0.1.31.post1`, no git data | files 12-16 | **no** | Has AOT cache modules (`aot_cache.py`, `aot_launch.py`) that upstream main of 12-19 lacks: a separate branch. ROCm 10.3.0 |
| B `...pd-20261215-clean` | `c00e66bd6` (PR 9124 squashed onto `00e37dc1f`) | 12-07 | yes | Adds 96-row tile, per-XCC and IOD-domain queues. ROCm 10.1.0 |
| E `...pd-20261214b-yadai-1220` | same commit as B | 12-07 | yes | MegaMoE package byte-identical to B |
| C `...pd-20261217c` | `bc32977bf`, branch `jiaolyu/img1215_main1217_v3` | 12-17 | yes | B's line merged with main of 12-17 |
| D `...ci455-20261219` | `0.1.33.dev141+g1c7856f86`, upstream `main` | 12-19 | yes | Newest upstream. No PR 9124 queue code |

- For the S1F code, image A is the oldest of the four: it is the only one without the plan LDS cap.
- D is the newest upstream build; C carries the most S1F features.
- No build reads `AITER_S1F_BLOCK_RUNS` or `AITER_S1F_ANY_TILE`. They appear only in ATOM's recipe scripts and
  a benchmark file. They are dead switches and explain nothing.
- Two things made ATOM's DEP8 work: its code has the cap, and its recipe serves with
  `--max-num-batched-tokens 16384` (its `max_tokens_per_rank`), which fits even without the cap.
  Our `dep8_serve.sh` uses `MAX_BATCHED=32768`.
- B's code computes a valid launch for our shape: for receive bounds <= 512 it raises GEMM1 from tile 16 to 32
  (plan LDS about 223 KB) and leaves GEMM2 at 16.

## 3. Workarounds in image A without code changes

1. **`MAX_BATCHED=16384`** (any value <= 24576; the exact threshold at EP8 is 25,173 tokens per rank).
   Keeps every tuned tile, including 16 rows for decode. Matches ATOM's recipe. 16384 gives the same arena as
   the EP4 x 32768 case that already works.
2. **`AITER_TDM_TILE_M=32`** on the DEP8 servers, keeping 32768. Both `_compact_gemm_tiles` and `fused_moe` read
   it, so the step stays consistent. Cost: every bucket runs 32-row tiles for GEMM1 and GEMM2, including the
   large ones the CSV tunes at 64.
3. Not useful: `AITER_S1F_MAX_RECV` (it only turns S1F off for wide steps; the failing steps are the narrow
   ones), `AITER_MEGA_S1F_WARPS`, `AITER_MEGA_QUANT_FUSE=0` (the fused-quant blocks do not change the LDS).

Both options are settings of the DEP8 server only, so the concurrency-1 results on image A are untouched.

## 4. Using another build's MegaMoE in image A

**Whole package from B, C or D: not a clean overlay.**

- The files that differ from A are `compact_plan.py`, `s1f_ctl.py`, `s1f_stage1.py`,
  `stages/dispatch_compact.py`, plus `mega_moe.py` for C and D. `types.py` and `tdm_gather_shim.py` are
  identical in all builds.
- D's package needs `resolve_grouped_tiles` and `resolve_tdm_tiles` from `grouped_moe_gfx1250.py`. Image A does
  not have them.
- B's package needs `_find_grouped_config_for` (same file), `aiter.ops.flydsl.iod_locality.lookup`,
  `kernels/iod_loc_probe.launch_rotation`, and three extra arguments of `build_gemm_a8w4_tdm_task`
  (`b_placed`, `loc_group`, `loc_sched`) in `mxfp4_preshuffle_gfx1250_tdm.py`. C needs the same plus
  `kernels/iod/device.py`.
- `grouped_moe_gfx1250.py` and `mxfp4_preshuffle_gfx1250_tdm.py` are the shared MoE GEMM code that the
  concurrency-1 path also runs. Replacing them breaks the constraint.
- mori and FlyDSL are not the obstacle: every `flydsl` and `mori` name the newer packages import exists in
  image A (static check). Behaviour under FlyDSL 0.5.5 vs 0.5.3 was not tested.

**Whole aiter: not recommended.** Image A's aiter is a separate line with AOT cache modules the others lack,
and vLLM's `_aiter_ops`, the sparse-MLA attention and the FlyDSL step kernels of our patches were measured
against it. A swap would require re-validating concurrency 1.

**Feasible: a three-file backport of the cap only.** Drafted (not applied anywhere) at
`/tmp/rb_dive/s1f/backport/s1f_plan_lds_cap_for_image_A.patch` (241 lines), patched files beside it:

- `aiter/ops/flydsl/kernels/mega_moe_gfx1250/compact_plan.py`: adds `COMPACT_PLAN_LDS_FALLBACK`,
  `compact_plan_lds_limit()`, `compact_plan_lds_bytes()`. Additions only.
- `aiter/ops/flydsl/kernels/mega_moe_gfx1250/stages/dispatch_compact.py`: `_compact_gemm_tiles(..., lds_cap=True)`,
  `_lds_raise_candidates`, `_s1f_plan_lds_tile`.
- `aiter/ops/flydsl/kernels/mega_moe_gfx1250/s1f_ctl.py`: the GEMM1 hook accepts `fused_moe`'s pre-raise tile.

Why it cannot touch concurrency 1: the package `__init__` is lazy, and outside the package aiter imports only
`types.py` and `tdm_gather_shim.py` from it. The three files load only when a `MegaMoEGfx1250` is built, and
they are not in the AOT source lists.

CPU check of the backport (limit forced to 327,680, no GPU):

| Shape | Bounds <= 512 | Other bounds |
|---|---|---|
| EP8, 32768 tok/rank | GEMM1 16 -> 32, GEMM2 stays 16 | unchanged (32 at 1024, 64 above) |
| EP8, 16384 tok/rank | unchanged (16) | unchanged |
| EP4, 32768 tok/rank | unchanged (16) | unchanged (128, 256 at the wide bounds) |
| EP8 draft (128 experts, top-3) | unchanged (64, no CSV row) | unchanged |

Caveat for the backport: `compact_plan_lds_limit()` reads `torch.cuda.get_device_properties().shared_memory_per_block`
and falls back to 160 KiB if torch does not expose it. With that fallback EP4's tile 16 (221,632 B) would also be
raised, so check the property in image A first (command below) or hard-code 327,680.

Recommendation: start the one-hour run with workaround 1 or 2. Use the backport only if 32768 tokens per rank
with 16-row decode tiles everywhere else must be kept.

## 5. GPU experiments to confirm

The reproducer shares 4 GPUs between 8 processes (`HIP_VISIBLE_DEVICES=0,1,2,3`, `rank % device_count`). The
stage-1 kernel needs all its 512 workgroups resident at once, so two ranks on one GPU may hang or trap once the
launch succeeds. The first experiment avoids that by reproducing the failure at world size 4.

1. **The confirming experiment (one rank per GPU):**
   `dep8_exp/tools/mega_moe_repro.sh "NPROC=4 N=16 MAXTOK=61440 TB=1"`
   Prediction: the same `hipErrorInvalidValue` / "CUDA error: invalid argument" as EP8 (plan LDS 393,664 B),
   with the traceback at a `torch.zeros` line in `_precompile`. `MAXTOK=49152` (319,936 B) and the known-good
   `MAXTOK=32768` (221,632 B) pass. That shows the cause is the arena size, not the world size.
2. **The fix at EP8:**
   `dep8_exp/tools/mega_moe_repro.sh "NPROC=8 N=16,1024 MAXTOK=16384"` and
   `dep8_exp/tools/mega_moe_repro.sh "NPROC=8 N=16,1024 AITER_TDM_TILE_M=32"`
   Prediction: both launch and match the reference. If the host has 8 GPUs, add
   `HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` (a later `-e` overrides the script's).
3. Optional, the limit in image A's runtime: in the container,
   `python -c "import torch; print(torch.cuda.get_device_properties(0).shared_memory_per_block)"`
   (expected 327680).
4. Optional: `"NPROC=8 N=128"` and `"NPROC=8 N=1024"` run alone at 32768 should pass (tiles 32 and 64). If they
   were already run alone and failed, there is a second problem this report does not explain.

## 6. Not verified

- That the rejected launch is the plan kernel: the HIP message does not name the kernel, and I did not see the
  traceback line. The inference rests on the computed LDS, the upstream comment describing the same failure, and
  the stage-1 launches being identical at both world sizes.
- The 327,680 B limit in image A's HIP runtime (ROCm 10.3.0). The figure is from the newer aiter's comment,
  measured on ATOM's images (ROCm 10.1.0). In image A the limit is at least 221,632 B, since EP4 launches that.
- The CU count (256) on these hosts.
- That S1F really launched in the EP4 runs. Taken from the task statement; the EP4 log was overwritten.
- Image B's version string "0.1.21.dev22": B has no `_version.py`; I used its git log.
- The backport and both workarounds on a GPU. Only tile resolution and compilation were checked on CPU.
- The MoRI EPv2 16-warp failure. Not investigated here; it may be the same class (LDS per workgroup), but that
  is a guess.

## Files

- Extracted trees: `/tmp/rb_dive/s1f/{A,B,C,D}_full/aiter` (full Python source), `A_full/flydsl`, `A_full/mori`,
  `B_app` (text sources under `/app` of image B), `B_atom`; git metadata under
  `/tmp/rb_dive/s1f/{B_1215clean,C_1217c,D_ci455_1219,E_yadai1220}/meta`.
- Tools: `/tmp/rb_dive/s1f/tools/plan_lds.py` (LDS arithmetic), `plan_compile.py` and `s1f_compile.py` (CPU
  compiles), `imports.py` (overlay import check), `make_backport.py`, `backport_test.py`.
- Compiled IR and assembly: `/tmp/rb_dive/s1f/work/`.
- HIP sources consulted (public ROCm `clr`): `/tmp/rb_dive/s1f/ext/`.
- All `rb_dive_s1f_*` containers are removed. Nothing under `/home/rbrugaro/code/` was changed.
