#!/usr/bin/env python3
"""One decoder layer of DeepSeek-V4.1-Flash on gfx1250, component by component and switch by switch.

Single GPU, no server, no model weights: random weights and caches at the model's shapes (config.json, with
hard-coded fallbacks). For decode row counts (ROWS a DP rank's step carries: its requests x (1 + 5 DSpark drafts))
it times the pieces of a target layer through the functions the server calls, with each round-1 switch off and on:

  mhc        the mHC seam: today's chain (aiter mhc + Triton pre-mix + RMSNorm [+ MXFP8 quant]) against the one
             Mega-MHC launch (VLLM_DSV41_GFX1250_MHC_FUSED, ..._MXFP8)
  linear     the layer's MXFP8 linears through RocmDotScaledMxfp8LinearKernel: vLLM's Triton GEMM against AITER's
             (VLLM_DSV41_GFX1250_AITER_LINEAR; the serving threshold ..._MIN_M is forced to 0 so both are timed at
             every M), with a raw bf16 input (the kernel quantizes) and a pre-quantized one
  attn       decode attention over fp8_ds_mla caches: today's single-pass Triton kernel + the inverse-RoPE launch,
             the split-K kernels with the fused inverse RoPE (VLLM_DSV41_GFX1250_MLA_SPLITK), aiter's OPUS kernel
             over V4.1 records (VLLM_DSV41_GFX1250_MLA_AITER); and wo_a's bf16 einsum
  indexer    an index layer's decode rows (scorer + selection) per context length: the regular path, the native
             scorer (VLLM_DSV41_GFX1250_INDEXER_NATIVE), and for the consumer layers the candidate kernel
             (..._INDEXER_CANDIDATES)
  router     GateLinear + fused_topk_bias, 384 experts top-6 (target) and 128 top-3 (draft)
  shared     the shared expert as DeepseekV4MLP.forward runs it: gate_up, SiLU*mul with MXFP8 quant, down
  meta       (per step, not per layer) the SWA decode metadata: vLLM's ops against ops/swa_decode_meta.launch
             (VLLM_DSV41_GFX1250_DECODE_META / _DRAFT_META), for the target rows and the draft block
MegaMoE is not here (it needs the 8 ranks): mega_moe_repro.sh TIME=1 times it.

Two figures a cell, microseconds: `sync` = median of calls each followed by torch.cuda.synchronize (launch + kernel
+ the wait), `b2b` = BURST calls issued back to back, one synchronize, divided by BURST (what a launch costs when
the launches queue, as in the server). The table ends with a projection for LAYERS target layers, with all switches
off and with the round-1 switches as the DEP8 runs set them, and the list of what the projection leaves out.

The input builders are copied from round 1's checks (dep8_exp/port_checks/{mhc,linear,mla,indexer,draft}/gpu_check.py).

  layer_bench.sh                       # one GPU, all components, about 5-10 minutes (kernel builds dominate)
  layer_bench.py --dry                 # no GPU: tiny shapes, Triton's interpreter; only shows that the script runs
"""

import argparse
import json
import os
import statistics
import sys
import time
import traceback
import types

p = argparse.ArgumentParser()
p.add_argument("--rows", default=None, help="decode rows a step, default 6,48,150,192")
p.add_argument("--ctx", default=None, help="context lengths in tokens (indexer), default 4096,32768,131072")
p.add_argument("--iters", type=int, default=None, help="timed calls a cell (default 30)")
p.add_argument("--burst", type=int, default=None, help="back-to-back calls a cell (default 20)")
p.add_argument("--layers", type=int, default=None, help="target layers of the projection (default: config)")
p.add_argument("--only", default="", help="comma list of mhc,linear,attn,indexer,router,shared,meta")
p.add_argument("--out", default=None, help="folder for layer_bench.json")
p.add_argument("--config", default="/mnt/data/jiaolyu/DeepSeek-V4.1-Flash/config.json")
p.add_argument("--dry", action="store_true")
ARGS = p.parse_args()
DRY = ARGS.dry
if DRY:
    os.environ["TRITON_INTERPRET"] = "1"
    # no device at all, whatever the launcher exported: vLLM's Triton import probes the GPU otherwise
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
# Both GEMMs are timed at every M, whatever the serving threshold is (256).
os.environ["VLLM_DSV41_GFX1250_AITER_LINEAR_MIN_M"] = "0"
os.environ.pop("VLLM_DSV41_GFX1250_AITER_LINEAR", None)

import torch  # noqa: E402

if DRY:
    # vLLM asks the device for its arch when vllm.platforms.rocm is first imported; answer gfx1250 on a host
    # without one (as tests/models/deepseek_v41/amd/test_gfx1250_aiter_linear.py does).
    _real_props = torch.cuda.get_device_properties
    torch.cuda.get_device_properties = lambda *a, **k: types.SimpleNamespace(gcnArchName="gfx1250")
    try:
        import vllm.platforms.rocm  # noqa: F401
    finally:
        torch.cuda.get_device_properties = _real_props

DEV = torch.device("cpu" if DRY else "cuda:0")
ROWS = [int(x) for x in (ARGS.rows or ("3,7" if DRY else "6,48,150,192")).split(",")]
CTX = [int(x) for x in (ARGS.ctx or ("640" if DRY else "4096,32768,131072")).split(",")]
ITERS = ARGS.iters or (1 if DRY else 30)
BURST = ARGS.burst or (1 if DRY else 20)
ONLY = set(filter(None, ARGS.only.split(",")))

# ---------------------------------------------------------------------------------------------- model shapes
FALLBACK = dict(
    hidden_size=5120, moe_intermediate_size=2304, num_hidden_layers=40, num_attention_heads=64, head_dim=512,
    qk_rope_head_dim=64, q_lora_rank=1280, o_lora_rank=1024, o_groups=8, n_routed_experts=384,
    num_experts_per_tok=6, sliding_window=128, index_n_heads=32, index_head_dim=128, index_topk=512,
    candidate_topk_blocks=2048, candidate_block_size=8, hc_mult=4, hc_sinkhorn_iters=20, swiglu_limit=10.0,
    routed_scaling_factor=1.5, dspark_n_routed_experts=128, dspark_num_experts_per_tok=3, dspark_block_size=5,
    engram_layer_ids=[1, 14], engram_n_heads=8, engram_head_dim=256, engram_max_ngram_size=4,
    index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36], candidate_source_layer_id=20,
    compress_ratios=[0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0],
)
CFG = dict(FALLBACK)
CFG_SOURCE = "hard-coded fallback"
try:
    with open(ARGS.config) as f:
        raw = json.load(f)
    CFG.update({k: v for k, v in raw.get("text_config", raw).items() if k in FALLBACK})
    CFG_SOURCE = ARGS.config
except Exception as e:  # noqa: BLE001
    CFG_SOURCE += f" ({type(e).__name__} reading {ARGS.config})"

LAYERS = ARGS.layers or CFG["num_hidden_layers"]
RATIOS = CFG["compress_ratios"][:LAYERS]
INDEX_LAYERS = [i for i in CFG["index_source_layer_ids"] if i < LAYERS]
CAND_SRC = CFG["candidate_source_layer_id"]
# Per-step multiplicities over the target layers (see the report for where each comes from in the code).
MULT = dict(
    seam_post=2 * LAYERS - 1 - len(CFG["engram_layer_ids"]),  # every seam but layer 0's and the two after Engram
    seam_nopost=1 + len(CFG["engram_layer_ids"]),
    attn_topk=sum(1 for r in RATIOS if r != 0),
    attn_swa=sum(1 for r in RATIOS if r == 0),
    index_full2=sum(1 for i in INDEX_LAYERS if RATIOS[i] == 2 and i != CAND_SRC),
    index_src=sum(1 for i in INDEX_LAYERS if i == CAND_SRC),
    index_consumer=sum(1 for i in INDEX_LAYERS if i > CAND_SRC),
    engram=len(CFG["engram_layer_ids"]),
)

HIDDEN = 64 if DRY else CFG["hidden_size"]
INTER = 64 if DRY else CFG["moe_intermediate_size"]
HC = CFG["hc_mult"]
SINKHORN = CFG["hc_sinkhorn_iters"]
EPS, POST_ALPHA = 1e-6, 2.0

RESULTS: list[dict] = []


def sync():
    if not DRY:
        torch.cuda.synchronize()


def measure(fn):
    """(sync_us, b2b_us): median of ITERS calls each followed by a synchronize; BURST calls then one synchronize."""
    for _ in range(1 if DRY else 3):
        fn()
    sync()
    each = []
    for _ in range(ITERS):
        t0 = time.perf_counter()
        fn()
        sync()
        each.append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    for _ in range(BURST):
        fn()
    sync()
    burst = (time.perf_counter() - t0) / BURST
    return statistics.median(each) * 1e6, burst * 1e6


def record(component, setting, rows, fn=None, ctx=None, key=None, note="", skip=None):
    """Time `fn` into one table row; a failure or a skip becomes a row too."""
    row = dict(component=component, setting=setting, rows=rows, ctx=ctx, key=key or f"{component}|{setting}",
               sync_us=None, b2b_us=None, note=note)
    if skip:
        row["note"] = skip
    else:
        try:
            row["sync_us"], row["b2b_us"] = measure(fn)
        except Exception as e:  # noqa: BLE001
            row["note"] = f"FAILED: {type(e).__name__}: {str(e)[:160]}"
            if DRY and isinstance(e, NotImplementedError) and "backend" in str(e):
                row["note"] = NEEDS_GPU + " (a C++ op registered for the GPU backend only)"
            elif os.environ.get("TB"):
                traceback.print_exc()
    RESULTS.append(row)
    cell = "      -        -" if row["sync_us"] is None else f"{row['sync_us']:9.1f} {row['b2b_us']:8.1f}"
    print(f"  {component:<8s} {setting:<46s} rows {rows:<5d} ctx {str(ctx or '-'):<7s} {cell}  {row['note']}",
          flush=True)
    return row


def component(name):
    def wrap(fn):
        def run():
            if ONLY and name not in ONLY:
                return
            print(f"[{name}]", flush=True)
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                for rows in ROWS:
                    record(name, "(whole component)", rows,
                           skip=f"FAILED: {type(e).__name__}: {str(e)[:160]}")
            if not DRY:
                torch.cuda.empty_cache()
        return run
    return wrap


NEEDS_GPU = "skipped in dry mode: needs GPU"


# ------------------------------------------------------------------------------------------------------- mhc
# builders: port_checks/mhc/gpu_check.py (make_inputs, seam_args, reference, existing_ops, existing, fused)
def mhc_inputs(tokens, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)

    def rn(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).to(DEV)

    inp = types.SimpleNamespace()
    inp.residual = rn(tokens, HC, HIDDEN).to(torch.bfloat16)
    inp.sublayer = rn(tokens, HIDDEN, scale=0.7).to(torch.bfloat16)
    inp.fn = rn(HC * (2 + HC), HC * HIDDEN, scale=(HC * HIDDEN) ** -0.5).contiguous()
    inp.scale = torch.tensor([0.6, 0.4, 0.5], dtype=torch.float32, device=DEV)
    inp.base = rn(HC * (2 + HC), scale=0.3)
    inp.norm_w = (1.0 + rn(HIDDEN, scale=0.1)).to(torch.bfloat16)
    return inp


def mhc_args(inp):
    return (inp.fn, inp.scale, inp.base, EPS, EPS, EPS, POST_ALPHA, SINKHORN)


def mhc_reference(inp, pre_mix, post):
    import vllm.model_executor.kernels.mhc as k

    residual = inp.residual.float()
    if post is not None:
        residual = k.mhc_post_torch(inp.sublayer.float(), residual, post[0], post[1])
    post_mix, comb_mix, x, next_pre = k.mhc_pre_delayed_torch(residual, *mhc_args(inp), pre_mix=pre_mix)
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * inp.norm_w.float()
    return residual, post_mix, comb_mix, x, next_pre


@component("mhc")
def bench_mhc():
    if DRY:
        for rows in ROWS:
            inp = mhc_inputs(rows, 1)
            _, g_post, g_comb, _, g_pre = mhc_reference(inp, None, None)
            record("mhc", "torch reference (dry stand-in)", rows,
                   lambda: mhc_reference(inp, g_pre, (g_post, g_comb)), note="dry: builders + fp32 reference only")
            for s in ("existing (4 launches + RMSNorm)", "MHC_FUSED", "MHC_FUSED + MXFP8"):
                record("mhc", s, rows, skip=NEEDS_GPU)
        return
    import vllm.model_executor.layers.mhc as layer_mhc
    from vllm import ir
    from vllm._aiter_ops import rocm_aiter_ops as ops
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize

    # today's path is the one a norm weight is not passed to
    layer_mhc.HAS_AITER_MHC_FUSED_POST_PRE_DELAYED_RMS_NORM = False

    def make(cls):
        op = cls.__new__(cls)
        torch.nn.Module.__init__(op)
        op._forward_method = op.forward_hip
        return op

    pre_op = make(layer_mhc.MHCPreDelayedOp)
    pre_op._post = make(layer_mhc.MHCPostOp)

    def existing(inp, pre_mix, post, quant=False):
        kwargs = {}
        if post is not None:
            kwargs = dict(sublayer_out=inp.sublayer, post_layer_mix=post[0], comb_res_mix=post[1])
        out = pre_op.forward_hip(inp.residual, *mhc_args(inp), pre_mix=pre_mix, **kwargs)
        x = ir.ops.rms_norm(out[3], inp.norm_w, EPS)
        if quant:
            mxfp8_e4m3_quantize(x)

    def fused(inp, fn_packed, pre_mix, post, mxfp8=False):
        residual_out = torch.empty_like(inp.residual) if post is not None else None
        call = ops.mhc_mega_post_pre_delayed_rms_norm_mxfp8 if mxfp8 else ops.mhc_mega_post_pre_delayed_rms_norm
        call(inp.residual, fn_packed, *mhc_args(inp)[1:], pre_mix,
             inp.sublayer if post is not None else None, post[0] if post is not None else None,
             post[1] if post is not None else None, inp.norm_w, EPS, residual_out)

    for rows in ROWS:
        inp = mhc_inputs(rows, 1000 + rows)
        other = mhc_inputs(rows, 5000 + rows)
        _, g_post, g_comb, _, g_pre = mhc_reference(other, None, None)
        pre_mix = g_pre.contiguous()
        fn_packed = None
        for with_post in (True, False):
            post = (g_post.contiguous(), g_comb.contiguous()) if with_post else None
            tag = "post" if with_post else "nopost"
            record("mhc", f"existing, {tag}", rows, lambda: existing(inp, pre_mix, post), key=f"mhc|existing|{tag}")
            record("mhc", f"existing + MXFP8 quant, {tag}", rows, lambda: existing(inp, pre_mix, post, True),
                   key=f"mhc|existing+quant|{tag}")
            try:
                fn_packed = fn_packed if fn_packed is not None else ops.mega_mhc_pack_fn(inp.fn)
            except Exception as e:  # noqa: BLE001
                record("mhc", f"MHC_FUSED, {tag}", rows, skip=f"FAILED: pack_fn {type(e).__name__}: {str(e)[:120]}")
                continue
            record("mhc", f"MHC_FUSED, {tag}", rows, lambda: fused(inp, fn_packed, pre_mix, post),
                   key=f"mhc|fused|{tag}")
            record("mhc", f"MHC_FUSED + MXFP8, {tag}", rows, lambda: fused(inp, fn_packed, pre_mix, post, True),
                   key=f"mhc|fused+mxfp8|{tag}")


# ---------------------------------------------------------------------------------------------------- linear
# builders: port_checks/linear/gpu_check.py (make_layer, make_kernel)
def linear_shapes():
    c = CFG
    if DRY:
        return {"fused_wqa_wkv": (64, 64), "wq_b": (128, 32)}
    h = c["hidden_size"]
    heads_dim = c["num_attention_heads"] * c["head_dim"]
    return {  # name -> (N out, K in) at TP1
        "fused_wqa_wkv": (c["q_lora_rank"] + c["head_dim"], h),
        "wq_b": (heads_dim, c["q_lora_rank"]),
        "wo_b": (h, c["o_groups"] * c["o_lora_rank"]),
        "shared_gate_up": (2 * c["moe_intermediate_size"], h),
        "shared_down": (h, c["moe_intermediate_size"]),
        "indexer_wq_b": (c["index_n_heads"] * c["index_head_dim"], c["q_lora_rank"]),
        "engram_wkv": (h * (1 + c["engram_max_ngram_size"]), 3 * c["engram_n_heads"] * c["engram_head_dim"]),
    }


_LG = torch.Generator(device="cpu").manual_seed(0)


def make_mxfp8_layer(n, k):
    """An MXFP8 linear as the loader hands it over: E4M3 [N, K], per-row [N, K / 32] E8M0 scales repeating in
    blocks of 32 rows."""
    sign = torch.randint(0, 2, (n, k), generator=_LG, dtype=torch.int32)
    e = torch.randint(3, 11, (n, k), generator=_LG, dtype=torch.int32)
    m = torch.randint(0, 8, (n, k), generator=_LG, dtype=torch.int32)
    w = ((sign << 7) | (e << 3) | m).to(torch.uint8)
    s = torch.randint(116, 124, (n // 32, k // 32), generator=_LG, dtype=torch.uint8)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(w.view(torch.float8_e4m3fn).to(DEV), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(s.repeat_interleave(32, dim=0).to(DEV), requires_grad=False)
    return layer


def make_mxfp8_kernel(n, k, aiter_on):
    import vllm.model_executor.kernels.linear.mxfp8.rocm_native as RN
    from vllm.model_executor.kernels.linear.mxfp8 import Mxfp8LinearLayerConfig

    if DRY:  # the kernel class refuses a host without native MX; only its Triton GEMM is exercised here
        RN.RocmDotScaledMxfp8LinearKernel.is_supported = classmethod(lambda cls, cc=None: (True, None))
    if aiter_on:
        os.environ[RN.GFX1250_AITER_LINEAR_ENV] = "1"
    else:
        os.environ.pop(RN.GFX1250_AITER_LINEAR_ENV, None)
    RN._gfx1250_aiter_linear_enabled.cache_clear()
    return RN.RocmDotScaledMxfp8LinearKernel(Mxfp8LinearLayerConfig(weight_shape=(n, k)))


def linear_pair(n, k):
    """(kernel, layer) for Triton and for AITER on the same weight; the AITER one is None where it is not routed."""
    layer_t = make_mxfp8_layer(n, k)
    kern_t = make_mxfp8_kernel(n, k, False)
    kern_t.process_weights_after_loading(layer_t)
    aiter, why = None, NEEDS_GPU
    if not DRY:
        try:
            layer_a = torch.nn.Module()
            layer_a.weight = torch.nn.Parameter(layer_t.weight.data.clone(), requires_grad=False)
            layer_a.weight_scale = torch.nn.Parameter(layer_t.weight_scale.data.clone(), requires_grad=False)
            kern_a = make_mxfp8_kernel(n, k, True)
            kern_a.process_weights_after_loading(layer_a)
            if getattr(layer_a, "weight_preshuffled", None) is None:
                why = f"not routed to AITER: {kern_a._gfx1250_flydsl_fallback(layer_a)}"
            else:
                aiter = (kern_a, layer_a)
        except Exception as e:  # noqa: BLE001
            why = f"FAILED: {type(e).__name__}: {str(e)[:140]}"
    return (kern_t, layer_t), aiter, why


def quantized(x):
    import vllm.model_executor.kernels.linear.mxfp8.rocm_native as RN
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize

    xq, xs = mxfp8_e4m3_quantize(x)
    return RN.QuantizedActivation(xq, xs, torch.bfloat16, x.shape, RN.kMxfp8Dynamic)


@component("linear")
def bench_linear():
    torch.set_default_dtype(torch.bfloat16)
    try:
        for name, (n, k) in linear_shapes().items():
            tri, aiter, why = linear_pair(n, k)
            for rows in ROWS:
                x = (torch.randn(rows, k, generator=_LG, dtype=torch.float32) * 0.5).to(DEV, torch.bfloat16)
                try:
                    qa = quantized(x)
                except Exception as e:  # noqa: BLE001
                    qa, qwhy = None, f"FAILED: quantize {type(e).__name__}: {str(e)[:120]}"
                for kind, inp in (("raw bf16 in", x), ("MXFP8 in", qa)):
                    tag = "raw" if inp is x else "q"
                    if inp is None:
                        record("linear", f"{name} {n}x{k} Triton, {kind}", rows, skip=qwhy)
                        continue
                    record("linear", f"{name} {n}x{k} Triton, {kind}", rows,
                           lambda: tri[0].apply_weights(tri[1], inp), key=f"linear|{name}|triton|{tag}")
                    if aiter is None:
                        record("linear", f"{name} {n}x{k} AITER_LINEAR, {kind}", rows, skip=why)
                    else:
                        record("linear", f"{name} {n}x{k} AITER_LINEAR, {kind}", rows,
                               lambda: aiter[0].apply_weights(aiter[1], inp), key=f"linear|{name}|aiter|{tag}")
            del tri, aiter
            if not DRY:
                torch.cuda.empty_cache()
    finally:
        torch.set_default_dtype(torch.float32)


# ---------------------------------------------------------------------------------------------------- shared
@component("shared")
def bench_shared():
    """DeepseekV4MLP.forward on gfx1250 (no gate_up preshuffle there): gate_up_proj on the seam's MXFP8 copy or on
    bf16, silu_and_mul_mxfp8 (one launch: activation + down's MXFP8 input), down_proj."""
    from vllm.models.deepseek_v4.amd.silu_and_mul_mxfp8 import silu_and_mul_mxfp8

    import vllm.model_executor.kernels.linear.mxfp8.rocm_native as RN

    torch.set_default_dtype(torch.bfloat16)
    try:
        gu_t, gu_a, why_gu = linear_pair(2 * INTER, HIDDEN)
        dn_t, dn_a, why_dn = linear_pair(HIDDEN, INTER)
        limit = CFG["swiglu_limit"]

        def mlp(gu, dn, inp):
            gate_up = gu[0].apply_weights(gu[1], inp)
            values, scales = silu_and_mul_mxfp8(gate_up, limit)
            act = RN.QuantizedActivation(values, scales, gate_up.dtype, values.shape, RN.kMxfp8Dynamic)
            return dn[0].apply_weights(dn[1], act)

        for rows in ROWS:
            x = (torch.randn(rows, HIDDEN, generator=_LG, dtype=torch.float32) * 0.5).to(DEV, torch.bfloat16)
            for kind, tag in (("raw bf16 in", "raw"), ("MXFP8 in (seam's copy)", "q")):
                try:
                    inp = x if tag == "raw" else quantized(x)
                except Exception as e:  # noqa: BLE001
                    record("shared", f"shared expert, Triton linears, {kind}", rows,
                           skip=f"FAILED: quantize {type(e).__name__}: {str(e)[:120]}")
                    continue
                record("shared", f"shared expert, Triton linears, {kind}", rows,
                       lambda: mlp(gu_t, dn_t, inp), key=f"shared|triton|{tag}")
                if gu_a is None or dn_a is None:
                    record("shared", f"shared expert, AITER_LINEAR, {kind}", rows,
                           skip=why_gu if gu_a is None else why_dn)
                else:
                    record("shared", f"shared expert, AITER_LINEAR, {kind}", rows,
                           lambda: mlp(gu_a, dn_a, inp), key=f"shared|aiter|{tag}")
            g = gu_t[0].apply_weights(gu_t[1], x)
            record("shared", "  of which silu_and_mul_mxfp8", rows, lambda: silu_and_mul_mxfp8(g, limit),
                   key="shared|silu")
    finally:
        torch.set_default_dtype(torch.float32)


# ---------------------------------------------------------------------------------------------------- router
@component("router")
def bench_router():
    """What DeepseekV4MoE._forward_mega_moe_routed runs before the experts: self.gate(x), then fused_topk_bias."""
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import fused_topk_bias
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    cases = [("target", CFG["n_routed_experts"], CFG["num_experts_per_tok"]),
             ("draft", CFG["dspark_n_routed_experts"], CFG["dspark_num_experts_per_tok"])]
    # ReplicatedLinear's constructor asks the TP group for this rank and the group's size and nothing else; a
    # TP1 rank's answers stand in for the group (GateLinear.forward runs no collective).
    from vllm.distributed import parallel_state as ps

    if ps._TP is None:
        ps._TP = types.SimpleNamespace(rank_in_group=0, world_size=1)
    for name, experts, topk in cases:
        torch.set_default_dtype(torch.bfloat16)  # the loader's default dtype while the model is built
        try:
            gate = GateLinear(input_size=HIDDEN, output_size=experts, bias=False, out_dtype=torch.float32,
                              prefix=f"bench.{name}.gate")
        finally:
            torch.set_default_dtype(torch.float32)
        g = torch.Generator(device="cpu").manual_seed(experts)
        gate.weight.data = (torch.randn(experts, HIDDEN, generator=g) * HIDDEN**-0.5).to(gate.weight.dtype)
        gate = gate.to(DEV)
        bias = (torch.randn(experts, generator=g) * 0.1).to(DEV)
        tiers = [k for k in ("allow_rocm_bf16x3_router_gemm", "allow_fp32_router_gemm", "allow_cublas_router_gemm")
                 if getattr(gate, k, False)]
        note = f"gate weight {str(gate.weight.dtype).split('.')[-1]}, tiers {tiers or ['F.linear']}"

        def topk_of(x, logits):
            return fused_topk_bias(
                hidden_states=x, gating_output=logits, scoring_func="sqrtsoftplus", e_score_correction_bias=bias,
                topk=topk, renormalize=True, input_tokens=None, hash_indices_table=None,
                routed_scaling_factor=CFG["routed_scaling_factor"], bias_vl=None, image_sentinel_lo=0)

        for rows in ROWS:
            x = (torch.randn(rows, HIDDEN, generator=g) * 0.5).to(DEV, torch.bfloat16)
            logits_box = []

            def gemm():
                out = gate(x)
                return out[0] if isinstance(out, tuple) else out

            r = record("router", f"{name} {experts} experts: gate GEMM", rows, gemm, key=f"router|{name}|gemm",
                       note=note)
            if r["sync_us"] is None:
                logits_box.append(torch.randn(rows, experts, generator=g).to(DEV))
            else:
                logits_box.append(gemm())
            record("router", f"{name} {experts} experts: top-{topk} (fused_topk_bias)", rows,
                   lambda: topk_of(x, logits_box[0]), key=f"router|{name}|topk")
            record("router", f"{name} {experts} experts: GEMM + top-{topk}", rows,
                   lambda: topk_of(x, gemm()), key=f"router|{name}|both")


# ------------------------------------------------------------------------------------------------------ attn
# builders: port_checks/mla/gpu_check.py (synthetic caches, lists, decode_v4, opus_v41)
@component("attn")
def bench_attn():
    c = CFG
    H, D, ROPE = c["num_attention_heads"], c["head_dim"], c["qk_rope_head_dim"]
    NOPE, WINDOW, TOPK = D - ROPE, c["sliding_window"], c["index_topk"]
    G, R = c["o_groups"], c["o_lora_rank"]
    if DRY:
        for rows in ROWS:
            for s in ("today: single pass + inverse RoPE launch", "MLA_SPLITK (fused inverse RoPE)",
                      "MLA_AITER (Q quant + OPUS v41 + inverse RoPE)"):
                record("attn", s, rows, skip=NEEDS_GPU + " (cache writers are C++/HIP ops)")
            o = torch.randn(rows, 2, 16).to(torch.bfloat16)
            w = torch.randn(2, 4, 16).to(torch.bfloat16)
            record("attn", "wo_a bf16 einsum (tgd,grd->tgr)", rows, lambda: torch.einsum("tgd,grd->tgr", o, w),
                   key="attn|wo_a", note="dry: tiny shapes")
        return

    import vllm._custom_ops  # noqa: F401  (loads torch.ops._C)
    from vllm.models.deepseek_v41.amd import gfx1250_mla as g
    from vllm.models.deepseek_v41.common.ops.cache_utils import quantize_and_insert_k_cache
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    SCALE = 1.0 / (D**0.5)
    BS = 32
    COMP_BLOCKS, SWA_BLOCKS = 2048, 1024
    PC, PS = COMP_BLOCKS * BS, SWA_BLOCKS * BS
    gen = torch.Generator(device=DEV).manual_seed(1234)

    def randn(*shape):
        return torch.randn(shape, device=DEV, generator=gen)

    k_comp, k_swa = randn(PC, D).to(torch.bfloat16), randn(PS, D).to(torch.bfloat16)
    sink = (randn(H) * 0.5).float().contiguous()
    ang = randn(4096, ROPE // 2) * 3
    cos_sin = torch.cat((torch.cos(ang), torch.sin(ang)), dim=1).float().contiguous()
    comp4 = torch.zeros((COMP_BLOCKS, BS, 584), dtype=torch.uint8, device=DEV)
    swa4 = torch.zeros((SWA_BLOCKS, BS, 584), dtype=torch.uint8, device=DEV)
    slots_c = torch.arange(PC, device=DEV, dtype=torch.int64)
    slots_s = torch.arange(PS, device=DEV, dtype=torch.int64)
    quantize_and_insert_k_cache(k_comp, comp4, slots_c, BS, bytes_per_token=584)
    quantize_and_insert_k_cache(k_swa, swa4, slots_s, BS, bytes_per_token=584)
    v41_why = None
    try:
        BLOCK41 = (BS + BS + 4) * g.RECORD
        buf41 = torch.zeros((COMP_BLOCKS * BLOCK41,), dtype=torch.uint8, device=DEV)
        swa41 = torch.as_strided(buf41, (SWA_BLOCKS, BS, g.RECORD), (BLOCK41, g.RECORD, 1), 0)
        comp41 = torch.as_strided(buf41, (COMP_BLOCKS, BS, g.RECORD), (BLOCK41, g.RECORD, 1), BS * g.RECORD)
        quantize_and_insert_k_cache(k_comp, comp41, slots_c, BS, bytes_per_token=528)
        quantize_and_insert_k_cache(k_swa, swa41, slots_s, BS, bytes_per_token=528)
    except Exception as e:  # noqa: BLE001
        v41_why = f"FAILED: V4.1 records {type(e).__name__}: {str(e)[:120]}"
    sync()

    def lists(num):
        topk = torch.randint(0, PC, (num, TOPK), device=DEV, generator=gen, dtype=torch.int32)
        swa = torch.randint(0, PS, (num, WINDOW), device=DEV, generator=gen, dtype=torch.int32)
        topk_len = torch.full((num,), TOPK, device=DEV, dtype=torch.int32)
        swa_len = torch.full((num,), WINDOW, device=DEV, dtype=torch.int32)

        def pack(dense, lens):
            indptr = torch.zeros(num + 1, dtype=torch.int32, device=DEV)
            indptr[1:] = torch.cumsum(lens, 0)
            return dense.reshape(-1).contiguous(), indptr

        topk_flat, topk_ptr = pack(topk, topk_len)
        swa_flat, swa_ptr = pack(swa, swa_len)
        return topk, topk_len, topk_flat, topk_ptr, swa, swa_len, swa_flat, swa_ptr

    def decode_v4(q, L, splitk, positions=None, swa_only=False):
        """rocm_sparse_attn_decode as _forward_decode calls it."""
        topk, topk_len, topk_flat, topk_ptr, swa, swa_len, swa_flat, swa_ptr = L
        ops._GFX1250_MLA_SPLITK = splitk
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=DEV)
        try:
            ops.rocm_sparse_attn_decode(
                q=q, kv_cache=None if swa_only else comp4, swa_k_cache=swa4, swa_only=swa_only, topk_indices=None,
                topk_lens=None if swa_only else topk_len, swa_indices=swa, swa_lens=swa_len,
                swa_ragged_indices=swa_flat, swa_ragged_indptr=swa_ptr,
                topk_ragged_indices=None if swa_only else topk_flat,
                topk_ragged_indptr=None if swa_only else topk_ptr, attn_sink=sink, scale=SCALE, head_dim=D,
                nope_head_dim=NOPE, rope_head_dim=ROPE, output=out, inv_rope_positions=positions,
                inv_rope_cos_sin_cache=None if positions is None else cos_sin)
        finally:
            ops._GFX1250_MLA_SPLITK = False
        return out

    wo_a = (randn(G, R, H * D // G) * 0.02).to(torch.bfloat16)
    for rows in ROWS:
        q = randn(rows, H, D).to(torch.bfloat16)
        positions = torch.randint(0, 4096, (rows,), device=DEV, generator=gen)
        L = lists(rows)

        def today(swa_only=False):
            o = decode_v4(q, L, False, swa_only=swa_only)
            ops.rocm_inverse_rope_rows_(o, positions, cos_sin, ROPE)

        def opus():
            o = torch.empty(q.shape, dtype=torch.bfloat16, device=DEV)
            g.sparse_mla(q, o, swa41, L[6], L[7], comp41, L[2], L[3], sink, SCALE)
            ops.rocm_inverse_rope_rows_(o, positions, cos_sin, ROPE)

        for swa_only, tag in ((False, "topk"), (True, "swa")):
            kind = "512 top-k + 128 window keys" if not swa_only else "window only (ratio-0 layers)"
            record("attn", f"today: single pass + inverse RoPE launch, {kind}", rows,
                   lambda: today(swa_only), key=f"attn|today|{tag}")
            try:
                o_pre = decode_v4(q, L, False, swa_only=swa_only)
                record("attn", f"  of which the inverse RoPE launch, {kind}", rows,
                       lambda: ops.rocm_inverse_rope_rows_(o_pre, positions, cos_sin, ROPE),
                       key=f"attn|invrope|{tag}")
            except Exception as e:  # noqa: BLE001
                record("attn", f"  of which the inverse RoPE launch, {kind}", rows,
                       skip=f"FAILED: {type(e).__name__}: {str(e)[:140]}")
            record("attn", f"MLA_SPLITK (fused inverse RoPE), {kind}", rows,
                   lambda: decode_v4(q, L, True, positions, swa_only), key=f"attn|splitk|{tag}")
        if v41_why:
            record("attn", "MLA_AITER (Q quant + OPUS v41 + inverse RoPE)", rows, skip=v41_why)
        else:
            record("attn", "MLA_AITER (Q quant + OPUS v41 + inverse RoPE), top-k + window", rows, opus,
                   key="attn|opus|topk", note="patch 0033; in no run yet")
        o = randn(rows, G, H * D // G).to(torch.bfloat16)
        record("attn", "wo_a bf16 einsum (tgd,grd->tgr)", rows, lambda: torch.einsum("tgd,grd->tgr", o, wo_a),
               key="attn|wo_a")


# --------------------------------------------------------------------------------------------------- indexer
# builders: port_checks/indexer/gpu_check.py (make_cache, decode_scene, metadata, regular_dense and its DRY stubs)
@component("indexer")
def bench_indexer():
    from vllm.v1.attention.ops import rocm_gfx1250_mxfp4_indexer as idx

    c = CFG
    H, D, KEYB = c["index_n_heads"], c["index_head_dim"], 68
    TOPK = 16 if DRY else c["index_topk"]
    CAND = 16 if DRY else c["candidate_topk_blocks"]
    CAND_BLOCK = c["candidate_block_size"]
    GROUP = 1 + c["dspark_block_size"]
    MAX_MODEL_LEN = 4096 if DRY else 1048576
    BLOCK_SIZE = 64
    NEG_INF = float("-inf")
    idx._GROUP_ROWS = GROUP
    saved = (idx.NATIVE, idx.CANDIDATES, idx.ACTIVE)

    if DRY:
        _E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)

        def workspace(rows, width):
            return torch.empty((rows, width), dtype=torch.float32)

        idx._decode_workspace = workspace
        idx._cus = lambda: 4

        def topk_decode(logits, lens, out, k):
            out.fill_(-1)
            for r in range(logits.shape[0]):
                n = int(lens[r])
                if n > 0:
                    take = min(k, n)
                    out[r, :take] = logits[r, :n].topk(take).indices.to(torch.int32)

        idx._top_k_rows = topk_decode

        def select_candidates(logits, ks, ke, out):
            out.fill_(-1)
            for r in range(logits.shape[0]):
                b = int(ke[r])
                nb = -(-b // CAND_BLOCK)
                if nb <= 0:
                    continue
                row = torch.full((nb * CAND_BLOCK,), NEG_INF)
                row[:b] = logits[r, :b]
                score = row.view(nb, CAND_BLOCK).max(1).values
                score[nb - 1] = float("inf")
                take = min(out.shape[1], nb)
                out[r, :take] = score.topk(take).indices.to(torch.int32)

        def mask_candidates(logits, ke, cands):
            for r in range(logits.shape[0]):
                keep = torch.zeros(logits.shape[1], dtype=torch.bool)
                for cb in cands[r].tolist():
                    if cb >= 0:
                        keep[cb * CAND_BLOCK: cb * CAND_BLOCK + CAND_BLOCK] = True
                keep[int(ke[r]):] = False
                logits[r, ~keep] = NEG_INF

        # decode_rows imports the candidate source's selection from the layer module, which needs a GPU to import
        _layer = types.ModuleType("vllm.model_executor.layers.sparse_attn_indexer")
        _layer._select_candidate_blocks = lambda lg, ks, ke, k, block, out, rep: select_candidates(lg, ks, ke, out)
        sys.modules.setdefault(_layer.__name__, _layer)
        # ... and the regular path's mask kernel does not run in Triton's interpreter
        from vllm.v1.attention.ops import rocm_aiter_mla_sparse as _R

        _R._apply_candidate_mask_strided = lambda lg, ks, ke, cands, block, stride: mask_candidates(lg, ke, cands)

        def regular_dense(q, cache, w, lens, bt, width):
            out = torch.full((q.shape[0], width), NEG_INF)
            n_keys = cache.shape[1]
            for r in range(q.shape[0]):
                n = int(lens[r])
                if not n:
                    continue
                need = -(-n // n_keys)
                blocks = cache[bt[r, :need].long()].reshape(need, -1)
                vals = blocks[:, : n_keys * D // 2].reshape(-1, D // 2)[:n]
                codes = blocks[:, n_keys * D // 2:].reshape(-1, D // 32)[:n]
                nib = torch.stack([vals & 0xF, vals >> 4], -1).reshape(n, D).long()
                v = _E2M1[nib & 7] * torch.where((nib & 8) != 0, -1.0, 1.0)
                k = v * torch.pow(2.0, codes.double() - 127.0).repeat_interleave(32, dim=-1)
                out[r, :n] = (torch.relu(k @ q[r].float().double().T) * w[r].double()).sum(1).float()
            return out
    else:
        import vllm._custom_ops  # noqa: F401
        from vllm.model_executor.kernels.attention.dsa.candidate_blocks import select_candidate_blocks
        from vllm.v1.attention.ops import rocm_aiter_mla_sparse as R
        from vllm.v1.worker.workspace import init_workspace_manager

        init_workspace_manager(DEV)
        workspace = R._decode_logits_workspace

        def topk_decode(logits, lens, out, k):
            torch.ops._C.top_k_per_row_decode(logits, 1, lens, out, logits.shape[0], logits.stride(0),
                                              logits.stride(1), k)

        def select_candidates(logits, ks, ke, out):
            select_candidate_blocks(logits, ks, ke, out.shape[1], CAND_BLOCK, out)

        def mask_candidates(logits, ke, cands):
            R._apply_candidate_mask_strided(logits, None, ke, cands, CAND_BLOCK, 1)

        def regular_dense(q, cache, w, lens, bt, width):
            return R.rocm_fp8_paged_mqa_logits(q.unsqueeze(1), cache.unsqueeze(-2), w, lens, bt, None,
                                               max_model_len=width, cache_layout=R.INDEXER_K_LAYOUT_MXFP4)

    def make_cache(num_blocks, block_keys, pad=4 * 901):
        stride = block_keys * KEYB + pad
        big = torch.empty((num_blocks, stride), dtype=torch.uint8, device=DEV)
        g = torch.Generator(device=DEV).manual_seed(1234 + num_blocks)
        big.random_(0, 256, generator=g)
        lo, hi = block_keys * (D // 2), block_keys * KEYB
        big[:, lo:hi] = torch.randint(121, 131, (num_blocks, hi - lo), dtype=torch.uint8, device=DEV, generator=g)
        return big[:, :hi].view(num_blocks, block_keys, KEYB)

    def scene(rows, keys, block_keys):
        reqs = -(-rows // GROUP)
        per_req = -(-keys // block_keys)
        num_blocks = reqs * per_req + 16
        cache = make_cache(num_blocks, block_keys)
        g = torch.Generator(device="cpu").manual_seed(rows * 7919 + keys)
        perm = torch.randperm(num_blocks, generator=g)[: reqs * per_req].view(reqs, per_req)
        table = torch.zeros((reqs, per_req + 2), dtype=torch.int32)
        table[:, :per_req] = perm.to(torch.int32)
        row_req = torch.arange(rows) // GROUP
        lens = (keys - (GROUP - 1) + torch.arange(rows) % GROUP).clamp_(min=0).to(torch.int32)
        q = (torch.randn(rows, H, D, generator=g) * 2).to(torch.float8_e4m3fn)
        w = torch.rand(rows, H, generator=g) + 0.05
        return cache, table[row_req].contiguous().to(DEV), lens.to(DEV), q.to(DEV), w.to(DEV)

    def metadata(lens, bt):
        return types.SimpleNamespace(seq_lens=lens.unsqueeze(-1), block_table=bt, requires_padding=False,
                                     decode_lens=torch.ones(lens.shape[0], dtype=torch.int32, device=DEV))

    def new_layer(native, candidates, *a):
        idx.NATIVE, idx.CANDIDATES, idx.ACTIVE = native, candidates, True
        try:
            assert idx.decode_rows(*a), "decode_rows left the rows to the regular path"
        finally:
            idx.NATIVE, idx.CANDIDATES, idx.ACTIVE = saved

    try:
        for ctx in CTX:
            for rows in ROWS:
                top = torch.empty((rows, TOPK), dtype=torch.int32, device=DEV)
                cands = torch.full((rows, CAND), -1, dtype=torch.int32, device=DEV)
                # layers of ratio 2 that score every key (2, 8, 14)
                for ratio, publish, name, key in ((2, False, "full, ratio 2", "full2"),
                                                  (1, True, "full, ratio 1 + candidate source", "src")):
                    block_keys, keys, width = BLOCK_SIZE // ratio, ctx // ratio, MAX_MODEL_LEN // ratio
                    cache, bt, lens, q, w = scene(rows, keys, block_keys)
                    md = metadata(lens, bt)

                    def regular():
                        lg = regular_dense(q, cache, w, lens, bt, width)
                        if publish:
                            select_candidates(lg, None, lens, cands)
                        topk_decode(lg, lens, top, TOPK)

                    record("indexer", f"{name}: regular", rows, regular, ctx=ctx, key=f"indexer|{key}|regular")
                    record("indexer", f"{name}: INDEXER_NATIVE", rows,
                           lambda: new_layer(True, False, q, cache, w, md, rows, top, TOPK, width,
                                             cands if publish else None, CAND_BLOCK if publish else 0, publish),
                           ctx=ctx, key=f"indexer|{key}|native")
                # consumers (24..36) on the ratio-1 scene, another layer's queries, the source's candidates
                regular()
                sync()
                width = MAX_MODEL_LEN

                def regular_consumer():
                    lg = regular_dense(q, cache, w, lens, bt, width)
                    mask_candidates(lg, lens, cands)
                    topk_decode(lg, lens, top, TOPK)

                args = (q, cache, w, md, rows, top, TOPK, width, cands, CAND_BLOCK, False)
                record("indexer", "consumer: regular (dense, mask)", rows, regular_consumer, ctx=ctx,
                       key="indexer|consumer|regular")
                record("indexer", "consumer: INDEXER_NATIVE (dense, mask)", rows,
                       lambda: new_layer(True, False, *args), ctx=ctx, key="indexer|consumer|native")
                record("indexer", "consumer: INDEXER_CANDIDATES", rows,
                       lambda: new_layer(True, True, *args), ctx=ctx, key="indexer|consumer|candidates")
                del cache
                if not DRY:
                    torch.cuda.empty_cache()
    finally:
        idx.NATIVE, idx.CANDIDATES, idx.ACTIVE = saved


# ------------------------------------------------------------------------------------------------------ meta
# builders: port_checks/draft/gpu_check.py part A
@component("meta")
def bench_meta():
    if DRY:
        for rows in ROWS:
            record("meta", "SWA decode metadata (vLLM ops / swa_decode_meta)", rows,
                   skip=NEEDS_GPU + " (ops/swa_decode_meta imports only with a GPU)")
        return
    from vllm.models.deepseek_v41.amd.ops import swa_decode_meta as sdm
    from vllm.v1.attention.backends.mla import sparse_swa
    from vllm.v1.attention.backends.mla.sparse_swa import get_dspark_swa_index_width
    from vllm.v1.attention.ops.metadata import compute_token_to_req_indices
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import build_ragged_indices_from_dense

    WINDOW, N_SPEC, BLOCK_SIZE = CFG["sliding_window"], CFG["dspark_block_size"], 64
    nc_width = get_dspark_swa_index_width(WINDOW, N_SPEC)
    max_tokens, max_reqs = 4096, 1024
    gen = torch.Generator().manual_seed(0)

    def batch(num_reqs, q):
        n = num_reqs * q
        prefix = torch.randint(0, 3000, (num_reqs,), generator=gen)
        seq_lens = (prefix + q).to(torch.int32)
        qsl = (torch.arange(num_reqs + 1) * q).to(torch.int32)
        blocks = int(seq_lens.max()) // BLOCK_SIZE + 1
        table = torch.randperm(num_reqs * blocks, generator=gen).view(num_reqs, blocks)
        slot = torch.arange(n, dtype=torch.int64)
        replay = torch.zeros(max_reqs + 1, dtype=torch.int32)
        return n, seq_lens.to(DEV), qsl.to(DEV), table.to(torch.int32).to(DEV), slot.to(DEV), replay.to(DEV)

    def buffers(width):
        return dict(
            indices=torch.full((max_tokens, 1, width), -7, dtype=torch.int32, device=DEV),
            lens=torch.full((max_tokens,), -7, dtype=torch.int32, device=DEV),
            valid=torch.zeros(max_tokens, dtype=torch.bool, device=DEV),
            t2r=torch.zeros(max_tokens, dtype=torch.int32, device=DEV),
            ragged=torch.full((max_tokens * width,), -7, dtype=torch.int32, device=DEV),
            indptr=torch.full((max_tokens + 1,), -7, dtype=torch.int32, device=DEV),
            counts=torch.zeros(max_tokens, dtype=torch.int32, device=DEV))

    def reference(b, n, seq_lens, qsl, table, slot, replay, noncausal, width):
        valid = b["valid"][:n]
        torch.ge(slot, 0, out=valid)
        compute_token_to_req_indices(qsl, b["t2r"], n, n)
        b["lens"][n:] = 0
        if noncausal:
            sparse_swa._COMPUTE_DSPARK_NONCAUSAL_SWA_INDICES_KERNEL(
                b["indices"], b["lens"], WINDOW, width, qsl, seq_lens, b["t2r"], valid, table, BLOCK_SIZE,
                num_tokens=n, token_offset=0)
        else:
            sparse_swa._COMPUTE_SWA_INDICES_AND_LENS_KERNEL(
                b["indices"], b["lens"], WINDOW, width, b["lens"], b["lens"], qsl, seq_lens, b["t2r"], valid, table,
                BLOCK_SIZE, replay, num_tokens=n, token_offset=0)
        build_ragged_indices_from_dense(b["indices"][:n].reshape(n, width), b["lens"][:n])

    def fused(b, n, seq_lens, qsl, table, slot, replay, noncausal):
        compute_token_to_req_indices(qsl, b["t2r"], n, n)
        sdm.launch(slot, b["valid"][:n], b["indices"], b["lens"], b["ragged"], b["indptr"], b["counts"], qsl,
                   seq_lens, b["t2r"], table, replay, n, WINDOW, BLOCK_SIZE, noncausal=noncausal)

    for rows in ROWS:
        # the target step: rows = requests x 6 causal rows; the draft block: 5 non-causal rows a request
        reqs = max(1, rows // (1 + N_SPEC))
        for name, q, noncausal, width in (("target rows", 1 + N_SPEC, False, WINDOW),
                                          ("draft block", N_SPEC, True, nc_width)):
            a = batch(reqs, q)
            ref, new = buffers(width), buffers(width)
            record("meta", f"{name} ({reqs} requests x {q}): vLLM ops", rows,
                   lambda: reference(ref, *a, noncausal, width), key=f"meta|{name}|ops",
                   note="per step, one SWA group")
            record("meta", f"{name} ({reqs} requests x {q}): swa_decode_meta.launch", rows,
                   lambda: fused(new, *a, noncausal), key=f"meta|{name}|fused")


# ------------------------------------------------------------------------------------------------ projection
def projection(results, rows, ctx, recipe, aiter_linear_min_m=256):
    """Sum of b2b / sync microseconds over the target layers for one recipe ('off' | 'round1'); returns
    (b2b_total, sync_total, lines, missing)."""
    by = {}
    for r in results:
        if r["rows"] == rows and r["sync_us"] is not None and r["ctx"] in (None, ctx):
            by[r["key"]] = r
    on = recipe == "round1"
    lin = "aiter" if on and rows >= aiter_linear_min_m else "triton"
    seam = "fused+mxfp8" if on else "existing"
    seam_in = "q" if on else "raw"  # the first GEMM after a seam reads the seam's MXFP8 copy with ..._MHC_FUSED_MXFP8
    attn = "splitk" if on else "today"
    native = "native" if on else "regular"
    L = LAYERS
    plan = [
        ("mHC seams with a post block", f"mhc|{seam}|post", MULT["seam_post"]),
        ("mHC seams without (layer 0, after Engram)", f"mhc|{seam}|nopost", MULT["seam_nopost"]),
        ("fused_wqa_wkv", f"linear|fused_wqa_wkv|{lin}|{seam_in}", L),
        ("wq_b", f"linear|wq_b|{lin}|q", L),
        ("wo_b", f"linear|wo_b|{lin}|raw", L),
        ("indexer wq_b", f"linear|indexer_wq_b|{lin}|q", len(INDEX_LAYERS)),
        ("engram wkv", f"linear|engram_wkv|{lin}|raw", MULT["engram"]),
        ("attention decode kernel(s), top-k layers", f"attn|{attn}|topk", MULT["attn_topk"]),
        ("attention decode kernel(s), window-only layers", f"attn|{attn}|swa", MULT["attn_swa"]),
        ("wo_a einsum", "attn|wo_a", L),
        ("indexer, full ratio-2 layers", f"indexer|full2|{native}", MULT["index_full2"]),
        ("indexer, candidate source layer", f"indexer|src|{native}", MULT["index_src"]),
        ("indexer, consumer layers", f"indexer|consumer|{'candidates' if on else 'regular'}",
         MULT["index_consumer"]),
        ("router GEMM + top-k", "router|target|both", L),
        ("shared expert", f"shared|{lin}|{seam_in}", L),
    ]
    b2b = syn = 0.0
    lines, missing = [], []
    for name, key, count in plan:
        r = by.get(key)
        if r is None or count == 0:
            if count:
                missing.append(f"{name} [{key}]")
            continue
        b2b += r["b2b_us"] * count
        syn += r["sync_us"] * count
        lines.append((name, count, r["b2b_us"], r["b2b_us"] * count, r["sync_us"] * count))
    return b2b, syn, lines, missing


NOT_IN_PROJECTION = [
    "MegaMoE (routed experts, dispatch/combine): mega_moe_repro.sh TIME=1",
    "q/kv RMSNorm (+ query quant), q norm + RoPE + KV insert, the compressor of the ratio layers",
    "the indexer's own query path besides wq_b (weights projection, q quant) and the top-k ragged pack",
    "Engram (hash gather, its attention), embedding, the head (hc_head, LM head), sampling",
    "the 3 DSpark draft layers and their MoE, the per-step metadata builds (the `meta` rows are per step)",
    "host time between launches beyond what b2b contains, DP sync, CUDA-graph replay effects",
]


def print_table(results, out=sys.stdout):
    w = out.write
    w("\n=== layer_bench: microseconds a call (sync = each call synchronized, b2b = back to back) ===\n")
    w(f"{'comp':<9s}{'setting':<58s}{'ctx':>8s}")
    rows_all = sorted({r["rows"] for r in results})
    for rows in rows_all:
        w(f" | {'rows ' + str(rows):^17s}")
    w("\n" + " " * 75)
    for _ in rows_all:
        w(f" | {'sync':>8s} {'b2b':>8s}")
    w("\n")
    seen = []
    for r in results:
        k = (r["component"], r["setting"], r["ctx"])
        if k not in seen:
            seen.append(k)
    notes = []
    for comp, setting, ctx in seen:
        w(f"{comp:<9s}{setting[:57]:<58s}{str(ctx or '-'):>8s}")
        for rows in rows_all:
            hit = [r for r in results if (r["component"], r["setting"], r["ctx"], r["rows"]) == (comp, setting, ctx, rows)]
            if not hit:
                w(f" | {'':>8s} {'':>8s}")
            elif hit[0]["sync_us"] is None:
                w(f" | {'n/a':>8s} {'n/a':>8s}")
                if hit[0]["note"] and (comp, setting, hit[0]["note"]) not in notes:
                    notes.append((comp, setting, hit[0]["note"]))
            else:
                w(f" | {hit[0]['sync_us']:8.1f} {hit[0]['b2b_us']:8.1f}")
        w("\n")
    if notes:
        w("\nn/a rows:\n")
        for comp, setting, note in notes:
            w(f"  {comp}: {setting}: {note}\n")
    w(f"\n=== projection for {LAYERS} target layers (b2b microseconds; `sync` total in brackets) ===\n")
    w("multiplicities a step: " + ", ".join(f"{k}={v}" for k, v in MULT.items()) +
      f", index layers={len(INDEX_LAYERS)}, linears/router/shared/wo_a={LAYERS}\n")
    ctxs = sorted({r["ctx"] for r in results if r["ctx"] is not None}) or [None]
    for rows in rows_all:
        for ctx in ctxs:
            for recipe, label in (("off", "all switches off"),
                                  ("round1", "round-1 switches on (MHC_FUSED+MXFP8, AITER_LINEAR from 256 rows, "
                                             "MLA_SPLITK, INDEXER_NATIVE+CANDIDATES)")):
                b2b, syn, lines, missing = projection(results, rows, ctx, recipe)
                w(f"\nrows {rows}, ctx {ctx or '-'}: {label}: {b2b / 1e3:.2f} ms b2b [{syn / 1e3:.2f} ms sync]"
                  f"{'  INCOMPLETE' if missing else ''}\n")
                for name, count, each, tot, _ in lines:
                    w(f"    {name:<48s} {count:>3d} x {each:8.1f} = {tot / 1e3:7.2f} ms\n")
                for m in missing:
                    w(f"    missing: {m}\n")
    w("\nnot in the projection:\n")
    for line in NOT_IN_PROJECTION:
        w(f"  - {line}\n")
    out.flush()


def main():
    dev = "CPU, DRY (Triton interpreter, tiny shapes: the times mean nothing)" if DRY else torch.cuda.get_device_name(0)
    print(f"layer_bench: {dev}; rows {ROWS}; ctx {CTX}; iters {ITERS}, burst {BURST}; hidden {HIDDEN}; "
          f"{LAYERS} target layers; config: {CFG_SOURCE}", flush=True)
    with torch.inference_mode():
        for run in (bench_mhc, bench_linear, bench_shared, bench_router, bench_attn, bench_indexer, bench_meta):
            run()
    print_table(RESULTS)
    if ARGS.out:
        os.makedirs(ARGS.out, exist_ok=True)
        path = os.path.join(ARGS.out, "layer_bench_dry.json" if DRY else "layer_bench.json")
        proj = {}
        for rows in ROWS:
            for ctx in CTX:
                for recipe in ("off", "round1"):
                    b2b, syn, lines, missing = projection(RESULTS, rows, ctx, recipe)
                    proj[f"rows{rows}_ctx{ctx}_{recipe}"] = dict(b2b_us=b2b, sync_us=syn, missing=missing,
                                                                  parts=[list(x) for x in lines])
        with open(path, "w") as f:
            json.dump(dict(device=dev, dry=DRY, rows=ROWS, ctx=CTX, iters=ITERS, burst=BURST, layers=LAYERS,
                           multiplicities=MULT, config=CFG_SOURCE, results=RESULTS, projection=proj,
                           not_in_projection=NOT_IN_PROJECTION), f, indent=1)
        print(f"\nwrote {path}")
    print("done", flush=True)


if __name__ == "__main__":
    main()
