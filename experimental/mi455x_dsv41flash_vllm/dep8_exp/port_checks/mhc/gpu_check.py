#!/usr/bin/env python3
"""GPU check of the gfx1250 fused mHC seam (VLLM_DSV41_GFX1250_MHC_FUSED=1).

Standalone: needs one MI455X GPU and the image's vLLM (patched or not), no
server. On the same random inputs at DeepSeek-V4.1-Flash's shapes (hidden 5120,
4 streams, Sinkhorn 20) it runs

  existing  what vLLM runs on gfx1250 today (MHCPreDelayedOp.forward_hip without
            a norm weight: aiter module_mhc + Triton pre-mix, then RMSNorm, then
            the MXFP8 quantization the first GEMM would do)
  fused     what the switch runs: rocm_aiter_ops.mhc_mega_post_pre_delayed_rms_norm
            (one AITER Mega-MHC launch), and its MXFP8-output variant
  ref       the fp32 torch reference

and prints, per token count and seam kind (with a post block / without, as
after Engram), the errors, a PASS/FAIL line and the time of both paths. It also
captures the fused seam in a CUDA graph and replays it on new inputs, as
serving does. Exit code 0 = every line passed.

  T=...  post=1  kernel=asm16  PASS  layer_input cos=... rel=... | residual ... | gates ... | mxfp8 ...
  time T=...  existing ... us  fused ... us  fused+mxfp8 ... us  (existing+quant ... us)
"""

import argparse
import os
import sys
import time
from types import SimpleNamespace

import torch

HIDDEN = 5120
HC = 4
EPS = 1e-6
POST_ALPHA = 2.0
SINKHORN = 20


def make_inputs(tokens, device, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)

    def rn(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).to(device)

    inp = SimpleNamespace()
    inp.residual = rn(tokens, HC, HIDDEN).to(torch.bfloat16)
    inp.sublayer = rn(tokens, HIDDEN, scale=0.7).to(torch.bfloat16)
    inp.fn = rn(HC * (2 + HC), HC * HIDDEN, scale=(HC * HIDDEN) ** -0.5).contiguous()
    inp.scale = torch.tensor([0.6, 0.4, 0.5], dtype=torch.float32, device=device)
    inp.base = rn(HC * (2 + HC), scale=0.3)
    inp.norm_w = (1.0 + rn(HIDDEN, scale=0.1)).to(torch.bfloat16)
    return inp


def seam_args(inp):
    return (inp.fn, inp.scale, inp.base, EPS, EPS, EPS, POST_ALPHA, SINKHORN)


def reference(inp, pre_mix, post):
    """fp32 torch: returns residual, post_mix, comb_mix, normed layer input, next_pre."""
    import vllm.model_executor.kernels.mhc as k

    residual = inp.residual.float()
    if post is not None:
        residual = k.mhc_post_torch(inp.sublayer.float(), residual, post[0], post[1])
    post_mix, comb_mix, x, next_pre = k.mhc_pre_delayed_torch(
        residual, *seam_args(inp), pre_mix=pre_mix
    )
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * inp.norm_w.float()
    return residual, post_mix, comb_mix, x, next_pre


def existing_ops():
    """vLLM's ops as the layer holds them, dispatched to their ROCm methods."""
    import vllm.model_executor.layers.mhc as layer_mhc

    # this path is the one a norm weight is not passed to
    layer_mhc.HAS_AITER_MHC_FUSED_POST_PRE_DELAYED_RMS_NORM = False

    def make(cls):
        op = cls.__new__(cls)
        torch.nn.Module.__init__(op)
        op._forward_method = op.forward_hip
        return op

    pre = make(layer_mhc.MHCPreDelayedOp)
    pre._post = make(layer_mhc.MHCPostOp)
    return pre


def existing(op, inp, pre_mix, post):
    from vllm import ir

    kwargs = {}
    if post is not None:
        kwargs = dict(
            sublayer_out=inp.sublayer, post_layer_mix=post[0], comb_res_mix=post[1]
        )
    residual, post_mix, comb_mix, x, next_pre = op.forward_hip(
        inp.residual, *seam_args(inp), pre_mix=pre_mix, **kwargs
    )
    x = ir.ops.rms_norm(x, inp.norm_w, EPS)
    return residual, post_mix, comb_mix, x, next_pre


def fused(inp, fn_packed, pre_mix, post, mxfp8=False):
    from vllm._aiter_ops import rocm_aiter_ops as ops

    residual_out = torch.empty_like(inp.residual) if post is not None else None
    call = (
        ops.mhc_mega_post_pre_delayed_rms_norm_mxfp8
        if mxfp8
        else ops.mhc_mega_post_pre_delayed_rms_norm
    )
    out = call(
        inp.residual,
        fn_packed,
        *seam_args(inp)[1:],
        pre_mix,
        inp.sublayer if post is not None else None,
        post[0] if post is not None else None,
        post[1] if post is not None else None,
        inp.norm_w,
        EPS,
        residual_out,
    )
    residual = inp.residual if residual_out is None else residual_out
    return (residual, *out)


def err(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    diff = (a - b).abs().max().item()
    rel = diff / max(b.abs().max().item(), 1e-30)
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    return diff, rel, cos


def kernel_name(tokens, out_dtype, has_post, identity_pre):
    """Which AITER kernel a fused call runs (asm tile or HIP variant)."""
    try:
        from aiter.jit.utils.chip_info import get_gfx_runtime
        from aiter.ops import mega_mhc as m

        arch = get_gfx_runtime()
        tile = m._asm_tile(
            arch, tokens, HIDDEN, out_dtype, has_post, identity_pre, out_dtype == "mxfp8"
        )
        if tile is not None:
            return f"asm{tile}"
        cus = torch.cuda.get_device_properties(0).multi_processor_count
        return "hip:" + m._select_gfx1250_variant(tokens, cus, HIDDEN)[0]
    except Exception as e:  # noqa: BLE001
        return f"?({type(e).__name__})"


def timed(fn, iters):
    for _ in range(max(5, iters // 10)):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def check_seam(op, tokens, with_post, device, args):
    from vllm._aiter_ops import rocm_aiter_ops as ops
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        dequant_mxfp8_to_bf16,
        mxfp8_e4m3_quantize,
    )

    inp = make_inputs(tokens, device, seed=1000 + tokens)
    fn_packed = ops.mega_mhc_pack_fn(inp.fn)
    # realistic gates: those the reference computes for another residual
    other = make_inputs(tokens, device, seed=5000 + tokens)
    _, g_post, g_comb, _, g_pre = reference(other, None, None)
    pre_mix = g_pre.contiguous()
    post = (g_post.contiguous(), g_comb.contiguous()) if with_post else None

    ref = reference(inp, pre_mix, post)
    old = existing(op, inp, pre_mix, post)
    new = fused(inp, fn_packed, pre_mix, post)
    new8 = fused(inp, fn_packed, pre_mix, post, mxfp8=True)
    torch.cuda.synchronize()

    names = ("residual", "post_mix", "comb_mix", "layer_input", "next_pre")
    e_new = {n: err(new[i], old[i]) for i, n in enumerate(names)}
    e_new_ref = {n: err(new[i], ref[i]) for i, n in enumerate(names)}
    e_old_ref = {n: err(old[i], ref[i]) for i, n in enumerate(names)}
    finite = all(bool(torch.isfinite(t.float()).all()) for t in new[:5])
    gates = max(e_new[n][0] for n in ("post_mix", "comb_mix", "next_pre"))
    gates_new_ref = max(e_new_ref[n][0] for n in ("post_mix", "comb_mix", "next_pre"))
    gates_old_ref = max(e_old_ref[n][0] for n in ("post_mix", "comb_mix", "next_pre"))

    # MXFP8 output: the same bf16 layer input, and a quantization of it the
    # first GEMM can read (row-major uint8 E8M0 scales, [T, H / 32])
    x8, values, scales = new8[3], new8[5], new8[6]
    same_x = bool(torch.equal(x8, new[3]))
    q_ref, s_ref = mxfp8_e4m3_quantize(x8)
    layout_ok = (
        values.shape == (tokens, HIDDEN)
        and values.dtype == torch.float8_e4m3fn
        and scales.shape == (tokens, HIDDEN // 32)
        and scales.dtype == torch.uint8
    )
    bitexact = layout_ok and bool(
        torch.equal(values.view(torch.uint8), q_ref.view(torch.uint8))
        and torch.equal(scales, s_ref.view(torch.uint8).view(scales.shape))
    )
    deq = dequant_mxfp8_to_bf16(values, scales) if layout_ok else torch.zeros_like(x8)
    deq_ref = dequant_mxfp8_to_bf16(q_ref, s_ref.view(torch.uint8).view(tokens, -1))
    q_err, q_err_ref = err(deq, x8), err(deq_ref, x8)

    ok = (
        finite
        and e_new["layer_input"][2] >= args.cos
        and e_new["layer_input"][1] <= args.rel
        and e_new["residual"][2] >= 0.99999
        and (gates <= args.gate_tol or gates_new_ref <= 3 * gates_old_ref + 1e-5)
        and layout_ok
        and q_err[2] >= 0.999
        and q_err[0] <= 1.5 * q_err_ref[0] + 1e-6
        and err(new8[0], new[0])[0] == 0.0
    )
    kern = kernel_name(tokens, "bf16", with_post, False)
    print(
        f"T={tokens:<5d} post={int(with_post)} kernel={kern:<22s} "
        f"{'PASS' if ok else 'FAIL'}  "
        f"layer_input cos={e_new['layer_input'][2]:.7f} rel={e_new['layer_input'][1]:.2e} "
        f"(vs ref: fused {e_new_ref['layer_input'][1]:.2e}, existing "
        f"{e_old_ref['layer_input'][1]:.2e}) | residual max={e_new['residual'][0]:.2e} "
        f"cos={e_new['residual'][2]:.7f} | gates max={gates:.2e} (vs ref: fused "
        f"{gates_new_ref:.2e}, existing {gates_old_ref:.2e}) | mxfp8 "
        f"kernel={kernel_name(tokens, 'mxfp8', with_post, False)} same_bf16={int(same_x)} "
        f"bitexact_vs_vllm_quant={int(bitexact)} dequant cos={q_err[2]:.6f} "
        f"max={q_err[0]:.2e} (vllm quant {q_err_ref[0]:.2e})",
        flush=True,
    )

    if args.time:
        iters = 200 if tokens <= 512 else 40
        t_old = timed(lambda: existing(op, inp, pre_mix, post), iters)
        t_oldq = timed(
            lambda: mxfp8_e4m3_quantize(existing(op, inp, pre_mix, post)[3]), iters
        )
        t_new = timed(lambda: fused(inp, fn_packed, pre_mix, post), iters)
        t_new8 = timed(lambda: fused(inp, fn_packed, pre_mix, post, True), iters)
        print(
            f"time T={tokens:<5d} post={int(with_post)}  existing {t_old:8.1f} us  "
            f"fused {t_new:8.1f} us  fused+mxfp8 {t_new8:8.1f} us  "
            f"(existing+quant {t_oldq:8.1f} us)  speedup {t_old / t_new:.2f}x",
            flush=True,
        )
    return ok


def check_graph(tokens, device):
    """Capture the fused seam (both outputs) in a CUDA graph on a fresh stream,
    after one eager call there, and replay it on new inputs."""
    from vllm._aiter_ops import rocm_aiter_ops as ops

    inp = make_inputs(tokens, device, seed=77)
    nxt = make_inputs(tokens, device, seed=78)
    fn_packed = ops.mega_mhc_pack_fn(inp.fn)
    _, g_post, g_comb, _, g_pre = reference(nxt, None, None)
    pre_mix, post = g_pre.contiguous(), (g_post.contiguous(), g_comb.contiguous())
    stream = torch.cuda.Stream(device=device)
    ok = True
    for mxfp8 in (False, True):
        with torch.cuda.stream(stream):
            fused(inp, fn_packed, pre_mix, post, mxfp8)  # scratch on this stream
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = fused(inp, fn_packed, pre_mix, post, mxfp8)
            inp.residual.copy_(nxt.residual)
            inp.sublayer.copy_(nxt.sublayer)
            graph.replay()
            torch.cuda.synchronize()
            replayed = [t.clone() for t in captured]
            eager = fused(inp, fn_packed, pre_mix, post, mxfp8)
            torch.cuda.synchronize()
        worst = max(
            (a.float() - b.float()).abs().max().item() for a, b in zip(replayed, eager)
        )
        good = worst == 0.0
        ok = ok and good
        print(
            f"graph T={tokens} mxfp8={int(mxfp8)} {'PASS' if good else 'FAIL'}  "
            f"replay vs eager max err={worst:.2e}",
            flush=True,
        )
        inp = make_inputs(tokens, device, seed=77)
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default="1,6,32,256,1024,1536,4096")
    p.add_argument("--cos", type=float, default=0.9999)
    p.add_argument("--rel", type=float, default=2e-2)
    p.add_argument("--gate-tol", type=float, default=5e-3)
    p.add_argument("--no-time", dest="time", action="store_false")
    p.add_argument("--dry", action="store_true", help="CPU: the reference only")
    args = p.parse_args()
    tokens = [int(t) for t in args.tokens.split(",")]

    if args.dry:
        for t in tokens:
            inp = make_inputs(t, torch.device("cpu"), 1)
            _, g_post, g_comb, _, g_pre = reference(inp, None, None)
            out = reference(inp, g_pre, (g_post, g_comb))
            print("dry", t, [tuple(o.shape) for o in out], float(out[3].abs().max()))
        return 0

    device = torch.device("cuda:0")
    import aiter
    from aiter.jit.utils.chip_info import get_gfx_runtime

    props = torch.cuda.get_device_properties(0)
    print(
        f"mhc gpu_check: arch={get_gfx_runtime()} cus={props.multi_processor_count} "
        f"aiter={getattr(aiter, '__version__', '?')} "
        f"AITER_MEGA_MHC_ASM={os.environ.get('AITER_MEGA_MHC_ASM', '(unset: asm on)')}",
        flush=True,
    )
    op = existing_ops()
    ok = True
    with torch.inference_mode():
        for t in tokens:
            for with_post in (True, False):
                try:
                    ok = check_seam(op, t, with_post, device, args) and ok
                except Exception as e:  # noqa: BLE001
                    ok = False
                    print(f"T={t} post={int(with_post)} FAIL  {type(e).__name__}: {e}")
        for t in (6, 192):
            try:
                ok = check_graph(t, device) and ok
            except Exception as e:  # noqa: BLE001
                ok = False
                print(f"graph T={t} FAIL  {type(e).__name__}: {e}")
    print(f"done: {'ALL PASS' if ok else 'FAILED'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
