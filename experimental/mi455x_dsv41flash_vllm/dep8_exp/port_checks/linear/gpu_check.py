"""GPU check for VLLM_DSV41_GFX1250_AITER_LINEAR (MXFP8 linears on AITER's gfx1250 FlyDSL GEMMs).

For DeepSeek-V4.1-Flash's dense MXFP8 linear shapes and M in 1, 32, 192, 4096 it runs the same random MXFP8 weight
(E4M3, 32x32 E8M0 block scales) and the same activation through RocmDotScaledMxfp8LinearKernel twice: with the switch
off (vLLM's Triton block32 GEMM, today's path) and with it on (AITER's FlyDSL GEMM on a preshuffled copy), and compares
both with an fp32 reference computed from the decoded bytes. It then times both and replays the AITER path from a CUDA
graph. One GPU, no server. Run it through gpu_check.sh (it mounts the patched rocm_native.py over the image's).

A line per (shape, M):
  wq_b N=32768 K=1280 M=192 | aiter cos=... err=... | triton cos=... err=... | a-vs-t=... | us aiter=... triton=...
  x... | raw us aiter=... triton=... | PASS
err = max|y - ref| / max|ref|. PASS needs the layer routed to AITER, cos >= 0.9999 and err <= 0.02 on both the
pre-quantized and the raw-activation call. The last line is `RESULT: PASS (n/n)` or `RESULT: FAIL (...)`.
"""

import os
import sys
import time

os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
ENV = "VLLM_DSV41_GFX1250_AITER_LINEAR"
os.environ.pop(ENV, None)
# compare AITER with Triton at every M, whatever the serving threshold is
os.environ.setdefault("VLLM_DSV41_GFX1250_AITER_LINEAR_MIN_M", "0")

import torch  # noqa: E402

import vllm.model_executor.kernels.linear.mxfp8.rocm_native as RN  # noqa: E402
from vllm.model_executor.kernels.linear.mxfp8 import Mxfp8LinearLayerConfig  # noqa: E402
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize  # noqa: E402

assert hasattr(RN, "GFX1250_AITER_LINEAR_ENV"), "the patched rocm_native.py is not mounted (use gpu_check.sh)"

SHAPES = {  # the layers the switch covers: name -> (N, K) at TP1
    "fused_wqa_wkv": (1792, 5120),
    "wq_b": (32768, 1280),
    "wo_b": (5120, 8192),
    "shared_gate_up": (4608, 5120),
    "shared_down": (5120, 2304),
    "engram_wkv": (25600, 6144),
    "indexer_wq_b": (4096, 1280),
}
only = os.environ.get("SHAPES")
if only:
    SHAPES = {k: v for k, v in SHAPES.items() if k in only.split(",")}
MS = [int(m) for m in os.environ.get("M", "1,32,192,4096").split(",")]
COS_MIN, ERR_MAX = 0.9999, 0.02
dev = torch.device("cuda:0")
g = torch.Generator(device="cpu").manual_seed(0)


def decode_e4m3(b):
    """E4M3 bytes -> fp32 values (no NaN codes are generated here)."""
    b = b.to(torch.int32)
    sign = 1.0 - 2.0 * ((b >> 7) & 1).float()
    e, m = (b >> 3) & 0xF, (b & 7).float()
    mag = torch.where(e == 0, m / 8 * 2.0**-6, (1 + m / 8) * torch.exp2(e.float() - 7))
    return sign * mag


def dequant(q_bytes, scale, rows_per_scale):
    v = decode_e4m3(q_bytes)
    s = torch.exp2(scale.float() - 127.0)
    s = s.repeat_interleave(rows_per_scale, dim=0).repeat_interleave(32, dim=1)
    return v * s


def make_layer(n, k):
    """An MXFP8 linear as the loader hands it over: E4M3 [N, K], per-row [N, K / 32] E8M0 scale whose rows repeat in
    blocks of 32 (the checkpoint's 32x32 blocks)."""
    sign = torch.randint(0, 2, (n, k), generator=g, dtype=torch.int32)
    e = torch.randint(3, 11, (n, k), generator=g, dtype=torch.int32)
    m = torch.randint(0, 8, (n, k), generator=g, dtype=torch.int32)
    w = ((sign << 7) | (e << 3) | m).to(torch.uint8)
    s = torch.randint(116, 124, (n // 32, k // 32), generator=g, dtype=torch.uint8)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(w.view(torch.float8_e4m3fn).to(dev), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(s.repeat_interleave(32, dim=0).to(dev), requires_grad=False)
    return layer, w.to(dev), s.to(dev)


def make_kernel(n, k, on):
    if on:
        os.environ[ENV] = "1"
    else:
        os.environ.pop(ENV, None)
    RN._gfx1250_aiter_linear_enabled.cache_clear()
    return RN.RocmDotScaledMxfp8LinearKernel(Mxfp8LinearLayerConfig(weight_shape=(n, k)))


def stats(y, ref):
    y, ref = y.float().flatten(), ref.float().flatten()
    cos = torch.nn.functional.cosine_similarity(y, ref, dim=0).item()
    err = ((y - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item()
    return cos, err


def bench(fn, m):
    iters = 20 if m >= 4096 else 100
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def graph_check(kern, layer, k, m=32):
    """The AITER GEMM captured into a CUDA graph and replayed on new input, against eager."""
    x = torch.randn(m, k, generator=g, dtype=torch.float32).to(dev, torch.bfloat16)
    kern.apply_weights(layer, x)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = kern.apply_weights(layer, x)
    x.copy_(torch.randn(m, k, generator=g, dtype=torch.float32).to(dev, torch.bfloat16))
    graph.replay()
    torch.cuda.synchronize()
    want = kern.apply_weights(layer, x)
    return torch.equal(y, want), stats(y, want)


def main():
    torch.set_default_dtype(torch.bfloat16)
    import aiter
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx
    from aiter.ops.gemm_op_a8w8 import get_mxscale_bpreshuffle_config

    print(f"aiter {getattr(aiter, '__version__', '?')} gfx={get_gfx()} cu_num={get_cu_num()} "
          f"device={torch.cuda.get_device_name(0)}", flush=True)
    os.environ[ENV] = "1"
    RN._gfx1250_aiter_linear_enabled.cache_clear()
    why = RN.gfx1250_aiter_linear_refusal()
    print(f"switch refusal: {why}", flush=True)
    if why is not None:
        print(f"RESULT: FAIL (the switch is refused: {why})")
        return 1

    total = passed = 0
    for name, (n, k) in SHAPES.items():
        layer_t, w_bytes, w_scale = make_layer(n, k)
        layer_a = torch.nn.Module()
        layer_a.weight = torch.nn.Parameter(layer_t.weight.data.clone(), requires_grad=False)
        layer_a.weight_scale = torch.nn.Parameter(layer_t.weight_scale.data.clone(), requires_grad=False)
        kern_t = make_kernel(n, k, on=False)
        kern_t.process_weights_after_loading(layer_t)
        kern_a = make_kernel(n, k, on=True)
        kern_a.process_weights_after_loading(layer_a)
        routed = layer_a.weight_preshuffled is not None
        kept = torch.equal(layer_a.weight.data.view(torch.uint8), w_bytes)
        tri_plain = layer_t.weight_preshuffled is None
        print(f"{name} N={n} K={k}: routed_to_aiter={routed} "
              f"(fallback: {kern_a._gfx1250_flydsl_fallback(layer_a)}) weight_kept_row_major={kept} "
              f"switch_off_is_triton={tri_plain}", flush=True)
        w_ref = dequant(w_bytes, w_scale, 32)
        for m in MS:
            total += 1
            row = get_mxscale_bpreshuffle_config(m, n, k, "32x32")
            kname = "heuristic" if row is None else row["kernelName"]
            x = (torch.randn(m, k, generator=g, dtype=torch.float32) * 0.5).to(dev, torch.bfloat16)
            xq, xs = mxfp8_e4m3_quantize(x)
            ref = dequant(xq.view(torch.uint8), xs.view(torch.uint8), 1) @ w_ref.T
            qa = RN.QuantizedActivation(xq, xs, torch.bfloat16, x.shape, RN.kMxfp8Dynamic)
            try:
                ya, yt = kern_a.apply_weights(layer_a, qa), kern_t.apply_weights(layer_t, qa)
                ya_raw, yt_raw = kern_a.apply_weights(layer_a, x), kern_t.apply_weights(layer_t, x)
                torch.cuda.synchronize()
            except Exception as e:  # noqa: BLE001
                print(f"{name} N={n} K={k} M={m} [{kname}] | ERROR {type(e).__name__}: {str(e)[:300]} | FAIL", flush=True)
                continue
            (ca, ea), (ct, et) = stats(ya, ref), stats(yt, ref)
            (car, ear), (ctr, etr) = stats(ya_raw, ref), stats(yt_raw, ref)
            _, avt = stats(ya, yt)
            us_a = bench(lambda: kern_a.apply_weights(layer_a, qa), m)
            us_t = bench(lambda: kern_t.apply_weights(layer_t, qa), m)
            us_ar = bench(lambda: kern_a.apply_weights(layer_a, x), m)
            us_tr = bench(lambda: kern_t.apply_weights(layer_t, x), m)
            ok = (routed and kept and tri_plain and min(ca, car) >= COS_MIN and max(ea, ear) <= ERR_MAX)
            passed += ok
            print(f"{name} N={n} K={k} M={m} [{kname}] | aiter cos={ca:.6f} err={ea:.2e} | triton cos={ct:.6f} "
                  f"err={et:.2e} | a-vs-t={avt:.2e} | us aiter={us_a:.1f} triton={us_t:.1f} x{us_t / us_a:.2f} | "
                  f"raw: aiter cos={car:.6f} err={ear:.2e} triton err={etr:.2e} us aiter={us_ar:.1f} "
                  f"triton={us_tr:.1f} x{us_tr / us_ar:.2f} | {'PASS' if ok else 'FAIL'}", flush=True)
        if routed and name == next(iter(SHAPES)):
            total += 1
            try:
                same, (gc, ge) = graph_check(kern_a, layer_a, k)
                gok = gc >= COS_MIN and ge <= ERR_MAX
                print(f"{name} CUDA graph replay (M=32): bit_equal_to_eager={same} cos={gc:.6f} err={ge:.2e} | "
                      f"{'PASS' if gok else 'FAIL'}", flush=True)
                passed += gok
            except Exception as e:  # noqa: BLE001
                print(f"{name} CUDA graph replay: ERROR {type(e).__name__}: {str(e)[:300]} | FAIL", flush=True)
        del layer_t, layer_a, w_ref
        torch.cuda.empty_cache()
    print(f"RESULT: {'PASS' if passed == total else 'FAIL'} ({passed}/{total})")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
