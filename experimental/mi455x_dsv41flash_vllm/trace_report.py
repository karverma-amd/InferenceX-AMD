#!/usr/bin/env python3
"""Where a layer's time goes, from a check-mode trace build's stamps.

    python3 trace_report.py runs/<run>/step.rank0.step1.cut40.trace.npz [first_layer last_layer]

The file holds `trace` int32 [CTA][layer][stage] (the low 32 bits of the 100 MHz steady counter
when thread 0 of the CTA reached the stage; 0: not reached) . Stages (kernels/step.py
`kt`, the TP4 kernel): 0 layer start, 1 A (wqkv), 2 Engram kv, 3 kv / C, 4 indexer block, 5 D
(attention), 6 E (wo_a), 7 F (wo_b) + TP1, 8 FFN front, 9 MoE, 10 TP2, 11 attention front, 12
layer end. Times are microseconds after the layer's first stamp.
"""
import sys

import numpy as np

STAGES = ["layer start", "A wqkv", "Engram kv", "kv / C (+iq iw cgemm)", "indexer block", "D attention",
          "E wo_a", "F wo_b + TP1", "FFN front", "MoE", "TP2", "attention front", "layer end"]


def main():
    z = np.load(sys.argv[1])
    t = z["trace"].astype(np.int64) & 0xFFFFFFFF
    layers = [ly for ly in range(t.shape[1]) if (t[:, ly, :13] != 0).any()]
    lo = int(sys.argv[2]) if len(sys.argv) > 2 else layers[0]
    hi = int(sys.argv[3]) if len(sys.argv) > 3 else layers[-1]
    begin = {}
    for ly in layers:
        s0 = t[:, ly, 0]
        begin[ly] = s0[s0 != 0].min()
    span = [(begin[ly + 1] - begin[ly]) / 100.0 for ly in layers if ly + 1 in begin]
    print(f"layers {layers[0]}..{layers[-1]}: layer period (first A to next layer's first A), us: "
          f"median {np.median(span):.1f}, min {min(span):.1f}, max {max(span):.1f}")
    print("by layer:", " ".join(f"{ly}:{s:.0f}" for ly, s in zip(layers, span)))
    print(f"\nstage arrivals over layers {lo}..{hi}, us after the layer's first stamp "
          "(median of layers of: the first CTA, the median CTA, the last CTA; CTAs that stamped)")
    for k, name in enumerate(STAGES):
        first, mid, last, n = [], [], [], []
        for ly in layers:
            if not lo <= ly <= hi:
                continue
            s = t[:, ly, k]
            s = s[s != 0]
            if s.size == 0:
                continue
            rel = (s - begin[ly]) / 100.0
            first.append(rel.min()); mid.append(np.median(rel)); last.append(rel.max()); n.append(s.size)
        if first:
            print(f"  {k:2d} {name:15s} first {np.median(first):7.1f}  median {np.median(mid):7.1f}  "
                  f"last {np.median(last):7.1f}  CTAs {int(np.median(n))}")


if __name__ == "__main__":
    main()
