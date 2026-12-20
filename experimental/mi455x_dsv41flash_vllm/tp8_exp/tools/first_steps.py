#!/usr/bin/env python3
"""A request's first served steps against its steady ones (stdlib only), from a measurement build's server log.

    first_steps.py <node0/server.log> [--rank 0]

Serve with `VLLM_DSV41_MONO_GAP=1` (the `tp8_slices.sh` arms): every rank then logs, a request, "a request of N served
steps, its first 12: periods ...; target launches ...". Prints the median target launch and period of steps 1 to 5,
the steady launch (the median of a request's steps 6 and later), and what the first three launches cost a request
over three steady ones.
"""
import argparse
import re
import statistics

PAT = re.compile(r"a request of (\d+) served steps, its first (\d+): periods ([0-9. ]*) ms; target launches ([0-9. ]+) ms")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log")
    ap.add_argument("--rank", type=int, default=0)
    args = ap.parse_args()
    rows = []
    for text in open(args.log, errors="replace"):
        if f"Worker_TP{args.rank} " not in text:
            continue
        m = PAT.search(text)
        if m:
            rows.append(([float(x) for x in m.group(3).split()], [float(x) for x in m.group(4).split()]))
    print(f"{len(rows)} requests with their first served steps logged (rank {args.rank})")
    if not rows:
        return
    for i in range(5):
        t = sorted(r[1][i] for r in rows if len(r[1]) > i)
        p = [r[0][i] for r in rows if len(r[0]) > i]
        if t and p:
            print(f"  step {i + 1}: target launch median {statistics.median(t):.3f} ms (p90 {t[int(len(t) * 0.9)]:.3f}), "
                  f"period {statistics.median(p):.3f} ms")
    full = [r[1] for r in rows if len(r[1]) > 8]
    if full:
        steady = [statistics.median(t[5:]) for t in full]
        extra = sorted(sum(t[i] - s for i in range(3)) for t, s in zip(full, steady))
        print(f"  steady target launch {statistics.median(steady):.3f} ms; the first three launches cost a request "
              f"{statistics.median(extra):.3f} ms more (p90 {extra[int(len(extra) * 0.9)]:.3f})")


if __name__ == "__main__":
    main()
