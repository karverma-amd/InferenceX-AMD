#!/usr/bin/env python3
"""Two AgentX runs request by request (stdlib only), from their aiperf per-request exports.

    compare_requests.py <run A> <run B> [--min-output 200]

A run is a folder holding `results_*/aiperf_artifacts/profile_export.jsonl` (a tp8_run.sh / index_ab.sh run folder),
or the `.jsonl` itself. A run that was cut short, or a 20-minute run against a one-hour one, compares on the requests
both served (the same conversation and turn of the trace). Prints

  - each run's interactivity (1/TPOT of a request): p50 and P90 (the p10 of the requests);
  - the same two on the requests both runs served;
  - run B by 10-minute windows of its traffic (the trace's contexts grow over the hour);
  - B / A per request, by input length (requests with at least --min-output output tokens).
"""
import argparse
import glob
import json
import os
import statistics


def load(path):
    if os.path.isdir(path):
        found = glob.glob(os.path.join(path, "**", "profile_export.jsonl"), recursive=True)
        if not found:
            raise SystemExit(f"{path}: no profile_export.jsonl")
        path = found[0]
    rows = {}
    for line in open(path):
        try:
            j = json.loads(line)
        except ValueError:
            continue
        md, m = j.get("metadata", {}), j.get("metrics", {})
        u = m.get("output_token_throughput_per_user", {}).get("value")
        if md.get("benchmark_phase") != "profiling" or u is None:
            continue
        rows[(md.get("conversation_id"), md.get("turn_index"))] = (
            u, m.get("input_sequence_length", {}).get("value", 0), m.get("output_sequence_length", {}).get("value", 0),
            md.get("request_start_ns", 0))
    return rows


def pct(values, q):
    v = sorted(values)
    k = (len(v) - 1) * q / 100
    f = int(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


def line(name, us):
    return f"{name}: {len(us)} requests, p50 {pct(us, 50):.0f}, P90 {pct(us, 10):.0f} tok/s"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--min-output", type=int, default=200)
    args = ap.parse_args()
    a, b = load(args.a), load(args.b)
    print(line("A", [r[0] for r in a.values()]))
    print(line("B", [r[0] for r in b.values()]))
    both = [k for k in b if k in a]
    if not both:
        raise SystemExit("no request in both runs")
    print(f"the {len(both)} requests both served:")
    print("  " + line("A", [a[k][0] for k in both]))
    print("  " + line("B", [b[k][0] for k in both]))
    t0 = min(r[3] for r in b.values())
    print("B by 10-minute windows of its traffic:")
    for w in range(0, 60, 10):
        s = [r for r in b.values() if w * 60e9 <= r[3] - t0 < (w + 10) * 60e9]
        if s:
            print(f"  min {w:2d}-{w + 10:2d}: {len(s):3d} requests, p50 {pct([r[0] for r in s], 50):.0f}, "
                  f"P90 {pct([r[0] for r in s], 10):.0f}, median input {statistics.median(r[1] for r in s) / 1e3:.0f}K")
    print(f"B / A per request, by input length (at least {args.min_output} output tokens):")
    for lo, hi in ((0, 50), (50, 150), (150, 300), (300, 500), (500, 10**6)):
        s = [b[k][0] / a[k][0] for k in both if lo * 1e3 <= a[k][1] < hi * 1e3 and a[k][2] >= args.min_output]
        if s:
            name = f"{lo}K and up" if hi > 1000 else f"{lo}K-{hi}K"
            print(f"  {name:>11}: {len(s):3d} requests, median {statistics.median(s):.3f}")


if __name__ == "__main__":
    main()
