#!/usr/bin/env python3
"""Read the JSON files of VLLM_DSV41_GFX1250_STEP_PROFILE=1 (one a DP rank,
`step_profile_dp<rank>.json` in each host's run folder) and print where a
step's time goes: per class of step, the phases and the ranked components.

    python3 step_profile_report.py RUN/node0/step_profile_dp*.json RUN/node1/step_profile_dp*.json
    python3 step_profile_report.py --min-decode-rows 100 --max-prefill 0 ...   # from the per-step records
    python3 step_profile_report.py --selftest

Pure Python, no GPU, no vLLM.
"""

import argparse
import json
import sys

# A key's phase: the first prefix that matches.
PHASES = (
    ("DP sync", ("dp_sync",)),
    ("input prep + metadata", ("host.", "prep.")),
    ("target forward", ("forward.", "embed", "engram.", "layer.", "attn.", "indexer.",
                        "moe.", "mhc.", "norm", "model.", "context_kv", "main_proj")),
    ("draft step", ("draft.",)),
    ("sampling", ("sample.", "lm_head", "sample")),
    ("runner, other", ("execute_model.", "sample_tokens.")),
    ("engine (outside the runner)", ("engine.",)),
)
# Components inside the target forward, for the timed classes.
GROUPS = (
    ("embedding + Engram", ("embed", "engram.")),
    ("mHC seams", ("mhc.", "norm")),
    ("attention: Q path (GEMMs, norms, RoPE + KV insert, compressor)",
     ("attn.wqa_wkv_gemm", "attn.qkv_norm", "attn.wq_b", "attn.q_rope_kv_insert",
      "attn.compressor", "attn.other")),
    ("attention: kernel (decode / prefill, top-k pack, inverse RoPE)",
     ("attn.decode_kernel", "attn.prefill_kernel", "attn.topk_ragged", "attn.mqa_other")),
    ("attention: output (wo_a, wo_b)", ("attn.wo_a", "attn.wo_b")),
    ("indexer: K store, Q, weights", ("indexer.k_store", "indexer.q", "indexer.weights",
                                      "indexer.other")),
    ("indexer: scorer + top-k + candidate selection",
     ("indexer.op", "indexer.scorer", "indexer.topk", "indexer.candidates")),
    ("MoE: router GEMM + top-k", ("moe.router_gemm", "moe.topk", "moe.other")),
    ("MoE: experts (MegaMoE)", ("moe.mega", "moe.experts")),
    ("MoE: shared expert", ("moe.shared_expert",)),
    ("layer glue + tail", ("layer.", "model.")),
    ("captured segments / launch of the forward", ("forward.",)),
)


def phase_of(key):
    for name, prefixes in PHASES:
        if any(key == p or key.startswith(p) for p in prefixes):
            return name
    return "runner, other"


def group_of(key):
    for name, prefixes in GROUPS:
        if any(key == p or key.startswith(p) for p in prefixes):
            return name
    return None


def quantile(values, q):
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


ENGINES = []


def print_engines():
    if not ENGINES:
        return
    print("\n== the engine's loop around the worker (host ms a turn, last window of each rank) ==")
    print(f"   {'rank':>4}{'turns':>7}{'period p50':>12}{'step':>9}{'schedule':>10}{'update':>9}"
          f"{'dummy':>8}{'DP state sync mean / p90':>26}")
    for data in sorted(ENGINES, key=lambda d: d["meta"]["rank"]):
        if not data["windows"]:
            continue
        w = data["windows"][-1]
        print(f"   {data['meta']['rank']:>4}{w['turns']:>7}{w['period']['p50']:>12.2f}{w['step']['mean']:>9.2f}"
              f"{w['schedule']['mean']:>10.2f}{w['update_from_output']['mean']:>9.2f}"
              f"{w['dummy_batch']['mean']:>8.2f}{w['dp_state_sync']['mean']:>17.2f} /{w['dp_state_sync']['p90']:>7.2f}")
    print("   step = scheduling + the calls to the worker + the output update; the DP state sync is the\n"
          "   engine's own all-reduce, in which a rank also waits for the slowest rank's turn")


def merge(files, args):
    """class -> {"n", "keys": {key: [ms sum, calls sum]}, "period", "gpu",
    "runner", "rows": [...], "layers": {...}, "ranks": set} from the per-step
    records when a filter is set, else from the files' sums."""
    filtered = (
        args.min_decode_rows is not None
        or args.max_decode_rows is not None
        or args.max_prefill is not None
        or args.max_dp_tokens is not None
    )
    out = {}

    def entry(name):
        return out.setdefault(
            name,
            {"n": 0, "keys": {}, "period": [], "gpu": [], "runner": [],
             "rows": [0.0] * 5, "layers": {}, "ranks": set()},
        )

    meta = []
    for path in files:
        with open(path) as f:
            data = json.load(f)
        m = data["meta"]
        if m.get("kind") == "engine":
            ENGINES.append(data)
            continue
        meta.append(m)
        steps = data.get("timed_steps", []) + data.get("recent_steps", [])
        if filtered:
            for step in steps:
                if args.min_decode_rows is not None and step["decode_rows"] < args.min_decode_rows:
                    continue
                if args.max_decode_rows is not None and step["decode_rows"] > args.max_decode_rows:
                    continue
                if args.max_prefill is not None and step["prefill_tokens"] > args.max_prefill:
                    continue
                dp = step.get("dp_tokens")
                if args.max_dp_tokens is not None and dp and max(dp) > args.max_dp_tokens:
                    continue
                e = entry(step["class"])
                e["n"] += 1
                e["ranks"].add(m["rank"])
                for key, (ms, calls) in step["keys"].items():
                    k = e["keys"].setdefault(key, [0.0, 0.0])
                    k[0] += ms
                    k[1] += calls
                for key, ms in step.get("layers", {}).items():
                    e["layers"][key] = e["layers"].get(key, 0.0) + ms
                e["period"].append(step["period_ms"])
                e["runner"].append(step["in_runner_ms"])
                if step.get("gpu_ms") is not None:
                    e["gpu"].append(step["gpu_ms"])
                for i, name in enumerate(("decode_reqs", "decode_rows", "prefill_reqs",
                                          "prefill_tokens", "padded_tokens")):
                    e["rows"][i] += step[name]
            continue
        for name, c in data["classes"].items():
            e = entry(name)
            n = c["steps"]
            e["n"] += n
            e["ranks"].add(m["rank"])
            for key, v in c["ms_a_step"].items():
                k = e["keys"].setdefault(key, [0.0, 0.0])
                k[0] += v["ms"] * n
                k[1] += v["calls"] * n
            for key, ms in c.get("layer_ms_a_step", {}).items():
                e["layers"][key] = e["layers"].get(key, 0.0) + ms * n
            for i, key in enumerate(("decode_reqs", "decode_rows", "prefill_reqs",
                                     "prefill_tokens", "padded_tokens")):
                e["rows"][i] += c["rows_a_step"][key] * n
            # the files hold quantiles, not the series: one value a rank
            e["period"].append(c["period_ms"]["p50"])
            e["runner"].append(c["in_runner_ms"]["p50"])
            if c["gpu_ms"]["steps"]:
                e["gpu"].append(c["gpu_ms"]["p50"])
    return out, meta, filtered


def print_class(name, e, top):
    n = max(e["n"], 1)
    rows = [r / n for r in e["rows"]]
    timed = "+timers" in name
    total = sum(v[0] for v in e["keys"].values()) / n
    engine = sum(v[0] for k, v in e["keys"].items() if k.startswith("engine.")) / n
    print(f"\n== {name}: {e['n']} steps on {len(e['ranks'])} rank(s) ==")
    print(
        f"   rows a step: {rows[1]:.0f} decode rows ({rows[0]:.1f} requests) + "
        f"{rows[3]:.0f} prefill tokens ({rows[2]:.1f} requests); {rows[4]:.0f} after padding"
    )
    print(
        f"   period p50 {quantile(e['period'], 0.5):.2f} ms; in the runner p50 "
        f"{quantile(e['runner'], 0.5):.2f} ms"
        + (f"; GPU span p50 {quantile(e['gpu'], 0.5):.2f} ms" if e["gpu"] else "")
    )
    if timed:
        print("   (synchronizing timers: every figure is host + GPU time of that part;"
              " the step is slower than an untimed one)")
    else:
        print("   (no timers: the figures are HOST time of each part - launches return"
              " before the GPU is done; the GPU span is the step's GPU time)")
    phases = {}
    for key, (ms, _) in e["keys"].items():
        phases[phase_of(key)] = phases.get(phase_of(key), 0.0) + ms / n
    print(f"   {'phase':<34}{'ms a step':>10}{'share':>8}")
    for phase, _ in PHASES:
        if phase in phases:
            share = phases[phase] / (total - engine) if phase != PHASES[-1][0] and total > engine else 0
            print(f"   {phase:<34}{phases[phase]:>10.3f}" + (f"{share:>8.1%}" if share else f"{'':>8}"))
    print(f"   {'sum (the period, mean)':<34}{total:>10.3f}")
    if timed:
        groups = {}
        for key, (ms, calls) in e["keys"].items():
            if key.startswith("draft."):
                continue
            group = group_of(key)
            if group is not None and phase_of(key) == "target forward":
                g = groups.setdefault(group, [0.0, 0.0])
                g[0] += ms / n
        forward = sum(g[0] for g in groups.values())
        if forward:
            print(f"   target forward by component ({forward:.3f} ms):")
            for group, (ms, _) in sorted(groups.items(), key=lambda kv: -kv[1][0]):
                print(f"     {group:<66}{ms:>9.3f}{ms / forward:>8.1%}")
    print(f"   ranked keys (ms a step, calls a step, us a call):")
    ranked = sorted(e["keys"].items(), key=lambda kv: -kv[1][0])[:top]
    for key, (ms, calls) in ranked:
        per_call = f"{ms / calls * 1e3:>10.1f}" if calls else f"{'':>10}"
        print(f"     {key:<34}{ms / n:>9.3f}{calls / n:>8.1f}{per_call}")
    if e["layers"]:
        layers = sorted(e["layers"].items())
        target = [(k, v / n) for k, v in layers if not k.startswith("draft.")]
        draft = [(k, v / n) for k, v in layers if k.startswith("draft.")]
        for label, part in (("target", target), ("draft", draft)):
            if part:
                print(f"   {label} layers, ms each (inclusive): "
                      + " ".join(f"{k.split('.')[-1]}={v:.2f}" for k, v in part))


def report(files, args):
    classes, meta, filtered = merge(files, args)
    print(f"{len(files)} file(s), ranks {sorted(m['rank'] for m in meta)}"
          + (" [per-step records, filtered]" if filtered else " [all steps]"))
    for m in meta:
        flags = [k for k in ("dead", "desync") if m.get(k)]
        if flags or m.get("missing"):
            print(f"  rank {m['rank']}: {' '.join(flags)} missing call sites: {m.get('missing')}")
    sync = [m["sync_us"] for m in meta if m.get("sync_us") is not None]
    if sync:
        print(f"  an idle device synchronize costs {min(sync):.1f}-{max(sync):.1f} us; a timed "
              "section pays two")
    order = sorted(classes, key=lambda c: ("dummy" in c, "mixed" in c, "+timers" not in c, c))
    for name in order:
        if classes[name]["n"]:
            print_class(name, classes[name], args.top)
    print_engines()
    # the ways a decode step ran, side by side
    print("\n== decode-only steps side by side (p50 over ranks, ms) ==")
    print(f"   {'class':<32}{'steps':>7}{'period':>9}{'runner':>9}{'gpu span':>10}")
    for name in ("full/decode", "piecewise/decode", "eager-forced/decode", "eager/decode",
                 "full+timers/decode", "piecewise+timers/decode", "eager-forced+timers/decode"):
        e = classes.get(name)
        if e and e["n"]:
            gpu = f"{quantile(e['gpu'], 0.5):>10.2f}" if e["gpu"] else f"{'-':>10}"
            print(f"   {name:<32}{e['n']:>7}{quantile(e['period'], 0.5):>9.2f}"
                  f"{quantile(e['runner'], 0.5):>9.2f}{gpu}")
    print("   full: every rank a uniform decode, one FULL graph; piecewise: some rank has other rows,\n"
          "   41 captured segments with the indexer + attention kernels issued from Python between them;\n"
          "   full vs eager-forced: what graph replay saves; eager-forced vs eager-forced+timers: what the timers add")


def selftest():
    import os
    import tempfile

    def cls(n, keys, period):
        return {
            "steps": n,
            "period_ms": {"p50": period, "p90": period},
            "in_runner_ms": {"p50": period - 1, "p90": period},
            "gpu_ms": {"p50": period - 2, "p90": period, "steps": n},
            "rows_a_step": {"decode_reqs": 25, "decode_rows": 150, "prefill_reqs": 0,
                            "prefill_tokens": 0, "padded_tokens": 192},
            "ms_a_step": {k: {"ms": v, "calls": c} for k, (v, c) in keys.items()},
            "layer_ms_a_step": {"L00": 1.0, "L01": 1.1, "draft.L00": 0.4},
        }

    step = {"step": 5, "class": "eager-forced+timers/decode", "wall": 0, "period_ms": 50.0,
            "in_runner_ms": 48.0, "gpu_ms": None, "decode_reqs": 25, "decode_rows": 150,
            "prefill_reqs": 0, "prefill_tokens": 0, "padded_tokens": 150,
            "dp_tokens": [150] * 8, "keys": {"moe.mega": [12.0, 40], "dp_sync": [1.0, 1]},
            "layers": {"L00": 1.0}}
    data = {
        "meta": {"rank": 0, "sync_us": 9.0, "missing": [], "dead": False, "desync": False},
        "classes": {
            "full/decode": cls(200, {"forward.target": (3.0, 1), "dp_sync": (0.9, 1),
                                      "engine.between_steps": (2.0, 0)}, 40.0),
            "eager-forced+timers/decode": cls(4, {"moe.mega": (12.0, 40),
                                                  "attn.decode_kernel": (8.0, 40),
                                                  "mhc.seam": (4.4, 80), "dp_sync": (1.0, 1),
                                                  "draft.graph_replay": (5.0, 1),
                                                  "sample.lm_head": (0.5, 1)}, 52.0),
        },
        "timed_steps": [step],
        "recent_steps": [],
    }
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for rank in range(2):
            data["meta"]["rank"] = rank
            paths.append(os.path.join(d, f"step_profile_dp{rank}.json"))
            with open(paths[-1], "w") as f:
                json.dump(data, f)
        ns = argparse.Namespace(top=20, min_decode_rows=None, max_decode_rows=None,
                                max_prefill=None, max_dp_tokens=None)
        classes, _, _ = merge(paths, ns)
        assert classes["full/decode"]["n"] == 400
        assert abs(classes["eager-forced+timers/decode"]["keys"]["moe.mega"][0] - 96.0) < 1e-9
        report(paths, ns)
        ns.min_decode_rows = 100
        classes, _, filtered = merge(paths, ns)
        assert filtered and classes["eager-forced+timers/decode"]["n"] == 2
        ns.min_decode_rows = 200
        assert not merge(paths, ns)[0]
    assert phase_of("draft.attn.decode_kernel") == "draft step"
    assert phase_of("attn.decode_kernel") == "target forward"
    assert phase_of("dp_sync") == "DP sync" and phase_of("sample.lm_head") == "sampling"
    assert group_of("moe.mega") == "MoE: experts (MegaMoE)"
    print("\nselftest: PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("files", nargs="*")
    parser.add_argument("--top", type=int, default=30, help="ranked keys shown a class")
    parser.add_argument("--min-decode-rows", type=int)
    parser.add_argument("--max-decode-rows", type=int)
    parser.add_argument("--max-prefill", type=int, help="prefill tokens on the rank, at most")
    parser.add_argument("--max-dp-tokens", type=int,
                        help="tokens on the busiest DP rank, at most (e.g. 1024: no rank prefilling a chunk)")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if not args.files:
        parser.error("no files")
    report(args.files, args)


if __name__ == "__main__":
    sys.exit(main())
