"""AgentX figures from a (possibly still growing) aiperf profile_export.jsonl: the profiling-phase requests that ended
within the first MINUTES of the phase. Interactivity pXX is the slow side (1000 / ITL pXX), as the scored result has it.
  python3 partial_stats.py <profile_export.jsonl> [minutes] [gpus]"""
import json, sys
path = sys.argv[1]; minutes = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9; gpus = int(sys.argv[3]) if len(sys.argv) > 3 else 8
recs = []
for line in open(path):
    try: d = json.loads(line)
    except ValueError: continue
    m = d.get("metadata", {})
    if m.get("benchmark_phase") != "profiling" or m.get("was_cancelled") or d.get("error"): continue
    recs.append((m["request_start_ns"], m["request_end_ns"], d["metrics"]))
t0 = min(r[0] for r in recs); cut = t0 + minutes * 60e9
recs = [r for r in recs if r[1] <= cut]
dur = (max(r[1] for r in recs) - t0) / 1e9
val = lambda mt, k: (mt.get(k) or {}).get("value")
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
itl = [val(r[2], "inter_token_latency") for r in recs if val(r[2], "inter_token_latency")]
ttft = [val(r[2], "time_to_first_token") for r in recs if val(r[2], "time_to_first_token")]
out = sum(val(r[2], "output_sequence_length") or val(r[2], "usage_completion_tokens") or 0 for r in recs)
tot = sum(val(r[2], "usage_total_tokens") or 0 for r in recs)
print(f"{len(recs)} requests ended in {dur:.0f} s | interactivity p50 {1000 / q(itl, .5):.1f} P90 {1000 / q(itl, .9):.1f} tok/s "
      f"(ITL p50 {q(itl, .5):.1f} p90 {q(itl, .9):.1f} ms) | TTFT p50 {q(ttft, .5) / 1e3:.2f} p90 {q(ttft, .9) / 1e3:.2f} s | "
      f"per GPU: total {tot / dur / gpus:,.0f} tok/s, output {out / dur / gpus:,.0f} tok/s")
