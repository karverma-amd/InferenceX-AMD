"""Decode speed against context length and concurrency: CONC streaming chat requests with a prompt of about CTX tokens
each (through the router, one correlation id a request), then the per-request output tokens/s after the first token.
  python3 ctx_load.py --conc 64 --ctx 2000 --max-tokens 300"""
import argparse, json, statistics, threading, time, urllib.request, uuid

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8001/v1/chat/completions")
ap.add_argument("--conc", type=int, default=64); ap.add_argument("--ctx", type=int, default=2000)
ap.add_argument("--max-tokens", type=int, default=300); ap.add_argument("--tag", default="")
a = ap.parse_args()
# about 10 tokens a line; the lines differ so the text is not one repeated block
filler = "\n".join(f"Record {i}: the value of item {i * 7919 % 100003} is {i * 104729 % 99991}." for i in range(a.ctx // 20))
res, lock = [], threading.Lock()

def one(k):
    body = json.dumps({"model": "deepseek-ai/DeepSeek-V4.1-Flash", "stream": True, "stream_options": {"include_usage": True},
                       "max_tokens": a.max_tokens, "temperature": 0.7,
                       "messages": [{"role": "user", "content": f"{filler}\nRequest {k}. Write a long essay about rivers."}]}).encode()
    req = urllib.request.Request(a.url, body, {"Content-Type": "application/json", "x-correlation-id": str(uuid.uuid4())})
    t0 = time.time(); first = last = None; usage = None; chunks = 0
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            for line in r:
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]": continue
                d = json.loads(line[6:])
                if d.get("usage"): usage = d["usage"]
                delta = (d["choices"][0].get("delta") or {}) if d.get("choices") else {}
                if delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content"):
                    last = time.time(); chunks += 1
                    if first is None: first = last
    except Exception as e:  # noqa: BLE001
        with lock: res.append(("err", str(e)[:100])); return
    if usage and first and last > first:
        with lock: res.append((first - t0, usage["completion_tokens"] / (last - first), usage["prompt_tokens"], usage["completion_tokens"], (last - first) / max(1, chunks - 1)))

th = [threading.Thread(target=one, args=(k,)) for k in range(a.conc)]
t0 = time.time(); [t.start() for t in th]; [t.join() for t in th]
ok = [r for r in res if r[0] != "err"]
if ok:
    q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
    tps = [r[1] for r in ok]
    print(f"{a.tag} conc {a.conc} ctx {int(statistics.mean(r[2] for r in ok))} tok: ok {len(ok)} err {len(res) - len(ok)} | "
          f"out tok/s a request p50 {q(tps, .5):.1f} p10 {q(tps, .1):.1f} | chunk gap p50 {1e3 * q([r[4] for r in ok], .5):.1f} ms | "
          f"TTFT p50 {q([r[0] for r in ok], .5):.1f} s | wall {time.time() - t0:.0f} s", flush=True)
else:
    print(f"{a.tag} conc {a.conc}: no successful request; {res[:2]}", flush=True)
