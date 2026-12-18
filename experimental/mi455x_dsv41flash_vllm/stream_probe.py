#!/usr/bin/env python3
"""Chunk arrival times of streamed answers: where a request's time goes between its first token and its last.

Each answer is streamed with continuous usage: a line a request with the time to the first token chunk, then for every
later chunk the milliseconds since the chunk before it and the tokens it brought. AgentX's interactivity of a request is
(tokens - 1) / (last token's time - first token's time): a short answer is a handful of chunks, so one long gap among
its first chunks is most of its rate.

  ./stream_probe.py [--url http://localhost:8000] [--tokens 16 64 256] [--repeat 3] [--prompt-words 20 20000]
"""

import argparse
import http.client
import json
import time
import urllib.parse


def ask(url, prompt, max_tokens):
    u = urllib.parse.urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=600)
    body = json.dumps({
        "model": "deepseek-ai/DeepSeek-V4.1-Flash", "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": 1, "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    })
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    chunks, seen = [], 0  # (arrival time, tokens so far)
    for raw in resp:
        line = raw.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        now = time.perf_counter()
        usage = (json.loads(line[5:]).get("usage") or {}).get("completion_tokens")
        if usage is not None and usage > seen:
            chunks.append((now, usage - seen))
            seen = usage
    conn.close()
    return t0, chunks


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--tokens", type=int, nargs="+", default=[16, 64, 256])
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--prompt-words", type=int, nargs="+", default=[20],
                    help="prompt lengths in words (a long one is repeated filler: a long context, mostly prefix-cached on repeats)")
    a = ap.parse_args()
    for words in a.prompt_words:
        filler = " ".join(f"item{i % 977}" for i in range(max(words - 12, 0)))
        prompt = f"{filler}\nWrite a long, detailed story about a lighthouse keeper. Do not stop early."
        for n in a.tokens:
            for _ in range(a.repeat):
                t0, chunks = ask(a.url, prompt, n)
                if len(chunks) < 2:
                    print(f"prompt ~{words} words, max_tokens {n}: {len(chunks)} chunk(s)"); continue
                gaps = [(b[0] - a_[0]) * 1e3 for a_, b in zip(chunks, chunks[1:])]
                toks = sum(c[1] for c in chunks)
                rate = (toks - chunks[0][1]) / (chunks[-1][0] - chunks[0][0])
                print(f"prompt ~{words} words, {toks} tokens: first chunk at {(chunks[0][0] - t0) * 1e3:.1f} ms ({chunks[0][1]} tok), "
                      f"{rate:.0f} tok/s after it; gaps ms(tokens): " + " ".join(f"{g:.2f}({c[1]})" for g, c in zip(gaps[:10], chunks[1:11]))
                      + (f" ... last {gaps[-1]:.2f}({chunks[-1][1]})" if len(gaps) > 10 else ""))


if __name__ == "__main__":
    main()
