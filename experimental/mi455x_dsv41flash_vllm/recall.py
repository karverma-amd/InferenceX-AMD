#!/usr/bin/env python3
"""Recall over a long context, one request at a time (stdlib only): a check of the sparse indexer's keys.

    python3 recall.py --records 400 --asks 10                  # the records are in the prompt
    python3 recall.py --mode generated --records 150 --asks 10 # the model writes them, then is asked
    python3 recall.py --records 400 --asks 10 --logprobs       # the same on vLLM's regular path

Past a few hundred tokens a DeepSeek-V4.1 layer reads the context through the indexer's top-512 keys, so a wrong
key (its bytes, its slot, its scale) shows as a wrong answer here long before it shows in a short benchmark.

- context: the prompt lists `--records` lines "Record <i>: <word>-<3 digits>" and asks for one record's code. The
  keys read are the ones prefill wrote.
- generated: the model is asked to write `--records` such lines itself (greedy), and the next turn asks for one
  of them. The keys read are the ones the decode steps wrote: the step kernel's with --monokernel.

`--logprobs` asks for log probabilities, which the gfx1250 step kernel does not serve: the request then runs on
vLLM's regular path, so one --monokernel server checks both readers of one indexer K cache. The model's reasoning
is off unless `--thinking`, so an answer is the lookup and nothing else.
"""
import argparse
import json
import random
import re
import time
import urllib.request


WORDS = ("amber apple arrow autumn bamboo beacon birch breeze bridge candle canyon cedar cherry cliff cloud copper "
         "coral cotton crystal daisy desert dolphin eagle ember falcon feather forest garden ginger glacier granite "
         "harbor hazel honey island jasmine lantern lemon marble meadow mirror mountain ocean olive orchid pebble "
         "pepper prairie rabbit river saffron shadow silver spruce summer sunset thunder tiger valley velvet violet "
         "walnut willow winter").split()


def chat(args, messages, max_tokens):
    body = {"model": args.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"thinking": args.thinking}}
    if args.logprobs:
        body.update(logprobs=True, top_logprobs=1)
    req = urllib.request.Request(args.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    reply = json.load(urllib.request.urlopen(req, timeout=1800))
    return reply["choices"][0]["message"].get("content") or "", reply["usage"], time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("context", "generated"), default="context")
    ap.add_argument("--records", type=int, default=400)
    ap.add_argument("--asks", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--logprobs", action="store_true")
    ap.add_argument("--thinking", action="store_true", help="leave the model's reasoning on (off: it answers at once)")
    ap.add_argument("--url", default="http://localhost:8000/v1/chat/completions")
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    rnd = random.Random(args.seed)
    n = args.records
    if args.mode == "context":
        # a word and three digits: a code the model copies token by token (six random characters it often
        # miscopies by one, with any indexer)
        codes = [f"{rnd.choice(WORDS)}-{rnd.randrange(1000):03d}" for _ in range(n)]
        listing = "\n".join(f"Record {i + 1}: {c}" for i, c in enumerate(codes))
        head = [{"role": "user", "content": f"Here is a list of records.\n\n{listing}\n\n"}]
        turns = lambda i: [{"role": "user", "content": head[0]["content"] + f"What is the code of Record {i + 1}? "
                            "Reply with the code only."}]
    else:
        ask = (f"Write a list of {n} records, one a line, as 'Record <number>: <code>' for numbers 1 to {n}, "
               "each code six random uppercase letters or digits, all different. Write only the list.")  # (it may
        # write shorter codes: whatever it wrote is what the next turn must find)
        text, usage, dt = chat(args, [{"role": "user", "content": ask}], 16 * n + 256)
        found = dict((int(a), b) for a, b in re.findall(r"Record (\d+): ([A-Z0-9]{4,8})\b", text))
        codes = [found.get(i + 1) for i in range(n)]
        print(f"generated {len(found)} of {n} records, {usage['completion_tokens']} tokens in {dt:.1f} s "
              f"({usage['completion_tokens'] / dt:.0f} tok/s end to end)", flush=True)
        if len(found) < n // 2:
            raise SystemExit(f"the model did not write the list: {text[:200]!r}")
        head = [{"role": "user", "content": ask}, {"role": "assistant", "content": text}]
        turns = lambda i: head + [{"role": "user", "content": f"What is the code of Record {i + 1}? "
                                   "Reply with the code only."}]
    picks = rnd.sample([i for i in range(n) if codes[i]], min(args.asks, n))
    right, found, rows = 0, 0, []
    for i in picks:
        text, usage, dt = chat(args, turns(i), 512)
        ok = codes[i] in text
        # the record was found when the answer starts as its code does (its word; half of a generated code): the
        # model then miscopies a digit now and then, with any indexer
        head_of = codes[i].split("-")[0] if "-" in codes[i] else codes[i][: len(codes[i]) // 2]
        hit = ok or head_of in text
        right += ok
        found += hit
        rows.append({"record": i + 1, "want": codes[i], "got": text.strip()[-40:], "ok": ok, "found": hit,
                     "prompt_tokens": usage["prompt_tokens"], "tokens": usage["completion_tokens"], "s": round(dt, 2)})
        print(f"record {i + 1}: {'ok' if ok else 'found' if hit else 'WRONG'} (want {codes[i]}, got "
              f"{text.strip()[-24:]!r}; {usage['prompt_tokens']} prompt tokens, {dt:.1f} s)", flush=True)
    path = "regular path (logprobs)" if args.logprobs else "default path"
    print(f"RECALL {args.mode} {n} records, {path}: record found {found}/{len(picks)}, code exact "
          f"{right}/{len(picks)}", flush=True)
    if args.out:
        json.dump({"mode": args.mode, "records": n, "logprobs": args.logprobs, "found": found, "exact": right,
                   "asks": len(picks), "rows": rows}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
