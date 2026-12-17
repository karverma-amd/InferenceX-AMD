#!/usr/bin/env python3
"""GSM8K accuracy of the server from serve.sh, one request at a time (stdlib only).

    python3 gsm8k.py --data gsm8k_test.jsonl --n 200 --out runs/<run>/gsm8k.json

The data is the test split of https://github.com/openai/grade-school-math
(grade_school_math/data/test.jsonl). A question counts as correct when the last number of the
answer equals the reference after "####". Greedy (temperature 0), so two servers differ only
by their numerics.
"""
import argparse
import json
import re
import time
import urllib.request

PROMPT = (
    "Solve the problem. Give the final numeric answer on the last line as 'Answer: <number>'.\n\n{q}"
)
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def last_number(text):
    found = NUM.findall(text or "")
    return found[-1].replace(",", "").rstrip(".") if found else None


def same(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--url", default="http://localhost:8000/v1/chat/completions")
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(args.data)][: args.n]
    correct = tokens = 0
    seconds = 0.0
    records = []
    for i, row in enumerate(rows):
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": PROMPT.format(q=row["question"])}],
            "max_tokens": args.max_tokens,
            "temperature": 0,
        }
        req = urllib.request.Request(
            args.url, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        t0 = time.time()
        try:
            reply = json.load(urllib.request.urlopen(req, timeout=600))
            text = reply["choices"][0]["message"].get("content") or ""
            used = reply["usage"]["completion_tokens"]
        except Exception as err:  # a failed request is a wrong answer, and is recorded
            text, used = f"ERROR {err}", 0
        dt = time.time() - t0
        want = row["answer"].split("####")[-1].strip().replace(",", "")
        got = last_number(text)
        ok = same(got, want)
        correct += ok
        tokens += used
        seconds += dt
        records.append({"i": i, "ok": bool(ok), "want": want, "got": got, "tokens": used, "s": round(dt, 3)})
        if (i + 1) % 20 == 0 or i + 1 == len(rows):
            print(
                f"{i + 1}/{len(rows)} correct {correct} ({100 * correct / (i + 1):.1f}%) "
                f"{tokens / max(seconds, 1e-9):.1f} tok/s end to end",
                flush=True,
            )
    summary = {
        "n": len(rows), "correct": correct, "accuracy": correct / len(rows),
        "completion_tokens": tokens, "seconds": round(seconds, 1),
        "tokens_per_second": round(tokens / max(seconds, 1e-9), 1),
    }
    json.dump({"summary": summary, "records": records}, open(args.out, "w"), indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
