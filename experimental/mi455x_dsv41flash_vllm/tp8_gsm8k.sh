#!/bin/bash
# GSM8K accuracy (the full test split, 1,319 questions, greedy, one request at a time: gsm8k.py) of the two-node TP8
# server with real block verification (SYNTHETIC=0) and otherwise the result run's settings: the default build, FP8
# KV, both host switches and the hold-output switch. Then a SIGTERM stop.
#   tmux new -d -s mi455x_test ./tp8_gsm8k.sh
#   EXTRA_ENV="" ./tp8_gsm8k.sh          # the switches off
#   RECALL=1 ./tp8_gsm8k.sh              # recall.py first (long contexts: the indexer's keys, both paths)
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=${OUT:-$HERE/runs/tp8/gsm8k_$(date -u +%m%d_%H%M)}
PEER=${PEER:-ctheliosr-1b112-b09-1}
DATA=${DATA:-/data/karverma_mi455/mono_research/gsm8k_test.jsonl}
N=${N:-1319}
SW=${EXTRA_ENV-VLLM_DSV41_MONO_TABLE_REUSE=1 VLLM_DSV41_MONO_ROUND=1 VLLM_DSV41_MONO_HOLD_OUTPUT=1}
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
[ "$(md5sum < "$DATA" | cut -d' ' -f1)" = 6493e22fc90d491ae8da0b88ffcfebae ] || { echo "$DATA is not the GSM8K test split"; exit 1; }
"$HERE/tp8_two_node.sh" sync >/dev/null
"$HERE/tp8_two_node.sh" check
echo "=== $(date -u '+%F %T') TP8 GSM8K, $N questions, real verification (EXTRA_ENV=$SW)"
OUT="$OUT" SYNTHETIC=0 EXTRA_ENV="$SW" "$HERE/tp8_two_node.sh" start || exit 1
until curl -sf -m 5 http://localhost:8000/health >/dev/null; do
  if grep -qE "EngineCore failed|Engine core initialization failed" "$OUT/node0/server.log" 2>/dev/null; then
    echo "the server failed"; "$HERE/tp8_two_node.sh" status; "$HERE/tp8_two_node.sh" stop; exit 1
  fi
  sleep 10
done
echo "$(date -u +%T) healthy"
if [ "${RECALL:-0}" = 1 ]; then   # about 2 minutes: keys prefill wrote and keys decode wrote, the kernel's path and vLLM's
  for args in "--records 3000 --seed 3000" "--mode generated --records 150" "--records 3000 --seed 3000 --logprobs" "--mode generated --records 150 --logprobs"; do
    # shellcheck disable=SC2086
    python3 "$HERE/recall.py" $args --asks 20 | grep -E "^RECALL|WRONG|did not"
  done
fi
python3 "$HERE/gsm8k.py" --data "$DATA" --n "$N" --out "$OUT/gsm8k.json"
echo "=== $(date -u '+%F %T') GSM8K finished (rc=$?)"
"$HERE/tp8_two_node.sh" stop
rsync -a -e "ssh -q -o BatchMode=yes" "$PEER:$OUT/node1" "$OUT/" 2>/dev/null
python3 -c "import json, sys; print('summary:', json.load(open(sys.argv[1]))['summary'])" "$OUT/gsm8k.json"
for n in node0 node1; do
  echo "-- $n: $(grep -c 'gfx1250 step: [0-9]* steps' "$OUT/$n/server.log") step-statistics lines;" \
       "step failures / tracebacks: $(grep -cE 'launch [0-9]+ failed|StepTimeout|Traceback' "$OUT/$n/server.log")"
  grep -hE "gfx1250 step: (off|serving|the state preparation|the block tables|a regular step|[0-9]+ decode steps)|regular path serves|rejection_sample_method" "$OUT/$n/server.log" \
    | sed -E 's/^.*(gfx1250 step)/\1/; s/\(rank [0-9]+\)//' | cut -c1-170 | sort | uniq -c | head -10
done
grep -h "SpecDecoding metrics" "$OUT/node0/server.log" | tail -1 | cut -c1-320
