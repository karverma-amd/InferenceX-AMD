#!/bin/bash
# Short AgentX C1 slices of the two-node TP8 server (tp8_two_node.sh), one server start an arm: about 5 minutes of
# loading, then SLICE_S seconds of traffic, then a SIGTERM stop of both nodes. Not result runs. Every arm is the
# measurement build (VLLM_DSV41_MONO_GAP=1): the step log splits the time between two target launches.
#   base     the step kernel, both host switches off
#   both     + VLLM_DSV41_MONO_TABLE_REUSE=1 VLLM_DSV41_MONO_ROUND=1
#   profile  both + the layer stamps (layer_profile.py prints each rank's layers after the slice). Before the AgentX
#            traffic it serves one long answer to a short prompt: the first sampled steps are short-context ones
#            (no index scan), the later ones AgentX's long contexts
#   kvfp4    profile with --kv-cache-dtype nvfp4_ds_mla (the compressed cache as NVFP4 records; the kernel's kv fp4)
#   trace    both, and before the AgentX traffic stream_probe.py's short answers (chunk arrival times, a short and a
#            long prompt). The measurement build logs every request's first served steps and what the regular path
#            left queued before them: summarized after the slice
#   hold     trace with VLLM_DSV41_MONO_HOLD_OUTPUT=1 (a regular step's tokens wait for the drafts it draws)
#   hold_hwq1  hold with GPU_MAX_HW_QUEUES=1 (HIP's streams on one hardware queue: nothing of another stream runs
#            beside a target launch)
#   mxfp4    (patches_tp8_next) profile with the MXFP4 indexer K cache (INDEX_DTYPE=mxfp4)
#   nofence  (patches_tp8_next) hold with VLLM_DSV41_MONO_NOFENCE_EVENT=1 (the target launch's event without HIP's
#            system-scope fence)
#   front    (patches_tp8_next + patches_tp8_front) mxfp4 with the two orderings (VLLM_DSV41_MONO_WQKV_EARLY=1
#            VLLM_DSV41_MONO_INDEX_FRONT=2) and the indexer's stage stamps
#   xcheck   (patches_tp8_next + patches_tp8_wip) both + VLLM_DSV41_MONO_INDEX_SPLIT=check: every rank selects every
#            row and compares each row's picks, as a set, with its owner's (logged with the step statistics)
#   split    (patches_tp8_next + patches_tp8_wip) profile with VLLM_DSV41_MONO_INDEX_SPLIT=1
#            (both with INDEX_DTYPE's index keys: fp8 unless set)
#
#   tmux new -d -s mi455x_test "ARMS='both profile' ./tp8_slices.sh"
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ARMS=${ARMS:-base both}
SLICE_S=${SLICE_S:-180}
START_S=${START_S:-600}   # give a start this long to report healthy
AB=${AB:-$HERE/runs/tp8/slices_$(date -u +%m%d_%H%M)}
PEER=${PEER:-ctheliosr-1b112-b09-1}
NAME=${NAME:-mi455x_test}
SSH="ssh -q -o BatchMode=yes -o ConnectTimeout=10 $PEER"
WIP="$HERE/patches_tp8_next $HERE/patches_tp8_wip"
mkdir -p "$AB"
exec > >(tee -a "$AB/slices.log") 2>&1

idle() {  # both hosts: no VRAM in use, no KFD process
  local q='[ "$(rocm-smi --showmemuse 2>/dev/null | grep "VRAM%" | sed -E "s/.*: //" | tr -d "\n")" = 0000 ] && [ "$(rocm-smi --showpids 2>/dev/null | grep -c -E "^[0-9]")" = 0 ]'
  bash -c "$q" && $SSH "$q"
}
failed() {  # either node's server died or logged a failed engine
  local q="! docker ps --format '{{.Names}}' | grep -qx $NAME || grep -qE 'EngineCore failed|Engine core initialization failed' $1/NODE/server.log 2>/dev/null"
  bash -c "${q//NODE/node0}" || $SSH "${q//NODE/node1}"
}

"$HERE/tp8_two_node.sh" sync >/dev/null
"$HERE/tp8_two_node.sh" check
BOTH="VLLM_DSV41_MONO_TABLE_REUSE=1 VLLM_DSV41_MONO_ROUND=1"
for arm in $ARMS; do
  mono=1; env="VLLM_DSV41_MONO_GAP=1"; kv=fp8; next=${NEXT:-0}; next_dir=${NEXT_DIR:-}; index=${INDEX_DTYPE:-fp8}
  case $arm in
    base)    ;;
    both)    env+=" $BOTH" ;;
    trace)   env+=" $BOTH" ;;
    hold)    env+=" $BOTH VLLM_DSV41_MONO_HOLD_OUTPUT=1" ;;
    hold_hwq1) env+=" $BOTH VLLM_DSV41_MONO_HOLD_OUTPUT=1 GPU_MAX_HW_QUEUES=1" ;;
    mxfp4)   env+=" $BOTH VLLM_DSV41_MONO_LAYER_STAMPS=/out/layers"; next=1; index=mxfp4 ;;
    front)   env+=" $BOTH VLLM_DSV41_MONO_LAYER_STAMPS=/out/layers VLLM_DSV41_MONO_WQKV_EARLY=1 VLLM_DSV41_MONO_INDEX_FRONT=2"; next=1; next_dir="$HERE/patches_tp8_next $HERE/patches_tp8_front"; index=mxfp4 ;;
    nofence) env+=" $BOTH VLLM_DSV41_MONO_HOLD_OUTPUT=1 VLLM_DSV41_MONO_NOFENCE_EVENT=1"; next=1 ;;
    xcheck)  env+=" $BOTH VLLM_DSV41_MONO_INDEX_SPLIT=check"; next=1; next_dir=$WIP ;;
    split)   env+=" $BOTH VLLM_DSV41_MONO_LAYER_STAMPS=/out/layers VLLM_DSV41_MONO_INDEX_SPLIT=1"; next=1; next_dir=$WIP ;;
    profile) env+=" $BOTH VLLM_DSV41_MONO_LAYER_STAMPS=/out/layers" ;;
    kvfp4)   env+=" $BOTH VLLM_DSV41_MONO_LAYER_STAMPS=/out/layers"; kv=nvfp4_ds_mla ;;
    *) echo "unknown arm $arm"; continue ;;
  esac
  out="$AB/$arm"
  echo "=== $(date -u '+%F %T') TP8 slice $arm (MONO=$mono, kv $kv, index keys $index${env:+, $env}), ${SLICE_S}s"
  until idle; do echo "$(date -u +%T) waiting for idle GPUs on both hosts"; sleep 30; done
  OUT="$out" MONO=$mono KV_DTYPE=$kv INDEX_DTYPE=$index NEXT=$next NEXT_DIR="$next_dir" EXTRA_ENV="$env" "$HERE/tp8_two_node.sh" start \
    || { echo "slice $arm: start failed"; continue; }
  ok=1; t0=$(date +%s)
  until curl -sf -m 5 http://localhost:8000/health >/dev/null; do
    if failed "$out" || [ $(( $(date +%s) - t0 )) -gt "$START_S" ]; then ok=0; break; fi
    sleep 5
  done
  if [ $ok = 1 ]; then
    echo "$(date -u +%T) healthy after $(( $(date +%s) - t0 )) s; one request:"
    curl -sf -m 300 http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"model":"deepseek-ai/DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"What is 17 * 23? Answer with the number."}],"max_tokens":64}' | head -c 400; echo
    case $env in *LAYER_STAMPS*)   # short-context steps for the profile: one long answer to a short prompt
      curl -sf -m 120 http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
        -d '{"model":"deepseek-ai/DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"Write a very long, detailed story about a lighthouse keeper. Do not stop early."}],"max_tokens":6000,"temperature":1}' \
        | python3 -c 'import json,sys; u=json.load(sys.stdin)["usage"]; print("short-context request:", u)' ;;
    esac
    if [ "$arm" = trace ] || [ "$arm" = hold ] || [ "$arm" = hold_hwq1 ] || [ "$arm" = nofence ]; then
      "$HERE/stream_probe.py" --tokens 16 64 --repeat 3 --prompt-words 20 40000 2>&1 | tee "$out/probe.txt" | cut -c1-330
    fi
    TP=8 MONO=$mono OUT="$out" AIPERF_EXPERIMENTAL_FAST=1 "$HERE/bench.sh" > "$out/bench.out" 2>&1 &
    sleep "$SLICE_S"
    pkill -TERM -f "infx.bench agentic"; sleep 3; pkill -TERM -f aiperf; sleep 3; pkill -KILL -f aiperf
    grep -E "done=|intvty" "$out/bench.out" | tail -2 | cut -c1-150
  else
    echo "slice $arm: the server did not come up in $(( $(date +%s) - t0 )) s"
    LINES_SHOWN=14 "$HERE/tp8_two_node.sh" status
  fi
  "$HERE/tp8_two_node.sh" stop
  rsync -a -e "ssh -q -o BatchMode=yes" "$PEER:$out/node1" "$out/" 2>/dev/null
  for n in node0 node1; do
    echo "-- $n"
    grep -hE "gfx1250 step: (off|built|serving|the state preparation|the output slot|no state|the block tables|the preparation launch fills|[0-9]+ decode steps)|regular path serves|StepTimeout|index split check|MonoUnsupported|Traceback" "$out/$n/server.log" 2>/dev/null \
      | sed -E 's/^.*(gfx1250 step)/\1/; s/\(rank [0-9]+\)//; s/built in [0-9.]+ s/built in N s/' | cut -c1-190 | sort | uniq -c | head -14
  done
  if [ "$arm" = trace ] || [ "$arm" = hold ] || [ "$arm" = hold_hwq1 ] || [ "$arm" = nofence ]; then
    python3 - "$out/node0/server.log" <<'PY'
import re, statistics, sys
rows = []
for line in open(sys.argv[1], errors="replace"):
    m = re.search(r"a request of (\d+) served steps, its first (\d+): periods ([0-9. ]*) ms; target launches ([0-9. ]+) ms; "
                  r"from a launch's end to the next one's start ([0-9. -]*) ms; .*first step ([0-9.]+) ms after", line)
    if m:
        f = lambda t: [float(x) for x in t.split()]
        rows.append((int(m.group(1)), f(m.group(3)), f(m.group(4)), f(m.group(5)), float(m.group(6))))
print(f"{len(rows)} requests with their first served steps logged (rank 0)")
if rows:
    med = statistics.median
    q = sorted(r[4] for r in rows)
    print(f"GPU work queued before a request's first served step: median {med(q):.2f} ms, p90 {q[int(len(q) * 0.9)]:.2f}, max {q[-1]:.2f}")
    for i in range(6):
        per = [r[1][i] for r in rows if len(r[1]) > i]; tg = [r[2][i] for r in rows if len(r[2]) > i]; gp = [r[3][i] for r in rows if len(r[3]) > i]
        if per:
            print(f"  step {i + 1}: target launch {med(tg):.3f} ms; then {med(gp):.3f} ms to the next launch (p90 {sorted(gp)[int(len(gp) * 0.9)]:.3f}); period {med(per):.3f} ms ({len(per)} requests)")
    for r in rows[:6]:
        print("  e.g.", r[0], "steps: periods", " ".join(f"{x:.2f}" for x in r[1][:8]), "| launches", " ".join(f"{x:.2f}" for x in r[2][:8]), f"| queued {r[4]:.2f}")
PY
  fi
  if [ "$arm" = profile ] || [ "$arm" = kvfp4 ] || [ "$arm" = split ] || [ "$arm" = mxfp4 ] || [ "$arm" = front ]; then
    for f in "$out"/node0/layers.rank0.bin "$out"/node1/layers.rank4.bin; do [ -f "$f" ] && "$HERE/layer_profile.py" "$f" --roles; done
  fi
  sleep 10
done
echo "=== $(date -u +%T) done"
python3 - "$AB" $ARMS <<'EOF'
import re, statistics, sys
ab, arms = sys.argv[1], sys.argv[2:]
pat = re.compile(r"period ([0-9.]+) ms, target launch ([0-9.]+) ms, ([0-9.]+) tokens a step, ([0-9.]+) tokens/s.*?between targets: ([0-9.]+) ms before the draft launch, draft launch ([0-9.]+) ms, ([0-9.]+) ms after it[^\n]*?\(rank (\d)\)")
print(f"{'arm':8} {'rank':>4} {'lines':>5} {'period':>7} {'target':>7} {'before':>7} {'draft':>7} {'after':>7} {'tok/s':>6}   errors")
for a in arms:
    for node, ranks in (("node0", "0"), ("node1", "4")):
        try:
            s = open(f"{ab}/{a}/{node}/server.log", errors="replace").read()
        except OSError:
            print(f"{a:8} {node}: no log"); continue
        bad = len(re.findall(r"Traceback|StepTimeout|gfx1250 step: off|differs from", s))
        r = [tuple(map(float, m[:7])) for m in pat.findall(s) if m[7] in ranks]
        if not r:
            print(f"{a:8} {ranks:>4} no step lines; errors {bad}"); continue
        m = lambda i: statistics.median(x[i] for x in r)
        print(f"{a:8} {ranks:>4} {len(r):5d} {m(0):7.3f} {m(1):7.3f} {m(4):7.3f} {m(5):7.3f} {m(6):7.3f} {m(3):6.0f}   {bad}")
EOF
