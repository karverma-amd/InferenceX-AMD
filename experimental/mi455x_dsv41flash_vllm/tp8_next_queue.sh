#!/bin/bash
# The MXFP4 indexer K cache (patches_tp8_next, INDEX_DTYPE=mxfp4) on the two TP8 hosts, as one guarded queue:
#   1 gsm8k    recall.py's long-context checks (the indexer's keys, on the kernel's path and on vLLM's), then the
#              GSM8K run, with real verification
#   2 run      a 20-minute AgentX run (the default build, the three host switches)
#   3 fp8      the same 20-minute run with vLLM's FP8 index keys: the same-session reference
# and, on top of MXFP4 index keys, the host-side arms (20-minute AgentX runs unless said):
#   nofence    VLLM_DSV41_MONO_NOFENCE_EVENT=1 (the target launch's event without HIP's system-scope fence)
#   hwq1       GPU_MAX_HW_QUEUES=1 (HIP's streams on one hardware queue)
#   nofence_hwq1  both
#   profile    a 3-minute slice of the measurement build (tp8_slices.sh arm mxfp4): the layer profile, and the
#              host's side of each step (how long every rank waits for the previous target launch)
# and from patches_tp8_wip (on top of patches_tp8_next; MXFP4 index keys):
#   splitcheck the index row split's check build, a 3-minute slice (tp8_slices.sh arm xcheck): every rank's own
#              picks against the owners', as sets; any differing set stops the queue
#   split      a 20-minute run with VLLM_DSV41_MONO_INDEX_SPLIT=1
#   split_gsm8k  the recall checks and GSM8K with it
#   onestream  a 20-minute run with VLLM_DSV41_MONO_ONE_STREAM=1 (a step's outputs and status in one launch)
# and from patches_tp8_front (on top of patches_tp8_next; MXFP4 index keys): two orderings inside a layer
#   front      a 20-minute run with both (VLLM_DSV41_MONO_WQKV_EARLY=1 VLLM_DSV41_MONO_INDEX_FRONT=2)
#   front_gsm8k  the recall checks and GSM8K with both
#   wqkv, ifront1, ifront2   20-minute runs with one of them (the stage-A weights early; the index front, mode 1 or 2)
#   front_profile  the 3-minute profile slice with both and the indexer's stage stamps (tp8_slices.sh arm front)
# It starts at START (UTC, HH:MM; default: now), and only on idle GPUs on both hosts (it waits WAIT_MIN minutes for
# them, then gives up). It stops, and runs nothing more, when
#   - a stage's container was killed by someone else (a docker kill event before this queue's own stop), or
#   - a GPU process that is not this queue's container appears on either host (two checks in a row), or
#   - a stage fails its own check (a step failure, a server that did not come up, a record recall.py did not find).
#
#   tmux new -d -s mi455x_test ./tp8_next_queue.sh                      # the default stages: gsm8k, run
#   tmux new -d -s mi455x_test "START=02:15 ./tp8_next_queue.sh"
#   STAGES="gsm8k" ./tp8_next_queue.sh
#   FAST=0 STAGES=run ./tp8_next_queue.sh                               # the AgentX run as one hour of traffic
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PEER=${PEER:-ctheliosr-1b112-b09-1}
NAME=${NAME:-mi455x_test}
STAGES=${STAGES:-gsm8k run}
WAIT_MIN=${WAIT_MIN:-30}
Q=${Q:-$HERE/runs/tp8/next_$(date -u +%m%d_%H%M)}
SSH="ssh -q -o BatchMode=yes -o ConnectTimeout=10 $PEER"
WIP="$HERE/patches_tp8_next $HERE/patches_tp8_wip"
FRONT="$HERE/patches_tp8_next $HERE/patches_tp8_front"
FP8LEV="$HERE/patches_tp8_next $HERE/patches_tp8_front $HERE/patches_tp8_fp8levers"   # front + the fp8 levers (x8_row, router_fast, prime_draft)
BOTH_ORD="VLLM_DSV41_MONO_WQKV_EARLY=1 VLLM_DSV41_MONO_INDEX_FRONT=2"
SW=${EXTRA_ENV-VLLM_DSV41_MONO_TABLE_REUSE=1 VLLM_DSV41_MONO_ROUND=1 VLLM_DSV41_MONO_HOLD_OUTPUT=1}
export NAME
mkdir -p "$Q"
exec > >(tee -a "$Q/queue.log") 2>&1

foreign='p=$(rocm-smi --showpids 2>/dev/null | awk "/^[0-9]/{print \$1}"); o=$(docker top '"$NAME"' -eo pid 2>/dev/null | tail -n +2); for x in $p; do echo "$o" | grep -qw "$x" || { ps -o pid=,user=,comm= -p "$x" 2>/dev/null; }; done'
idle='[ "$(rocm-smi --showmemuse 2>/dev/null | grep "VRAM%" | sed -E "s/.*: //" | tr -d "\n")" = 0000 ] && [ "$(rocm-smi --showpids 2>/dev/null | grep -c -E "^[0-9]")" = 0 ]'
others() { { bash -c "$foreign"; $SSH "$foreign"; } 2>/dev/null | sed 's/^ *//' | grep -v '^$'; }   # GPU processes that are not ours, either host
both_idle() { bash -c "$idle" && $SSH "$idle"; }
killed_outside() {   # $1: the stage's start (epoch): a docker kill of our container before our own stop began
  local until_; until_=$(cat "$HERE/runs/tp8/last_stop_begin" 2>/dev/null || date +%s)
  [ "$until_" -ge "$1" ] || until_=$(date +%s)
  local q="timeout 20 docker events --since $1 --until $until_ --filter container=$NAME --filter event=kill --format '{{.Time}} signal {{.Actor.Attributes.signal}}' 2>/dev/null"
  { bash -c "$q" | sed "s/^/$(hostname): /"; $SSH "$q" | sed "s/^/$PEER: /"; } | grep .
}
monitor() {   # while a stage runs: another job on the GPUs -> stop our servers and the clients, flag the queue
  local hits=0
  while [ -f "$Q/stage_running" ]; do
    sleep 15
    local o; o=$(others)
    if [ -n "$o" ]; then hits=$((hits + 1)); else hits=0; fi
    if [ $hits -ge 2 ]; then
      echo "$(date -u +%T) ANOTHER JOB ON THE GPUS: $o"; echo "$o" > "$Q/abort"
      pkill -TERM -f "infx.bench agentic"; pkill -TERM -f aiperf; pkill -TERM -f gsm8k.py; pkill -TERM -f recall.py
      "$HERE/tp8_two_node.sh" stop >/dev/null 2>&1
      return
    fi
  done
}

if [ -n "${START:-}" ]; then
  t=$(date -u -d "today $START" +%s); [ "$t" -lt "$(date +%s)" ] && t=$(date -u -d "tomorrow $START" +%s)
  echo "$(date -u +%T) waiting until $(date -u -d @"$t" '+%F %T') UTC"
  while [ "$(date +%s)" -lt "$t" ]; do sleep 20; done
fi
n=0
until both_idle; do
  n=$((n + 1))
  if [ $n -gt "$WAIT_MIN" ]; then echo "$(date -u +%T) the GPUs are still in use after $WAIT_MIN minutes: not running. $(others | tr '\n' ';')"; exit 1; fi
  echo "$(date -u +%T) GPUs in use ($(others | tr '\n' ';')): waiting"; sleep 60
done
echo "=== $(date -u '+%F %T') both hosts idle: stages: $STAGES"

for stage in $STAGES; do
  s0=$(date +%s); out="$Q/$stage"; : > "$Q/stage_running"; rm -f "$Q/abort"
  monitor & mon=$!
  echo "=== $(date -u '+%F %T') stage $stage"
  want=mxfp4
  case $stage in
    gsm8k) OUT="$out" NEXT=1 INDEX_DTYPE=mxfp4 RECALL=1 EXTRA_ENV="$SW" "$HERE/tp8_gsm8k.sh" > "$Q/$stage.log" 2>&1 ;;
    run)   OUT="$out" NEXT=1 INDEX_DTYPE=mxfp4 EXTRA_ENV="$SW" "$HERE/tp8_run.sh" > "$Q/$stage.log" 2>&1 ;;
    fp8)   OUT="$out" NEXT=1 INDEX_DTYPE=fp8 EXTRA_ENV="$SW" "$HERE/tp8_run.sh" > "$Q/$stage.log" 2>&1; want=fp8 ;;
    nofence) OUT="$out" NEXT=1 INDEX_DTYPE=mxfp4 EXTRA_ENV="$SW VLLM_DSV41_MONO_NOFENCE_EVENT=1" "$HERE/tp8_run.sh" > "$Q/$stage.log" 2>&1 ;;
    hwq1)  OUT="$out" NEXT=1 INDEX_DTYPE=mxfp4 EXTRA_ENV="$SW GPU_MAX_HW_QUEUES=1" "$HERE/tp8_run.sh" > "$Q/$stage.log" 2>&1 ;;
    nofence_hwq1) OUT="$out" NEXT=1 INDEX_DTYPE=mxfp4 EXTRA_ENV="$SW VLLM_DSV41_MONO_NOFENCE_EVENT=1 GPU_MAX_HW_QUEUES=1" "$HERE/tp8_run.sh" > "$Q/$stage.log" 2>&1 ;;
    splitcheck) AB="$out" ARMS=xcheck INDEX_DTYPE=mxfp4 SLICE_S=180 "$HERE/tp8_slices.sh" > "$Q/$stage.log" 2>&1 ;;
    split) OUT="$out" NEXT=1 NEXT_DIR="$WIP" INDEX_DTYPE=mxfp4 EXTRA_ENV="$SW VLLM_DSV41_MONO_INDEX_SPLIT=1" "$HERE/tp8_run.sh" > "$Q/$stage.log" 2>&1 ;;
    split_gsm8k) OUT="$out" NEXT=1 NEXT_DIR="$WIP" INDEX_DTYPE=mxfp4 RECALL=1 EXTRA_ENV="$SW VLLM_DSV41_MONO_INDEX_SPLIT=1" "$HERE/tp8_gsm8k.sh" > "$Q/$stage.log" 2>&1 ;;
    onestream) OUT="$out" NEXT=1 NEXT_DIR="$WIP" INDEX_DTYPE=mxfp4 EXTRA_ENV="$SW VLLM_DSV41_MONO_ONE_STREAM=1" "$HERE/tp8_run.sh" > "$Q/$stage.log" 2>&1 ;;
    front) OUT="$out" NEXT=1 NEXT_DIR="$FRONT" INDEX_DTYPE=mxfp4 EXTRA_ENV="$SW $BOTH_ORD" "$HERE/tp8_run.sh" > "$Q/$stage.log" 2>&1 ;;
    front_gsm8k) OUT="$out" NEXT=1 NEXT_DIR="$FRONT" INDEX_DTYPE=mxfp4 RECALL=1 EXTRA_ENV="$SW $BOTH_ORD" "$HERE/tp8_gsm8k.sh" > "$Q/$stage.log" 2>&1 ;;
    wqkv) OUT="$out" NEXT=1 NEXT_DIR="$FRONT" INDEX_DTYPE=mxfp4 EXTRA_ENV="$SW VLLM_DSV41_MONO_WQKV_EARLY=1" "$HERE/tp8_run.sh" > "$Q/$stage.log" 2>&1 ;;
    ifront1|ifront2) OUT="$out" NEXT=1 NEXT_DIR="$FRONT" INDEX_DTYPE=mxfp4 EXTRA_ENV="$SW VLLM_DSV41_MONO_INDEX_FRONT=${stage#ifront}" "$HERE/tp8_run.sh" > "$Q/$stage.log" 2>&1 ;;
    front_profile) AB="$out" ARMS=front SLICE_S=180 "$HERE/tp8_slices.sh" > "$Q/$stage.log" 2>&1 ;;
    front_x8row) OUT="$out" NEXT=1 NEXT_DIR="$FP8LEV" INDEX_DTYPE=mxfp4 EXTRA_ENV="$SW $BOTH_ORD VLLM_DSV41_MONO_X8_ROW=1" "$HERE/tp8_run.sh" > "$Q/$stage.log" 2>&1 ;;
    front_rfast) OUT="$out" NEXT=1 NEXT_DIR="$FP8LEV" INDEX_DTYPE=mxfp4 EXTRA_ENV="$SW $BOTH_ORD VLLM_DSV41_MONO_ROUTER_FAST=1" "$HERE/tp8_run.sh" > "$Q/$stage.log" 2>&1 ;;
    front_all) OUT="$out" NEXT=1 NEXT_DIR="$FP8LEV" INDEX_DTYPE=mxfp4 EXTRA_ENV="$SW $BOTH_ORD VLLM_DSV41_MONO_X8_ROW=1 VLLM_DSV41_MONO_ROUTER_FAST=1" "$HERE/tp8_run.sh" > "$Q/$stage.log" 2>&1 ;;
    front_rfast_gsm8k) OUT="$out" NEXT=1 NEXT_DIR="$FP8LEV" INDEX_DTYPE=mxfp4 RECALL=1 EXTRA_ENV="$SW $BOTH_ORD VLLM_DSV41_MONO_ROUTER_FAST=1" "$HERE/tp8_gsm8k.sh" > "$Q/$stage.log" 2>&1 ;;
    front_all_gsm8k) OUT="$out" NEXT=1 NEXT_DIR="$FP8LEV" INDEX_DTYPE=mxfp4 RECALL=1 EXTRA_ENV="$SW $BOTH_ORD VLLM_DSV41_MONO_X8_ROW=1 VLLM_DSV41_MONO_ROUTER_FAST=1" "$HERE/tp8_gsm8k.sh" > "$Q/$stage.log" 2>&1 ;;
    front_shug) OUT="$out" NEXT=1 NEXT_DIR="$FP8LEV" INDEX_DTYPE=mxfp4 EXTRA_ENV="$SW $BOTH_ORD VLLM_DSV41_MONO_SHUG_SPLIT=1" "$HERE/tp8_run.sh" > "$Q/$stage.log" 2>&1 ;;
    front_x8row_shug) OUT="$out" NEXT=1 NEXT_DIR="$FP8LEV" INDEX_DTYPE=mxfp4 EXTRA_ENV="$SW $BOTH_ORD VLLM_DSV41_MONO_X8_ROW=1 VLLM_DSV41_MONO_SHUG_SPLIT=1" "$HERE/tp8_run.sh" > "$Q/$stage.log" 2>&1 ;;
    front_x8row_shug_gsm8k) OUT="$out" NEXT=1 NEXT_DIR="$FP8LEV" INDEX_DTYPE=mxfp4 RECALL=1 EXTRA_ENV="$SW $BOTH_ORD VLLM_DSV41_MONO_X8_ROW=1 VLLM_DSV41_MONO_SHUG_SPLIT=1" "$HERE/tp8_gsm8k.sh" > "$Q/$stage.log" 2>&1 ;;
    profile) AB="$out" ARMS=mxfp4 SLICE_S=180 "$HERE/tp8_slices.sh" > "$Q/$stage.log" 2>&1 ;;
    *) echo "unknown stage $stage" ;;
  esac
  rm -f "$Q/stage_running"; wait $mon 2>/dev/null
  why=""
  k=$(killed_outside "$s0"); [ -n "$k" ] && why="the container was killed from outside: $k"
  [ -f "$Q/abort" ] && why="another job on the GPUs: $(tr '\n' ';' < "$Q/abort")"
  logs=$(ls "$out"/node0/server.log "$out"/*/node0/server.log 2>/dev/null)
  [ -n "$logs" ] || why=${why:-"no server log"}
  if [ -z "$why" ]; then
    grep -qE "gfx1250 step: serving decode" $logs || why="the step kernel did not serve"
    grep -qE "gfx1250 step: built .* index keys $want" $logs || why=${why:-"the step was not built for $want index keys"}
    nbad=$(cat $logs "$out"/node1/server.log "$out"/*/node1/server.log 2>/dev/null | grep -cE "StepTimeout|launch [0-9]+ failed|gfx1250 step: off|Traceback")
    case $stage in nofence*) grep -q "the target launch's event has no system-scope fence" $logs || why=${why:-"the no-fence event was not in use"} ;; esac
    [ "$nbad" = 0 ] || why=${why:-"$nbad step failures / tracebacks in the server logs"}
    all=$(cat $logs "$out"/node1/server.log "$out"/*/node1/server.log 2>/dev/null)
    nearly=$(echo "$all" | grep -c "stage-A weights prefetched early"); nfront=$(echo "$all" | grep -c "index front before stage C")
    case $stage in
      front|front_gsm8k|front_profile) { [ "$nearly" = 8 ] && [ "$(echo "$all" | grep -c "index front before stage C (mode 2)")" = 8 ]; } || why=${why:-"both orderings were not built on 8 ranks ($nearly, $nfront)"} ;;
      wqkv) { [ "$nearly" = 8 ] && [ "$nfront" = 0 ]; } || why=${why:-"the early stage-A prefetch alone was not built on 8 ranks ($nearly, $nfront)"} ;;
      ifront1|ifront2) { [ "$nearly" = 0 ] && [ "$(echo "$all" | grep -c "index front before stage C (mode ${stage#ifront})")" = 8 ]; } || why=${why:-"the index front (mode ${stage#ifront}) alone was not built on 8 ranks ($nearly, $nfront)"} ;;
    esac
    case $stage in
      split*) [ "$(echo "$all" | grep -c "of the group's split")" = 8 ] || why=${why:-"the index row split was not built on 8 ranks"} ;;
      onestream) [ "$(echo "$all" | grep -c "outputs and status leave in one launch")" = 8 ] || why=${why:-"the one-launch output path was not in use on 8 ranks"} ;;
    esac
    if [ "$stage" = splitcheck ]; then   # every rank compared, and no pick set differed from its owner's
      echo "$all" | grep -oE "index split check: [0-9]+ of [0-9]+ .* so far" | sort | uniq -c | sort -rn | head -4
      ncmp=$(echo "$all" | grep -c "index split check: "); ndiff=$(echo "$all" | grep "index split check: " | grep -cvE "index split check: 0 of [1-9]")
      nrank=$(echo "$all" | grep -oE "index split check: .*\(rank [0-9]+\)" | grep -oE "rank [0-9]+" | sort -u | wc -l)
      [ "$nrank" = 8 ] || why=${why:-"the check build compared on $nrank ranks, not 8 ($ncmp lines)"}
      [ "$ndiff" = 0 ] || why=${why:-"pick sets differed from their owners' ($ndiff of $ncmp lines)"}
    fi
    case $stage in   # the fp8 levers' build lines, on all 8 ranks (bit-identical reorders behind their switches)
      front_x8row|front_all|front_all_gsm8k|front_x8row_shug|front_x8row_shug_gsm8k) [ "$(echo "$all" | grep -c "x8 rows one round trip past the flags")" = 8 ] || why=${why:-"x8_row was not built on 8 ranks"} ;;
    esac
    case $stage in
      front_rfast|front_rfast_gsm8k|front_all|front_all_gsm8k) [ "$(echo "$all" | grep -c "router fast (the Sinkhorn CTA off the shared UG)")" = 8 ] || why=${why:-"router_fast was not built on 8 ranks"} ;;
    esac
    case $stage in
      front_shug|front_x8row_shug|front_x8row_shug_gsm8k) [ "$(echo "$all" | grep -c "shug split (the shared UG over 18 workers)")" = 8 ] || why=${why:-"shug_split was not built on 8 ranks"} ;;
    esac
    if [ "$stage" = gsm8k ] || [ "$stage" = split_gsm8k ] || [ "$stage" = front_gsm8k ] || [ "$stage" = front_rfast_gsm8k ] || [ "$stage" = front_all_gsm8k ] || [ "$stage" = front_x8row_shug_gsm8k ]; then   # every record found on both paths, but one a check (the model's own misses)
      grep -E "^RECALL" "$Q/$stage.log"
      [ "$(grep -cE "^RECALL" "$Q/$stage.log")" = 4 ] || why=${why:-"recall.py did not finish its four checks"}
      grep -E "^RECALL" "$Q/$stage.log" | grep -qvE "record found (19|20)/20" && why=${why:-"recall.py did not find its records"}
    fi
  fi
  grep -E "healthy|summary:|interactivity p50|step period|correct [0-9]+ \(|^(mxfp4|xcheck|front) +[0-9]" "$Q/$stage.log" | tail -6 | cut -c1-230
  if [ -n "$why" ]; then echo "=== $(date -u '+%F %T') stage $stage: STOPPING THE QUEUE: $why"; "$HERE/tp8_two_node.sh" stop >/dev/null 2>&1; exit 1; fi
  echo "=== $(date -u '+%F %T') stage $stage done"
  n=0
  until both_idle; do
    n=$((n + 1))
    if [ $n -gt 30 ]; then echo "=== $(date -u '+%F %T') STOPPING THE QUEUE: the GPUs are not idle after the stage: $(others | tr '\n' ';')"; exit 1; fi
    sleep 10
  done
done
echo "=== $(date -u '+%F %T') queue done"
