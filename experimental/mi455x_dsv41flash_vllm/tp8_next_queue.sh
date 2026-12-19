#!/bin/bash
# The validation of the index row split (patches_tp8_next) on the two TP8 hosts, as one guarded queue:
#   1 xcheck   a slice of the check build: every rank's own picks against their owners' (must be 0 differing)
#   2 split    a slice with the split on and the layer stamps (step times, the indexer layers)
#   3 gsm8k    the GSM8K run with the split on (real verification)
#   4 run      a 20-minute AgentX run with the split on (the default build)
# It starts at START (UTC, HH:MM; default: now), and only on idle GPUs on both hosts (it waits WAIT_MIN minutes for
# them, then gives up). It stops, and runs nothing more, when
#   - a stage's container was killed by someone else (a docker kill event before this queue's own stop), or
#   - a GPU process that is not this queue's container appears on either host (two checks in a row), or
#   - a stage fails its own check (a differing pick set, a step failure, a server that did not come up).
#
#   tmux new -d -s c1run "START=02:15 ./tp8_next_queue.sh"
#   STAGES="xcheck split" ./tp8_next_queue.sh
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PEER=${PEER:-ctheliosr-1b112-b09-1}
NAME=${NAME:-c1run}
STAGES=${STAGES:-xcheck split gsm8k run}
WAIT_MIN=${WAIT_MIN:-30}
Q=${Q:-$HERE/runs/tp8/next_$(date -u +%m%d_%H%M)}
SSH="ssh -q -o BatchMode=yes -o ConnectTimeout=10 $PEER"
SW="VLLM_DSV41_MONO_TABLE_REUSE=1 VLLM_DSV41_MONO_ROUND=1 VLLM_DSV41_MONO_HOLD_OUTPUT=1 VLLM_DSV41_MONO_INDEX_SPLIT=1"
mkdir -p "$Q"
exec > >(tee -a "$Q/queue.log") 2>&1

foreign='p=$(rocm-smi --showpids 2>/dev/null | awk "/^[0-9]/{print \$1}"); o=$(docker top '"$NAME"' -eo pid 2>/dev/null | tail -n +2); for x in $p; do echo "$o" | grep -qw "$x" || { ps -o pid=,user=,comm= -p "$x" 2>/dev/null || echo "$x (gone)"; }; done'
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
      pkill -TERM -f "infx.bench agentic"; pkill -TERM -f aiperf; pkill -TERM -f gsm8k.py; pkill -TERM -f stream_probe.py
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
  case $stage in
    xcheck|split) AB="$out" ARMS="$stage" SLICE_S=150 "$HERE/tp8_slices.sh" > "$Q/$stage.log" 2>&1 ;;
    gsm8k)        OUT="$out" NEXT=1 EXTRA_ENV="$SW" "$HERE/tp8_gsm8k.sh" > "$Q/$stage.log" 2>&1 ;;
    run)          OUT="$out" NEXT=1 EXTRA_ENV="$SW" "$HERE/tp8_run.sh" > "$Q/$stage.log" 2>&1 ;;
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
    nbad=$(cat $logs "$out"/node1/server.log "$out"/*/node1/server.log 2>/dev/null | grep -cE "StepTimeout|launch [0-9]+ failed|gfx1250 step: off|Traceback")
    [ "$nbad" = 0 ] || why=${why:-"$nbad step failures / tracebacks in the server logs"}
    if [ "$stage" = xcheck ]; then
      cat $logs "$out"/*/node1/server.log 2>/dev/null | grep "index split check" | sed -E 's/^.*index split check: //' | awk '{r=$NF; last[r]=$0} END{for (k in last) print "   " last[k]}' | sort
      cat $logs "$out"/*/node1/server.log 2>/dev/null | grep "index split check" | grep -qvE "check: 0 of [0-9]+ " && why=${why:-"pick sets differed from their owners'"}
      [ "$(cat $logs "$out"/*/node1/server.log 2>/dev/null | grep -c 'index split check')" -ge 8 ] || why=${why:-"no check line from every rank"}
    fi
  fi
  grep -E "healthy|^arm |^(xcheck|split) +[0-9]|intvty|summary:|interactivity p50|step period|correct [0-9]+ \(" "$Q/$stage.log" | tail -8 | sed -E 's/\(records_manager.*//' | cut -c1-230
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
