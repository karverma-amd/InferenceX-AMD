#!/bin/bash
# Wait for the serve.sh server to report healthy and answer one chat request, then run bench.sh.
# Meant to run inside tmux so the one-hour AgentX run survives a dropped SSH session.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PORT=${PORT:-8000}
LOG=${SERVER_LOG:-}
echo "waiting for http://localhost:$PORT/health"
until curl -sf -m 5 "http://localhost:$PORT/health" >/dev/null; do
  if [ -n "$LOG" ] && grep -qE "Traceback|EngineCore failed" "$LOG"; then
    echo "server failed; see $LOG"; exit 1
  fi
  sleep 15
done
curl -sf -m 300 "http://localhost:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-ai/DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"Say hi."}],"max_tokens":32}' \
  | head -c 600; echo
exec "$HERE/bench.sh"
