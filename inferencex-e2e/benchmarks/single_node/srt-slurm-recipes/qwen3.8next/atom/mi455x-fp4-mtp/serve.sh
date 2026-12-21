#!/usr/bin/env bash
# ATOM Qwen3.8-Flash-Next server launcher for gfx1250 (MI455X). Env overrides:
#   TP (default 4), KV (bf16), EAGER (0/1), EXTRA (extra server args),
#   CONC (unused here), DEVS (HIP_VISIBLE_DEVICES),
#   MONO (1: the gfx1250 single-launch verify step of patch 0008; 0: the portable separate-kernel path),
#   APPLY_PATCHES (1: apply patches/0001,0004-0008 to the image's /app/ATOM first), PATCHES (their dir)
set -euo pipefail
export HIP_VISIBLE_DEVICES="${DEVS:-0,1,2,3}"
PATCHES="${PATCHES:-$(cd "$(dirname "$0")" && pwd)/patches}"
mark=/app/ATOM/.mi455x-fp4-mtp-patches
if [ "${APPLY_PATCHES:-1}" = "1" ] && [ ! -e "$mark" ]; then
  # 0002 is the InferenceX recipe itself, not an ATOM patch
  for p in "$PATCHES"/000[14-8]-*.patch; do
    git -C /app/ATOM apply "$p" || { echo "=== $(basename "$p") does not apply to /app/ATOM ===" >&2; exit 1; }
    echo "=== applied $(basename "$p") ==="
  done
  (cd "$PATCHES" && ls 000[14-8]-*.patch) > "$mark"
fi
if [ "${MONO:-1}" = "1" ]; then
  # the single launch serves only the classic GDN verify on an fp32 state; anything it refuses logs
  # "Qwen gfx1250 mono off: <reason>" and serves the portable path
  export ATOM_MONO_ENABLE=1 ATOM_ENABLE_REPLAYSSM=0 ATOM_GDN_SSM_DTYPE=fp32
else
  export ATOM_MONO_ENABLE=0
fi
TP="${TP:-4}"; KV="${KV:-bf16}"; EAGER="${EAGER:-0}"; EXTRA="${EXTRA:-}"
if [ -n "${QUANT_OVERRIDE:-}" ]; then
  QUANT="$QUANT_OVERRIDE"
else
  QUANT='{"global_quant_config":"ptpc_fp8","exclude_layer":["lm_head","*mlp.gate","*shared_expert_gate","*mlp.experts*","*mlp.shared_expert*","*hyper_connection*","*indexer*","*.ple.*","model.visual.*","mtp.*"]}'
fi
eager_arg=""; [ "$EAGER" = "1" ] && eager_arg="--enforce-eager"
# MTP speculative decode on by default; MTP=0 disables it (drops the BF16 draft experts).
mtp_args="--method mtp --num-speculative-tokens ${NSPEC:-3}"; [ "${MTP:-1}" = "0" ] && mtp_args=""
echo "=== serve: TP=$TP KV=$KV EAGER=$EAGER MONO=${MONO:-1} CHECK=${ATOM_MONO_CHECK:-0} EXTRA='$EXTRA' DEVS=$HIP_VISIBLE_DEVICES ==="
exec python3 -u -m atom.entrypoints.openai_server \
  --model /assets/model --served-model-name amd/Qwen3.8-Flash-Next-Quark-MXFP4 \
  --host 127.0.0.1 --server-port 8000 --port 29500 --data-parallel-master-port 29501 \
  --trust-remote-code -tp "$TP" --gpu-memory-utilization 0.9 \
  --max-num-seqs "${MAXSEQS:-16}" --max-num-batched-tokens 16384 --max-model-len "${MAXLEN:-32768}" \
  --block-size 64 --kv_cache_dtype "$KV" --index-cache-dtype bf16 \
  --cudagraph-capture-sizes '[1,2,4,8,16]' \
  --enable-prefix-caching --state-checkpoint-interval-tokens 8192 \
  $mtp_args \
  $eager_arg $EXTRA \
  --online_quant_config "$QUANT"
