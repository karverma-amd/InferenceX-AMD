#!/bin/bash
# One decoder layer of DeepSeek-V4.1-Flash, component by component and switch by switch, on ONE MI455X GPU
# (layer_bench.py; no server, no model weights). The image's vLLM with the patched tree laid over it.
#   ./layer_bench.sh                                   # GPU 0; rows 6,48,150,192; contexts 4096,32768,131072
#   GPU=2 ./layer_bench.sh "" --rows 150 --ctx 32768   # other GPU, a subset
#   ./layer_bench.sh "" --only mhc,linear,shared       # some components (mhc linear shared router attn indexer meta)
#   ./layer_bench.sh "AITER_LOG_LEVEL=WARNING" --iters 100 --burst 50
#   ./layer_bench.sh "" --dry                          # no GPU: tiny shapes on Triton's interpreter, checks the script only
# First argument: extra container environment ("A=1 B=2", may be ""); the rest goes to layer_bench.py.
# TREE: the patched vLLM checkout (default /tmp/rb_port/stepprof/vllm; any tree with patches 0001-0036 works).
# Output: progress lines, then the table and the projection; also out/layer_bench.log and out/layer_bench.json.
# Every run builds aiter's Mega-MHC module (2-3 minutes, as a server start does) and compiles the Triton/FlyDSL
# kernels. KEEP_JIT=1 keeps aiter's builds in ./jit for the next run, but aiter then looks for ALL its C++ modules
# there and rebuilds the ones the image ships prebuilt on the first run (slow once): leave it off in a short window.
# Do not run it on a GPU a server is using.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
IMAGE=${IMAGE:-rocm/vllm-dev:nightly_455_wip__torch__1216_b499}
TREE=${TREE:-/tmp/rb_port/stepprof/vllm}
MODEL_DIR=${MODEL_DIR:-/mnt/data/jiaolyu/DeepSeek-V4.1-Flash}     # only its config.json is read; fallbacks are built in
GPU=${GPU:-0}
NAME=${NAME:-rb_port_stepprof_mb_layer}
envs=""; for kv in ${1:-}; do envs+=" -e $kv"; done
[ $# -gt 0 ] && shift
mkdir -p "$HERE/out"
JIT=""; [ "${KEEP_JIT:-0}" = 1 ] && { mkdir -p "$HERE/jit"; JIT="-e AITER_JIT_DIR=/s/jit"; }
[ -d "$TREE/vllm" ] || { echo "TREE=$TREE has no vllm/ folder" >&2; exit 2; }
DEVICES="--device=/dev/kfd --device=/dev/dri --group-add video"
LOG=layer_bench.log
case " $* " in *" --dry "*) DEVICES=""; LOG=layer_bench_dry.log;; esac
CFG=""; [ -f "$MODEL_DIR/config.json" ] && CFG="-v $MODEL_DIR/config.json:/cfg/config.json:ro"
docker run --rm --name "$NAME" $DEVICES --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1:-1 \
  -e HIP_VISIBLE_DEVICES="$GPU" -e FLYDSL_GPU_ARCH=gfx1250 -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_MOE=1 \
  -e VLLM_ROCM_USE_AITER_LINEAR=0 -e VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=True -e AITER_TRITON_LOG_LEVEL=ERROR \
  -e AITER_LOG_LEVEL=WARNING $JIT -e PYTHONUNBUFFERED=1 -e BENCH_ARGS="$*" -e LOG="$LOG" $envs \
  -v "$TREE":/wt:ro -v "$HERE":/s $CFG --entrypoint bash "$IMAGE" -lc '
    SITE=$(python3 -c "import os, vllm; print(os.path.dirname(vllm.__file__))" 2>/dev/null | tail -1)
    cp -r /wt/vllm/. "$SITE"/ || { echo "could not lay the tree over $SITE"; exit 2; }
    cd /tmp && timeout ${TIMEOUT:-3600} python3 /s/layer_bench.py --config /cfg/config.json --out /s/out $BENCH_ARGS \
      2>&1 | grep -v -E "aiter\]|torchcodec|vllm._C" | tee /s/out/$LOG
    exit ${PIPESTATUS[0]}'
rc=$?
echo "exit $rc; log: $HERE/out/$LOG"
exit $rc
