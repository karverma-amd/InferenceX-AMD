#!/bin/bash
# vrun.sh <script in this folder> : python in the image with every vllm/ file the working tree changes against
# master copied over the installed vLLM (what the patch set does at server start). GPU=<ids> adds the devices
# (a kernel unit test); without it the container is CPU only. Container name: mi455x_test_unit.
W=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
V=${VTREE:?set VTREE to the patched vLLM checkout (tp8_exp/README.md: the tree)}
S=/opt/venv/lib/python3.14/site-packages
IMAGE=${IMAGE:-rocm/vllm-dev:nightly_455_wip__torch__1216_b499}
DEV=""
[ -n "${GPU:-}" ] && DEV="--device=/dev/kfd --device=/dev/dri --group-add video --ipc=host --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=$GPU"
(cd "$V" && { git diff --name-only master -- vllm; git ls-files --others --exclude-standard -- vllm; } | sort -u | tar cf "$W/.overlay.tar" -T -)
docker run --rm --name mi455x_test_unit --cpus 16 $DEV -v "$W":/w:ro -v /data:/data:ro \
  -e VLLM_ROCM_USE_AITER=1 -e AITER_TRITON_LOG_LEVEL=ERROR -e PYTHONUNBUFFERED=1 ${ENVS:-} \
  --entrypoint bash "$IMAGE" -lc "cd $S && tar xf /w/.overlay.tar && cd /tmp && python3 /w/$1 2>&1 | grep -v -E 'aiter\]|torchcodec|vllm._C'"
