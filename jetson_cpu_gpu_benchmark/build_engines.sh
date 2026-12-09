#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
if [[ ! -x "$TRTEXEC" ]]; then TRTEXEC=$(command -v trtexec); fi
mkdir -p engines
precision="${1:-fp32}"
case "$precision" in
 fp32) extra=(--noTF32);;
 fp16) extra=(--fp16 --noTF32);;
 *) echo 'Usage: bash build_engines.sh [fp32|fp16]' >&2; exit 2;;
esac
shift || true
if (( $# == 0 )); then set -- face object classify segment; fi
for task in "$@"; do
  case "$task" in face|object|classify|segment) ;; *) echo "Invalid task: $task" >&2; exit 2;; esac
  test -s "models/$task.onnx"
  "$TRTEXEC" --onnx="models/$task.onnx" --saveEngine="engines/${task}_${precision}.engine" \
    --skipInference --memPoolSize=workspace:1024 "${extra[@]}" 2>&1 | tee "engines/${task}_${precision}_build.log"
done
