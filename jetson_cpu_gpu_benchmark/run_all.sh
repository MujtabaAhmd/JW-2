#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
VIDEO=$(realpath "${1:?Usage: bash run_all.sh VIDEO [frames] [repeats] [results-dir]}")
FRAMES=${2:-600}
REPEATS=${3:-3}
OUT=${4:-results}
TASKS=${TASKS:-"face object classify segment"}
mkdir -p "$OUT"
{
 date -Is; cat /etc/nv_tegra_release; uname -a; nvpmodel -q || true
 python --version; /usr/local/cuda/bin/nvcc --version || true
 dpkg-query -W nvidia-jetpack nvidia-l4t-core libnvinfer10 python3-libnvinfer || true
 jetson_clocks --show || true; free -m
 python -c 'import cv2,onnxruntime,tensorrt; print(cv2.__version__,onnxruntime.__version__,tensorrt.__version__)'
 sha256sum "$VIDEO" models/*.onnx
} > "$OUT/environment.txt" 2>&1
for ((r=1;r<=REPEATS;r++)); do
 for task in $TASKS; do
  for pipeline in serial overlap; do
   if (( r % 2 )); then order=(cpu gpu); else order=(gpu cpu); fi
   for backend in "${order[@]}"; do
    python benchmark.py --source "$VIDEO" --task "$task" --backend "$backend" \
      --frames "$FRAMES" --run "$r" --pipeline "$pipeline" --out "$OUT"
    sleep 5
   done
  done
 done
done
python report.py --results "$OUT"
