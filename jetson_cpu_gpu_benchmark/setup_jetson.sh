#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cat /etc/nv_tegra_release
uname -m
sudo apt-get update
sudo apt-get install -y python3-venv python3-opencv python3-numpy python3-pip
# TensorRT Python bindings and CUDA are supplied by JetPack, not PyPI.
if ! /usr/bin/python3 -c 'import tensorrt; assert int(tensorrt.__version__.split(".")[0]) == 10'; then
  echo 'Install the matching JetPack 6.2.x SDK components (e.g. sudo apt install nvidia-jetpack) first.' >&2
  exit 1
fi
/usr/bin/python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install 'numpy==1.26.4' 'onnxruntime==1.20.1'
.venv/bin/python - <<'PY'
import cv2, numpy, onnxruntime, tensorrt
print('OpenCV:', cv2.__version__, 'NumPy:', numpy.__version__)
print('ONNX Runtime:', onnxruntime.__version__, onnxruntime.get_available_providers())
print('TensorRT:', tensorrt.__version__)
assert 'CPUExecutionProvider' in onnxruntime.get_available_providers()
PY
command -v tegrastats
