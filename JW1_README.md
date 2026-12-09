# Jetson Warriors — Workshop II | JW Group 1

CS-477 Computer Vision · SEECS CV Face-Off 2026 · NVIDIA Jetson Orin Nano 8 GB

## 1. What we are delivering

The workshop guide assigns JW1 the first 25 minutes: architecture (0–5), CUDA and accelerated libraries (5–15), and a real-time vision demonstration with a CPU/GPU comparison (15–25). JW1 owns the working reference application; JW2 uses it for profiling and AI-assisted optimization. The voice note additionally requests multiple CPU/GPU scripts and performance/pipelining comparisons. Therefore **YuNet face detection is the shared reference application**, and the other models are optional additional demonstrations. This is a proposed implementation, not a hardware-validated result.

| Demonstration | Model/operation | CPU | GPU | Priority |
|---|---|---|---|---|
| Explicit CUDA | Pixel inversion | Single-thread C++ | Custom CUDA kernel | Required |
| Face detection | YuNet 2023mar | ONNX Runtime CPU | TensorRT FP32 | Required; shared with JW2 |
| Object detection | YOLOv8n | ONNX Runtime CPU | TensorRT FP32 | Optional |
| Image classification | ResNet-18 | ONNX Runtime CPU | TensorRT FP32 | Optional |
| Semantic segmentation | DeepLabV3 MobileNetV3 | ONNX Runtime CPU | TensorRT FP32 | Optional |

YOLOv8n COCO weights detect the supported COCO classes (e.g., bottle, person, cup, book); **pen is not a COCO class**. Do not claim pen detection without a separately trained model. No facial recognition or identity matching is performed. Model choices are our proposed examples, not mandates from the guide. The guide's preferred candidate is Jetson Inference; this implementation uses TensorRT directly to keep the same ONNX graph and precision across processors. Coordinate this choice with JW2 and both sections.

## 2. Architecture and presentation notes

The Orin Nano combines ARM CPU cores and an NVIDIA CUDA-capable GPU, sharing physical system memory. Separate logical CUDA allocations and explicit copies still incur costs; unified physical memory does not imply free data movement or zero synchronization. CPU threads execute general-purpose instructions; CUDA kernels launch grids of blocks and threads for parallel operations. OpenCV CPU functions run on the CPU; `cv2.cuda` functions require an appropriate CUDA-enabled OpenCV build. PyTorch and TensorFlow expose tensor operations and inference on supported GPU builds. TensorRT optimizes a trained network for NVIDIA GPU inference, not model training. These examples do not require PyTorch, TensorFlow, or CUDA-enabled OpenCV on the Jetson itself. A custom CUDA C++ kernel supplies the explicit GPU-programming example.

```text
Serial CPU: video decode -> resize/normalize -> ORT CPU inference -> decode/NMS -> annotate
Serial GPU: video decode -> resize/normalize -> host-to-device -> TensorRT GPU inference
                                              -> synchronize -> device-to-host -> decode/NMS -> annotate
Overlap:    CPU reads/prepares frame N+1 while inference/postprocessing of frame N occurs.
```

The overlap mode is CPU prefetch, not CUDA multi-stream or zero-copy. It uses one background worker and processes frames in order. GPU inference timing includes transfer and synchronization, so it is completed backend latency, not GPU kernel-only latency. GPU and CPU backends have different optimizers; results compare full backends using the same model, not identical low-level instructions. A small model or workload may be faster on CPU due to transfer, launch, synchronization, and CPU-side stages. A faster inference stage may not translate into the same speedup for the full pipeline.

## 3. Files and platform requirements

- `setup_jetson.sh`: Python environment, CPU ONNX Runtime and system TensorRT verification.
- `fetch_face.py`: checksum-verified download of the fixed-shape YuNet model.
- `export_models.py`: optional PC-side export of the other models, and download of YuNet.
- `build_engines.sh`: compile TensorRT engines on the actual Jetson.
- `backends.py`, `vision.py`, `benchmark.py`: inference backends, common vision logic, timing and hardware metrics.
- `face_cpu.sh`, `face_gpu.sh`, `object_cpu.sh`, `object_gpu.sh`, `classify_cpu.sh`, `classify_gpu.sh`, `segment_cpu.sh`, `segment_gpu.sh`: eight runnable wrappers.
- `live_demo.py`: camera or local video preview with annotations and timing overlay.
- `cuda_demo.cu`: equivalent C++ CPU and CUDA GPU pixel inversion, with exact pixel verification.
- `run_all.sh`, `report.py`: repeated paired benchmarks and CSV comparison.
- `test_benchmark.py`: synthetic host-side smoke tests (not real-model or GPU validation).

Target: JetPack 6.x with TensorRT 10.x and CUDA 12, aarch64 Ubuntu, system Python 3.10. The previously reported L4T R36.4.3 is a useful starting point but verify the actual board. The code is not intended for JetPack 5/TensorRT 8 APIs. The course microSD configuration is supported; do not change storage or OS just for this demo. Run setup before the session, not in class. If any dependency fails, resolve it on the board before claiming a working demo.

## 4. Quick start — primary JW1 reference

Copy/extract this project onto the Jetson. Use a terminal in the project directory. First record/verify the existing environment:

```bash
cat /etc/nv_tegra_release
uname -m
python3 --version
/usr/local/cuda/bin/nvcc --version
sudo nvpmodel -q
sudo jetson_clocks --show
/usr/bin/python3 -c 'import tensorrt; print(tensorrt.__version__)'
command -v tegrastats
```

If the matching JetPack components are absent, install the version compatible with the installed L4T using NVIDIA's instructions; do not mix random desktop CUDA packages or upgrade JetPack mid-project. Check available disk space first. Setup requires network access, sudo, and a working JetPack TensorRT install.

```bash
bash setup_jetson.sh
source .venv/bin/activate
python fetch_face.py
bash build_engines.sh fp32 face
python -m unittest -v test_benchmark.py
```

The TensorRT engine is built on the target device; do not copy engines built for another device or TensorRT release. `--noTF32` is used to disable TF32 for the FP32 comparison. Model files are not bundled and need to be downloaded before the workshop. Keep the ONNX file and GPU engine together; rebuild the engine whenever the model changes. Use `sha256sum models/face.onnx engines/face_fp32.engine` to record the association.

### Prepare common input

Use a local, consented video with clearly visible faces and several relevant objects, preferably 640×480 or 1280×720 and at least 600 frames. Share the identical file with JW2. Place it at `data/test.mp4`. No identifiable footage should be submitted to external AI services. Optional recording command for a USB camera (verify camera index):

```bash
mkdir -p data
# If ffmpeg is installed, record locally; ensure participants consent.
ffmpeg -f v4l2 -video_size 640x480 -framerate 15 -i /dev/video0 -t 45 -c:v libx264 -pix_fmt yuv420p data/test.mp4
```

If camera recording is unavailable, use a suitable existing local clip. Verify the file plays and has enough frames. A 600-frame benchmark is chosen to make hardware sampling useful; lower frame counts only for functional testing.

### Run CPU and GPU baselines

```bash
bash face_cpu.sh --source data/test.mp4 --frames 300 --warmup 30 --run 1
bash face_gpu.sh --source data/test.mp4 --frames 300 --warmup 30 --run 1
python report.py --results results
```

The wrappers expect `.venv` and are launched from the project directory. The default results folder refuses to overwrite an existing run. Use a new `--run` or `--out` directory for each new experiment. For the final comparison use the repeated benchmark below in a separate directory:

```bash
TASKS=face bash run_all.sh data/test.mp4 600 3 results_face_final
```

This executes CPU and GPU for both serial and overlapped pipelines, three repeats each. The backend order alternates across repeats to reduce ordering bias. Use a fixed power mode, cooling, CPU thread count (default 4), same source bytes, same input dimensions, batch size 1, same graph, FP32, 30 warmup iterations, and identical postprocessing. Check temperatures and throttling. Repeat in stable conditions. Do not use `sudo jetson_clocks` to alter the configuration unless both groups explicitly agree and record it. If 600 frames are unavailable, adjust both arms identically.

### Live detection during the presentation

```bash
source .venv/bin/activate
python live_demo.py --task face --backend cpu --source data/test.mp4
python live_demo.py --task face --backend gpu --source data/test.mp4
# Optional live camera, if GUI and V4L2 camera verified:
python live_demo.py --task face --backend gpu --source 0
```

Press `q` to close. Requires graphical display. The preview's smoothed FPS excludes GUI display/wait and is not a controlled benchmark. Use saved `first_annotated.jpg` files and benchmark results for fallback or headless sessions. A second terminal can run `tegrastats --interval 500` (Ctrl+C to stop). The benchmark itself collects tegrastats automatically.

## 5. Required CUDA kernel demonstration

This example inverts an 8-bit synthetic grayscale image. CPU loops through pixels sequentially; GPU launches one CUDA thread per pixel (256 threads per block, bounds check). Outputs must agree exactly. It separately times CPU processing, GPU operation including copies/synchronization, and GPU kernel-only latency with CUDA events. Build and test before the workshop:

```bash
/usr/local/cuda/bin/nvcc -O3 -arch=sm_87 cuda_demo.cu -o cuda_demo
./cuda_demo 64 64 500 | tee cuda_small.txt
./cuda_demo 1920 1080 500 | tee cuda_large.txt
```

The program outputs `cuda_input.pgm`, `cuda_cpu.pgm`, `cuda_gpu.pgm`; these are overwritten by each run. Compare the files with `cmp cuda_cpu.pgm cuda_gpu.pgm`. The CPU is single-threaded for this teaching example, not a best-possible multicore baseline. In another terminal, optionally monitor `tegrastats --interval 100`; short workloads may not produce useful monitoring samples. Small input can show GPU overhead exceeding useful compute. Do not promise that the large image must be faster on the GPU.

Check whether OpenCV CUDA is actually available:

```bash
python - <<'PY'
import cv2
print(cv2.__version__)
print('CUDA device count:',cv2.cuda.getCudaEnabledDeviceCount() if hasattr(cv2,'cuda') else 'unavailable')
print(cv2.getBuildInformation())
PY
```

If OpenCV reports no CUDA support, explain that this is a build limitation, then demonstrate the explicit CUDA kernel and TensorRT instead. No OpenCV rebuild during the workshop.

## 6. Optional models for the voice-note request

Export the other models on a PC (Python 3.10/3.11 recommended; network required). These versions are a proposed reproducible export environment, not tested here. Windows users can use WSL or a Linux PC; if using Windows native, adapt venv activation. Review upstream licenses (especially Ultralytics) before distributing weights or integrating the code into another project.

```bash
python3 -m venv .export-venv
source .export-venv/bin/activate
python -m pip install 'numpy==1.26.4' 'torch==2.5.1' 'torchvision==0.20.1' 'onnx==1.17.0' 'ultralytics==8.3.40'
python export_models.py
python -m pip freeze > export_requirements.txt
```

Transfer the generated `models/` directory and export manifest to the Jetson project. Use identical files for CPU and GPU. Then on the Jetson:

```bash
source .venv/bin/activate
bash build_engines.sh fp32 object classify segment
# One pair for each task:
bash object_cpu.sh --source data/test.mp4 --frames 300
bash object_gpu.sh --source data/test.mp4 --frames 300
bash classify_cpu.sh --source data/test.mp4 --frames 300
bash classify_gpu.sh --source data/test.mp4 --frames 300
bash segment_cpu.sh --source data/test.mp4 --frames 300
bash segment_gpu.sh --source data/test.mp4 --frames 300
python report.py --results results
# Full repeated suite (can be lengthy on CPU):
bash run_all.sh data/test.mp4 600 3 results_all_final
```

Inputs: YuNet 640×640 BGR [0,255]; YOLO 640×640 RGB letterboxed [0,1]; ResNet18 224×224 RGB ImageNet-normalized center crop; segmentation 320×320 RGB normalized. Input is common between CPU and GPU within each model. Models differ in computational workload; do not rank their accuracy against each other or claim their cross-model timing difference is GPU acceleration. A TensorRT unsupported operator or insufficient memory is an explicit unsupported optional comparison, not a reason to substitute a different model silently.

Optional FP16 test, reported separately from controlled FP32:

```bash
bash build_engines.sh fp16 face
bash face_gpu.sh --source data/test.mp4 --frames 300 --precision fp16 --run 1
python report.py --results results
```

TensorRT FP16 mode permits mixed precision; the comparison with CPU FP32 measures both backend and precision changes, not a controlled processor-only comparison.

## 7. Metrics and interpretation

Each run writes a `summary.json`, `frames.csv`, `hardware.csv`, `tegrastats.log`, `first_raw.npz`, and `first_annotated.jpg`. The repeated-run script writes `environment.txt`; report creates `comparison.csv`, `summary_comparison.csv` (medians of paired runs), and `output_agreement.csv` (first-frame raw tensor parity diagnostic).

| Metric | CPU FP32 | GPU FP32 |
|---|---|---|
| Inference mean / P95 (ms) | Measure | Measure |
| Total elapsed (s) | Measure | Measure |
| End-to-end throughput (FPS) | Measure | Measure |
| Mean system CPU activity (%) | Measure | Measure |
| Mean system GPU activity (%) | Measure | Measure |
| Peak system RAM (MB) | Measure | Measure |
| Output agreement | Compare | Compare |

Inference speedup = CPU mean completed inference latency / GPU mean completed inference latency. Throughput speedup = GPU FPS / CPU FPS. FPS is processed frames divided by wall-clock seconds including capture/decode, preprocessing, inference, postprocessing and rendering to memory; it excludes model loading, warmup, GUI, final logging. It measures throughput, not the reciprocal of individual frame latency in overlap mode. Queue wait and per-frame end-to-end latency are also logged. CPU process usage is on a one-core scale and can exceed 100%; tegrastats CPU utilization is an average of reported online cores and GPU utilization is system-wide sampled GR3D activity, not process attribution. RAM is system-wide shared physical memory, not dedicated VRAM. Missing samples are blank, not zero. Use longer runs if hardware samples are missing or sparse. GPU temperature is captured when available. Power mode and environment must be checked manually across runs; report pairs by file/model hashes and benchmark options, not automatic verification of all hardware conditions.

Correctness: the CUDA operation compares every output pixel. The vision report compares the same first-frame raw model outputs using tolerances; this is a diagnostic, not a validation of every frame or ground-truth accuracy. Before presenting, inspect both saved annotated images, compare class IDs, number of detections and bounding boxes, and visually check multiple frames throughout the common clip. If thresholds cause disagreement, record it and investigate; do not present an unverified equivalence claim. If a model has no detections in the first frame, choose a better common clip. The benchmark does not invent or preload performance values.

## 8. Workshop delivery and JW2 handoff

| Time | Show | Key takeaway |
|---|---|---|
| 0–5 min | CPU/GPU architecture and objectives | ARM CPU, CUDA GPU, shared memory and synchronization |
| 5–10 min | CUDA inversion small and large | Threads/blocks; correct output; copies versus kernels |
| 10–15 min | OpenCV CUDA, PyTorch/TensorFlow, TensorRT | Explicit kernels vs accelerated library APIs |
| 15–20 min | YuNet live CPU and GPU previews | Acquisition, preprocessing, inference, postprocessing |
| 20–25 min | Measured latency, FPS, utilization and correctness | Bottleneck and why speedup differs |

JW2 takes the same app, source video, ONNX weights, engine, environment manifest, and baseline results. Provide these files in the shared repository or securely transfer them; keep private video out of a public repository. A short example capture command for JW2 (adapt to installed Nsight options; no need for JW1 to deliver the full profile):

```bash
source .venv/bin/activate
nsys --version
nsys profile --trace=cuda,nvtx,osrt -o jw2_face_gpu python benchmark.py --task face --backend gpu --source data/test.mp4 --frames 60 --warmup 10 --out results_profile --run trace
```

The existing code does not emit explicit NVTX ranges; JW2 can add them and use Nsight Systems to inspect the CUDA timeline. Do not use profiled timing as the final performance comparison. The AI-assisted modification and trace analysis belong to JW2, with the overlap implementation available as a candidate experiment. Rehearse on the actual board; prepare saved result CSVs, screenshots and a local video as fallback. Slides, repository publication, local weights, recording and hardware measurements must still be completed by the group; this package supplies the implementation and README, not those measured deliverables.

## 9. References and verification status

- Course: CS477 Jetson Warriors Workshop II Guide, pp. 1–4 (provided).
- [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) and [published fixed model checksum](https://huggingface.co/opencv/face_detection_yunet/blob/main/face_detection_yunet_2023mar.onnx).
- [NVIDIA TensorRT 10 Python API](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/python-api-docs.html).
- [Jetson Inference, guide's preferred candidate](https://github.com/dusty-nv/jetson-inference).
- [CUDA Samples](https://github.com/NVIDIA/cuda-samples).
- [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/) and [Torchvision models](https://pytorch.org/vision/stable/models.html).

Host-side Python syntax and shell syntax checked; three synthetic smoke tests passed (preprocessing/decoding/rendering, tegrastats parsing, serial/overlap and report generation using mocked inference). No Jetson hardware, actual model inference, CUDA compilation, or engine build was available in this environment. All actual latency/FPS/load, compatibility and output correctness remain to be verified on the physical board. No claim of measured acceleration is made.

## Appendix — complete source code

All scripts are embedded below so this README can be used independently of the ZIP. Save each block under its indicated filename. The ZIP contains these same files ready to extract.

### `setup_jetson.sh`

```bash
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
```

### `fetch_face.py`

```python
"""Only the primary YuNet weights; no PyTorch or Ultralytics required."""
import hashlib
from pathlib import Path
from urllib.request import urlretrieve
ROOT=Path(__file__).resolve().parent
p=ROOT/'models'/'face.onnx';p.parent.mkdir(exist_ok=True)
url='https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx'
expected='8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'
# Validate content against the published Git LFS object ID; fail closed.
tmp=p.with_suffix('.download');urlretrieve(url,tmp)
if hashlib.sha256(tmp.read_bytes()).hexdigest()!=expected:
    tmp.unlink(missing_ok=True);raise SystemExit('YuNet SHA-256 differs; verify upstream before using')
tmp.replace(p);print(p,expected)
```

### `export_models.py`

```python
"""Run on a PC with the export dependencies; copy models/ to Jetson."""
from pathlib import Path
import json
import shutil
import urllib.request
import subprocess
import sys
import torch
import onnx
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.models.segmentation import (deeplabv3_mobilenet_v3_large,
    DeepLabV3_MobileNet_V3_Large_Weights)
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models'
MODELS.mkdir(exist_ok=True)

class Segmentation(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
    def forward(self, x):
        return self.model(x)['out']

def export(model, name, size):
    model.eval()
    with torch.no_grad():
        torch.onnx.export(model, torch.zeros(1, 3, size, size),
            str(MODELS / f'{name}.onnx'), input_names=['images'],
            output_names=['output'], opset_version=17, dynamic_axes=None)

def labels(name, values):
    (MODELS / f'{name}.json').write_text(json.dumps(list(values), indent=2))

def main():
    subprocess.run([sys.executable, str(ROOT / 'fetch_face.py')], check=True)
    detector = YOLO('yolov8n.pt')
    path = detector.export(format='onnx', imgsz=640, batch=1, dynamic=False,
                           simplify=False, opset=17, device='cpu', half=False)
    shutil.copy2(path, MODELS / 'object.onnx')
    labels('object', [detector.names[i] for i in range(len(detector.names))])
    w = ResNet18_Weights.IMAGENET1K_V1
    export(resnet18(weights=w), 'classify', 224)
    labels('classify', w.meta['categories'])
    w = DeepLabV3_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1
    export(Segmentation(deeplabv3_mobilenet_v3_large(weights=w)), 'segment', 320)
    labels('segment', w.meta['categories'])
    for path in sorted(MODELS.glob('*.onnx')):
        model = onnx.load(str(path)); onnx.checker.check_model(model)
        print(path, [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in model.graph.input])

if __name__ == '__main__':
    main()
```

### `build_engines.sh`

```bash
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
```

### `backends.py`

```python
"""CPU ONNX Runtime and GPU TensorRT 10.x; no PyCUDA or PyTorch on Jetson."""
import ctypes as C
import ctypes.util
from pathlib import Path
import numpy as np

class CPU:
    def __init__(self, path, threads):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(path), sess_options=opts,
                                            providers=['CPUExecutionProvider'])
        assert self.session.get_providers() == ['CPUExecutionProvider']
        self.input = self.session.get_inputs()[0].name
        self.names = [x.name for x in self.session.get_outputs()]
    def run(self, x):
        return dict(zip(self.names, self.session.run(self.names, {self.input: x})))
    def close(self):
        self.session = None

class GPU:
    def __init__(self, path):
        import tensorrt as trt
        self.buffers = {}
        self.stream = C.c_void_p()
        self.cu = None
        try:
            lib = ctypes.util.find_library('cudart') or 'libcudart.so.12'
            try:
                self.cu = C.CDLL(lib)
            except OSError:
                self.cu = C.CDLL('/usr/local/cuda/lib64/libcudart.so.12')
            signatures = {
                'cudaSetDevice': [C.c_int], 'cudaMalloc': [C.POINTER(C.c_void_p), C.c_size_t],
                'cudaFree': [C.c_void_p], 'cudaStreamCreate': [C.POINTER(C.c_void_p)],
                'cudaStreamDestroy': [C.c_void_p], 'cudaStreamSynchronize': [C.c_void_p],
                'cudaMemcpy': [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int],
            }
            for name, args in signatures.items():
                f = getattr(self.cu, name); f.argtypes = args; f.restype = C.c_int
            self.cu.cudaGetErrorString.argtypes = [C.c_int]
            self.cu.cudaGetErrorString.restype = C.c_char_p
            self.call('cudaSetDevice', 0)
            self.logger = trt.Logger(trt.Logger.WARNING)
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
            if self.engine is None: raise RuntimeError('TensorRT engine failed to deserialize')
            self.context = self.engine.create_execution_context()
            if self.context is None: raise RuntimeError('TensorRT context creation failed')
            self.call('cudaStreamCreate', C.byref(self.stream))
            inputs = []
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                shape = tuple(self.context.get_tensor_shape(name))
                if any(d <= 0 for d in shape):
                    raise ValueError(f'{name}: expected fixed dimensions, got {shape}')
                if self.engine.get_tensor_location(name) != trt.TensorLocation.DEVICE:
                    raise ValueError(f'{name}: expected device tensor')
                host = np.empty(shape, dtype=trt.nptype(self.engine.get_tensor_dtype(name)))
                ptr = C.c_void_p()
                self.call('cudaMalloc', C.byref(ptr), host.nbytes)
                self.buffers[name] = (host, ptr)
                if not self.context.set_tensor_address(name, ptr.value):
                    raise RuntimeError(f'Cannot bind {name}')
                if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                    inputs.append(name)
            if len(inputs) != 1: raise ValueError('Expected exactly one input')
            self.input = inputs[0]
        except BaseException:
            self.close()
            raise
    def call(self, name, *args):
        status = getattr(self.cu, name)(*args)
        if status:
            raise RuntimeError(f'{name}: {self.cu.cudaGetErrorString(status).decode()}')
    def run(self, x):
        host, ptr = self.buffers[self.input]
        if host.shape != x.shape: raise ValueError((host.shape, x.shape))
        x = np.ascontiguousarray(x, dtype=host.dtype)
        # Blocking copy plus stream synchronization: measured time includes all transfers.
        self.call('cudaMemcpy', ptr, x.ctypes.data, x.nbytes, 1)
        if not self.context.execute_async_v3(stream_handle=self.stream.value):
            raise RuntimeError('GPU execution failed')
        self.call('cudaStreamSynchronize', self.stream)
        out = {}
        for name, (host, ptr) in self.buffers.items():
            if name != self.input:
                self.call('cudaMemcpy', host.ctypes.data, ptr, host.nbytes, 2)
                out[name] = host
        return out  # Buffers reused; consume immediately or make copies.
    def close(self):
        if self.cu is None: return
        if self.stream.value: self.cu.cudaStreamSynchronize(self.stream)
        self.context = None
        for host, ptr in self.buffers.values(): self.cu.cudaFree(ptr)
        self.buffers.clear()
        if self.stream.value:
            self.cu.cudaStreamDestroy(self.stream); self.stream = C.c_void_p()
        self.engine = None
        self.runtime = None
```

### `vision.py`

```python
"""Identical preprocessing, decoding, NMS and visualization for both backends."""
import json
from pathlib import Path
import cv2
import numpy as np

SIZES = {'face': 640, 'object': 640, 'classify': 224, 'segment': 320}
MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)

def load_labels(task, root):
    if task == 'face': return ['face']
    return json.loads((Path(root) / 'models' / f'{task}.json').read_text())

def prepare(task, frame):
    h, w = frame.shape[:2]; s = SIZES[task]
    meta = {'w': w, 'h': h}
    if task == 'object':
        r = min(s / w, s / h)
        nw, nh = round(w*r), round(h*r)
        pad_x, pad_y = (s-nw)//2, (s-nh)//2
        image = np.full((s,s,3), 114, np.uint8)
        image[pad_y:pad_y+nh,pad_x:pad_x+nw] = cv2.resize(frame, (nw,nh))
        meta.update(sx=nw/w, sy=nh/h, px=pad_x, py=pad_y)
    elif task == 'classify':
        r = 256/min(h,w)
        image = cv2.resize(frame, (round(w*r),round(h*r)))
        nh,nw = image.shape[:2]; y,x=(nh-s)//2,(nw-s)//2
        image = image[y:y+s,x:x+s]
    else:
        image = cv2.resize(frame, (s,s))
        meta.update(sx=s/w, sy=s/h, px=0, py=0)
    if task == 'face':
        image = image.astype(np.float32)  # YuNet BGR [0,255]
    else:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)/255.0
        if task in ('classify','segment'): image = (image-MEAN)/STD
    return np.ascontiguousarray(image.transpose(2,0,1)[None], dtype=np.float32), meta

def detection_result(boxes, scores, ids, meta, conf, iou=.45):
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1,4)
    scores = np.asarray(scores).reshape(-1); ids = np.asarray(ids).reshape(-1)
    if not len(boxes): return []
    # xyxy model coordinates -> original frame, then clip.
    boxes[:,[0,2]] = (boxes[:,[0,2]]-meta['px'])/meta['sx']
    boxes[:,[1,3]] = (boxes[:,[1,3]]-meta['py'])/meta['sy']
    boxes[:,[0,2]] = np.clip(boxes[:,[0,2]],0,meta['w']-1)
    boxes[:,[1,3]] = np.clip(boxes[:,[1,3]],0,meta['h']-1)
    valid = np.isfinite(boxes).all(axis=1)&np.isfinite(scores)&(scores>=conf)&(boxes[:,2]>boxes[:,0])&(boxes[:,3]>boxes[:,1])
    boxes,scores,ids = boxes[valid],scores[valid],ids[valid]
    results=[]
    for cls in np.unique(ids):
        ix=np.flatnonzero(ids==cls)
        xywh=boxes[ix].copy(); xywh[:,2:]-=xywh[:,:2]
        kept=cv2.dnn.NMSBoxes(xywh.tolist(),scores[ix].tolist(),conf,iou)
        for j in np.asarray(kept,dtype=int).reshape(-1):
            i=ix[j]; results.append((int(cls),float(scores[i]),boxes[i].tolist()))
    return sorted(results,key=lambda r:r[1],reverse=True)[:300]

def decode(task, outputs, meta, nlabels):
    if task == 'face':
        boxes=[]; scores=[]; s=SIZES[task]
        for stride in (8,16,32):
            cl=np.clip(outputs[f'cls_{stride}'].reshape(-1),0,1)
            ob=np.clip(outputs[f'obj_{stride}'].reshape(-1),0,1)
            score=np.sqrt(cl*ob); b=outputs[f'bbox_{stride}'].reshape(-1,4)
            indices=np.flatnonzero(score>=.6); b=b[indices]
            cx=(indices%(s//stride)+b[:,0])*stride
            cy=(indices//(s//stride)+b[:,1])*stride
            wh=np.exp(np.clip(b[:,2:4],-20,20))*stride
            boxes.extend(np.column_stack((cx-wh[:,0]/2,cy-wh[:,1]/2,cx+wh[:,0]/2,cy+wh[:,1]/2)))
            scores.extend(score[indices])
        return detection_result(boxes,scores,np.zeros(len(scores),int),meta,.6,.3)
    raw=next(iter(outputs.values()))
    if task == 'object':
        a=raw[0].T  # YOLOv8 raw (1, 4+classes, anchors), no objectness channel
        if a.ndim!=2 or a.shape[1]!=4+nlabels: raise ValueError(f'Unexpected YOLO shape {raw.shape}')
        ids=a[:,4:].argmax(1); scores=a[:,4:].max(1); xywh=a[:,:4]
        boxes=np.column_stack((xywh[:,:2]-xywh[:,2:]/2,xywh[:,:2]+xywh[:,2:]/2))
        return detection_result(boxes,scores,ids,meta,.25,.45)
    if task == 'classify':
        a=raw.reshape(-1).astype(np.float64); p=np.exp(a-a.max()); p/=p.sum()
        if len(p)!=nlabels: raise ValueError('Classification output/label mismatch')
        return [(int(i),float(p[i])) for i in np.argsort(p)[-5:][::-1]]
    if raw.ndim!=4 or raw.shape[1]!=nlabels: raise ValueError('Segmentation output/label mismatch')
    return cv2.resize(raw[0].argmax(axis=0).astype(np.uint8),(meta['w'],meta['h']),interpolation=cv2.INTER_NEAREST)

def render(task, frame, result, labels):
    image=frame.copy()
    if task in ('face','object'):
        for cls,score,box in result:
            x1,y1,x2,y2=map(int,box)
            cv2.rectangle(image,(x1,y1),(x2,y2),(0,255,0),2)
            cv2.putText(image,f'{labels[cls]} {score:.2f}',(x1,max(y1-5,18)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1)
    elif task=='classify':
        for i,(cls,score) in enumerate(result):
            text=f'{labels[cls]}: {score:.2f}'
            cv2.putText(image,text,(8,22+22*i),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1)
    else:
        palette=np.random.default_rng(42).integers(40,256,(len(labels),3),dtype=np.uint8)
        mask=result!=0; overlay=palette[result]
        image[mask]=cv2.addWeighted(image,.55,overlay,.45,0)[mask]
        names=', '.join(labels[i] for i in np.unique(result) if i)
        cv2.putText(image,names[:70],(8,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
    return image
```

### `benchmark.py`

```python
"""Reproducible video benchmark; serial or one-frame CPU prefetch pipeline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import cv2
import numpy as np
from backends import CPU, GPU
from vision import prepare, decode, render, load_labels

ROOT = Path(__file__).resolve().parent

def stats(values):
    return {k: round(float(v), 4) for k,v in zip(('mean','p50','p95'),
            (np.mean(values),np.percentile(values,50),np.percentile(values,95)))}

def read_tegrastats(path):
    rows=[]
    for line in Path(path).read_text().splitlines():
        c=re.search(r'CPU\s*\[([^]]+)\]',line)
        g=re.search(r'GR3D(?:_FREQ)?\s+(\d+)%',line)
        m=re.search(r'RAM\s+(\d+)/(\d+)MB',line)
        t=re.search(r'\b(?:gpu|GPU)@([\d.]+)C',line)
        cpu=[float(x) for x in re.findall(r'(\d+)%',c.group(1))] if c else []
        rows.append({'cpu_pct':float(np.mean(cpu)) if cpu else None,
                     'gpu_pct':int(g.group(1)) if g else None,
                     'ram_mb':int(m.group(1)) if m else None,
                     'gpu_temp_c':float(t.group(1)) if t else None})
    out={'samples':len(rows)}
    for key in ('cpu_pct','gpu_pct','ram_mb','gpu_temp_c'):
        v=[r[key] for r in rows if r[key] is not None]
        out[key+'_mean']=round(float(np.mean(v)),3) if v else None
        out[key+'_peak']=max(v) if v else None
        out[key+'_samples']=len(v)
    return out, rows

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--task',required=True,choices=['face','object','classify','segment'])
    p.add_argument('--backend',required=True,choices=['cpu','gpu'])
    p.add_argument('--source',required=True,type=Path,help='Recorded video file, not camera index')
    p.add_argument('--frames',type=int,default=600)
    p.add_argument('--warmup',type=int,default=30)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--pipeline',choices=['serial','overlap'],default='serial')
    p.add_argument('--precision',choices=['fp32','fp16'],default='fp32')
    p.add_argument('--run',default='1')
    p.add_argument('--interval',type=int,default=200,help='tegrastats interval ms')
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--no-tegrastats',action='store_true',help='Host-only functional test; no hardware measurements')
    a=p.parse_args()
    if min(a.frames,a.threads,a.interval)<=0 or a.warmup<0: p.error('Invalid frame/thread/warmup/interval count')
    if a.backend=='cpu' and a.precision!='fp32': p.error('CPU baseline is FP32')
    if not a.source.is_file(): p.error('Source must be a recorded local video')
    cv2.setNumThreads(1)
    folder=a.out/f'{a.task}_{a.backend}_{a.precision}_{a.pipeline}_r{a.run}'
    folder.mkdir(parents=True,exist_ok=False)
    model=ROOT/'models'/f'{a.task}.onnx'
    engine=ROOT/'engines'/f'{a.task}_{a.precision}.engine'
    labels=load_labels(a.task,ROOT)
    source_hash=sha256(a.source); model_hash=sha256(model)
    runner=CPU(model,a.threads) if a.backend=='cpu' else GPU(engine)
    cap=cv2.VideoCapture(str(a.source))
    proc=None; pool=None
    try:
        if not cap.isOpened(): raise RuntimeError('Cannot open video')
        ok,frame=cap.read()
        if not ok: raise RuntimeError('Cannot decode first frame')
        x,meta=prepare(a.task,frame)
        for _ in range(a.warmup):
            r=decode(a.task,runner.run(x),meta,len(labels)); render(a.task,frame,r,labels)
        cap.release(); cap=cv2.VideoCapture(str(a.source))
        if not cap.isOpened(): raise RuntimeError('Cannot reopen video')
        # All timed work, including decoding and annotation, is identical across backends.
        def get_frame():
            t=time.perf_counter(); ok,f=cap.read(); t1=time.perf_counter()
            if not ok: raise RuntimeError('Video ended: use longer clip or fewer --frames')
            x,m=prepare(a.task,f); t2=time.perf_counter()
            return f,x,m,t,(t1-t)*1000,(t2-t1)*1000
        if a.pipeline=='overlap': pool=ThreadPoolExecutor(max_workers=1)
        rows=[]; first_raw=None; first_image=None
        log=folder/'tegrastats.log'
        with log.open('w') as f:
            if not a.no_tegrastats:
                proc=subprocess.Popen(['tegrastats','--interval',str(a.interval)],stdout=f,stderr=subprocess.STDOUT)
            cpu0=time.process_time(); start=time.perf_counter()
            try:
                future=pool.submit(get_frame) if pool else None
                for i in range(a.frames):
                    frame,x,meta,created,read_ms,pre_ms=future.result() if pool else get_frame()
                    # While current frame runs on CPU or GPU, decode/prepare next frame.
                    if pool and i+1<a.frames: future=pool.submit(get_frame)
                    t0=time.perf_counter(); outputs=runner.run(x); t1=time.perf_counter()
                    result=decode(a.task,outputs,meta,len(labels)); image=render(a.task,frame,result,labels); t2=time.perf_counter()
                    rows.append({'frame':i+1,'capture_ms':read_ms,'preprocess_ms':pre_ms,
                                 'queue_wait_ms':max(0,(t0-created)*1000-read_ms-pre_ms),
                                 'inference_ms':(t1-t0)*1000,'postprocess_render_ms':(t2-t1)*1000,
                                 'end_to_end_ms':(t2-created)*1000})
                    if i==0:
                        first_raw={k:v.copy() for k,v in outputs.items()}; first_image=image.copy()
                elapsed=time.perf_counter()-start; cpu_seconds=time.process_time()-cpu0
            finally:
                if proc:
                    proc.terminate()
                    try: proc.wait(timeout=3)
                    except subprocess.TimeoutExpired: proc.kill(); proc.wait()
                    proc=None
        hardware, samples=read_tegrastats(log)
        if not a.no_tegrastats and (not hardware['cpu_pct_samples'] or not hardware['gpu_pct_samples']):
            print('WARNING: missing CPU/GPU samples; inspect tegrastats.log and run a longer test.')
        with (folder/'frames.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        with (folder/'hardware.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['cpu_pct','gpu_pct','ram_mb','gpu_temp_c']); w.writeheader(); w.writerows(samples)
        np.savez_compressed(folder/'first_raw.npz',**first_raw)
        if not cv2.imwrite(str(folder/'first_annotated.jpg'),first_image): raise RuntimeError('Image write failed')
        result={'task':a.task,'backend':a.backend,'precision':a.precision,'pipeline':a.pipeline,
                'run':a.run,'source_sha256':source_hash,'model_sha256':model_hash,
                'engine_sha256':sha256(engine) if a.backend=='gpu' else None,
                'frames':a.frames,'warmup':a.warmup,'cpu_threads':a.threads,
                'elapsed_s':round(elapsed,5),'fps':round(a.frames/elapsed,4),
                'process_cpu_pct_one_core_scale':round(100*cpu_seconds/elapsed,3),
                'online_cpu_count':os.cpu_count(),'tegrastats_interval_ms':a.interval,
                'hardware':hardware,'stages':{k:stats([r[k] for r in rows]) for k in rows[0] if k!='frame'}}
        (folder/'summary.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result,indent=2))
    finally:
        if pool: pool.shutdown(wait=True,cancel_futures=True)
        if proc: proc.terminate(); proc.wait()
        cap.release(); runner.close()

if __name__=='__main__': main()
```

### `live_demo.py`

```python
"""Interactive preview only; use benchmark.py for controlled timing."""
import argparse
from pathlib import Path
import time
import cv2
from backends import CPU, GPU
from vision import prepare, decode, render, load_labels
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--task',choices=['face','object','classify','segment'],default='face')
    p.add_argument('--backend',choices=['cpu','gpu'],required=True)
    p.add_argument('--source',default='0');p.add_argument('--threads',type=int,default=4)
    p.add_argument('--frames',type=int,default=0,help='0: run until EOF or q')
    a=p.parse_args();cv2.setNumThreads(1)
    source=int(a.source) if a.source.isdecimal() else a.source
    cap=cv2.VideoCapture(source)
    runner=None
    try:
        if not cap.isOpened(): raise RuntimeError('Cannot open source')
        runner=CPU(ROOT/'models'/f'{a.task}.onnx',a.threads) if a.backend=='cpu' else GPU(ROOT/'engines'/f'{a.task}_fp32.engine')
        labels=load_labels(a.task,ROOT);i=0;fps=None
        while not a.frames or i<a.frames:
            start=time.perf_counter();ok,frame=cap.read()
            if not ok: break
            x,meta=prepare(a.task,frame);t=time.perf_counter();out=runner.run(x);infer=(time.perf_counter()-t)*1000
            image=render(a.task,frame,decode(a.task,out,meta,len(labels)),labels)
            instant=1/max(time.perf_counter()-start,1e-9);fps=instant if fps is None else .9*fps+.1*instant
            cv2.putText(image,f'{a.backend.upper()} | {infer:.1f} ms | {fps:.1f} FPS (no display)',(8,image.shape[0]-12),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,255),2)
            cv2.imshow('JW1 live preview - q to quit',image);i+=1
            if cv2.waitKey(1)&255==ord('q'):break
    finally:
        cap.release();cv2.destroyAllWindows()
        if runner: runner.close()
if __name__=='__main__':main()
```

### `cuda_demo.cu`

```cpp
// Explicit CUDA example: identical CPU/GPU 8-bit image inversion.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>
#include <algorithm>
#define CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){std::cerr<<#x<<": "<<cudaGetErrorString(e)<<'\n'; std::exit(1);} } while(0)
__global__ void invert(const uint8_t* in,uint8_t* out,size_t n){
    size_t i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) out[i]=255-in[i];
}
using clock_timing=std::chrono::steady_clock;
double ms(clock_timing::time_point t){return std::chrono::duration<double,std::milli>(clock_timing::now()-t).count();}
void save(const char* file,const std::vector<uint8_t>& v,int w,int h){
    std::ofstream f(file,std::ios::binary); f<<"P5\n"<<w<<" "<<h<<"\n255\n";
    f.write(reinterpret_cast<const char*>(v.data()),v.size());
    if(!f) std::exit(2);
}
int main(int argc,char**argv){
    int w=argc>1?std::atoi(argv[1]):1920,h=argc>2?std::atoi(argv[2]):1080,reps=argc>3?std::atoi(argv[3]):500;
    if(w<=0||h<=0||w>8192||h>8192||reps<=0) return 2;
    size_t n=size_t(w)*h; std::vector<uint8_t> in(n),cpu(n),gpu(n);
    for(size_t i=0;i<n;i++) in[i]=uint8_t((i%w+i/w)%256);
    uint8_t *di,*dout; CHECK(cudaMalloc(&di,n)); CHECK(cudaMalloc(&dout,n));
    cudaEvent_t a,b; CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    auto gpu_once=[&](){CHECK(cudaMemcpy(di,in.data(),n,cudaMemcpyHostToDevice));
        invert<<<(n+255)/256,256>>>(di,dout,n); CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize()); CHECK(cudaMemcpy(gpu.data(),dout,n,cudaMemcpyDeviceToHost));};
    auto cpu_once=[&](){for(size_t i=0;i<n;i++) cpu[i]=255-in[i];};
    for(int i=0;i<10;i++){cpu_once();gpu_once();}
    double cpu_ms=0,gpu_ms=0,kernel_ms=0; volatile unsigned sink=0;
    for(int i=0;i<reps;i++){
        in[i%n]=uint8_t(i); auto t=clock_timing::now();cpu_once();cpu_ms+=ms(t);sink+=cpu[i%n];
    }
    // Restore identical per-iteration input evolution for GPU.
    for(size_t i=0;i<n;i++) in[i]=uint8_t((i%w+i/w)%256);
    for(int i=0;i<reps;i++){
        in[i%n]=uint8_t(i);auto t=clock_timing::now();gpu_once();gpu_ms+=ms(t);sink+=gpu[i%n];
    }
    // Separate device-only timing, excludes copies and host overhead.
    for(int i=0;i<reps;i++){
        CHECK(cudaEventRecord(a));invert<<<(n+255)/256,256>>>(di,dout,n);CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(b));CHECK(cudaEventSynchronize(b));float elapsed;CHECK(cudaEventElapsedTime(&elapsed,a,b));kernel_ms+=elapsed;
    }
    bool ok=cpu==gpu;
    save("cuda_input.pgm",in,w,h);save("cuda_cpu.pgm",cpu,w,h);save("cuda_gpu.pgm",gpu,w,h);
    std::cout<<"resolution="<<w<<"x"<<h<<" repetitions="<<reps<<"\nCPU single-thread mean ms="<<cpu_ms/reps
        <<"\nGPU completed operation (copies included) mean ms="<<gpu_ms/reps<<"\nGPU kernel-only mean ms="<<kernel_ms/reps
        <<"\nEnd-to-end speedup="<<cpu_ms/gpu_ms<<"x\nExact pixel agreement="<<(ok?"PASS":"FAIL")<<"\n";
    CHECK(cudaEventDestroy(a));CHECK(cudaEventDestroy(b));CHECK(cudaFree(di));CHECK(cudaFree(dout));return ok?0:1;
}
```

### `face_cpu.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec .venv/bin/python benchmark.py --task face --backend cpu "$@"
```

### `face_gpu.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec .venv/bin/python benchmark.py --task face --backend gpu "$@"
```

### `object_cpu.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec .venv/bin/python benchmark.py --task object --backend cpu "$@"
```

### `object_gpu.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec .venv/bin/python benchmark.py --task object --backend gpu "$@"
```

### `classify_cpu.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec .venv/bin/python benchmark.py --task classify --backend cpu "$@"
```

### `classify_gpu.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec .venv/bin/python benchmark.py --task classify --backend gpu "$@"
```

### `segment_cpu.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec .venv/bin/python benchmark.py --task segment --backend cpu "$@"
```

### `segment_gpu.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec .venv/bin/python benchmark.py --task segment --backend gpu "$@"
```

### `run_all.sh`

```bash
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
```

### `report.py`

```python
"""Compare measured runs, export CSV, and check first-frame numerical agreement."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import numpy as np

def med(values):
    values=[v for v in values if v is not None]
    return round(median(values),3) if values else None

def main():
    p=argparse.ArgumentParser(); p.add_argument('--results',type=Path,default=Path('results')); a=p.parse_args()
    pairs={}
    for path in sorted(a.results.glob('*/summary.json')):
        d=json.loads(path.read_text())
        key=tuple(d[k] for k in ('task','pipeline','run','source_sha256','model_sha256','frames','warmup','cpu_threads','tegrastats_interval_ms'))
        group=pairs.setdefault(key,{})
        backend=(d['backend'],d['precision'])
        if backend in group: raise ValueError(f'Duplicate result: {path}')
        group[backend]=(d,path.parent)
    rows=[]; parity=[]
    for key, group in pairs.items():
        if ('cpu','fp32') not in group: continue
        c,cp=group[('cpu','fp32')]
        for precision in ('fp32','fp16'):
            if ('gpu',precision) not in group: continue
            g,gp=group[('gpu',precision)]
            r={'task':key[0],'pipeline':key[1],'run':key[2],'gpu_precision':precision,
               'source_sha256':key[3],'model_sha256':key[4],'frames':key[5],
               'warmup':key[6],'cpu_threads':key[7],'tegrastats_interval_ms':key[8]}
            for label,d in [('cpu',c),('gpu',g)]:
                for k in ('fps','elapsed_s','process_cpu_pct_one_core_scale'): r[f'{label}_{k}']=d[k]
                for k in ('inference_ms','end_to_end_ms','capture_ms','preprocess_ms','queue_wait_ms','postprocess_render_ms'):
                    for s in ('mean','p50','p95'): r[f'{label}_{k}_{s}']=d['stages'][k][s]
                for k in ('cpu_pct_mean','gpu_pct_mean','ram_mb_peak','gpu_temp_c_mean','samples'): r[f'{label}_system_{k}']=d['hardware'][k]
            r['fps_speedup']=g['fps']/c['fps']
            r['inference_speedup']=c['stages']['inference_ms']['mean']/g['stages']['inference_ms']['mean']
            rows.append(r)
            with np.load(cp/'first_raw.npz') as x,np.load(gp/'first_raw.npz') as y:
                if set(x.files)!=set(y.files): raise ValueError(f'Output names differ: {cp} {gp}')
                for name in x.files:
                    u,v=x[name].astype(float),y[name].astype(float)
                    if u.shape!=v.shape: raise ValueError(f'Shape mismatch: {name}')
                    diff=np.abs(u-v)
                    parity.append({'task':key[0],'pipeline':key[1],'run':key[2],'gpu_precision':precision,
                                   'tensor':name,'mean_abs_error':float(diff.mean()),'max_abs_error':float(diff.max()),
                                   'allclose_diagnostic':bool(np.allclose(u,v,rtol=.01 if precision=='fp16' else .001,atol=.01 if precision=='fp16' else .001))})
    if not rows: raise SystemExit('No matching CPU/GPU runs found.')
    def save(name,data):
        with (a.results/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    save('comparison.csv',rows); save('output_agreement.csv',parity)
    aggregated=[]
    settings=('task','pipeline','gpu_precision','source_sha256','model_sha256','frames','warmup','cpu_threads','tegrastats_interval_ms')
    for k in sorted({tuple(r[s] for s in settings) for r in rows}):
        matching=[r for r in rows if tuple(r[s] for s in settings)==k]
        r=dict(zip(settings,k)); r['repeat_count']=len(matching)
        for name in rows[0]:
            if name not in (*settings,'run'): r[name]=med([v[name] for v in matching])
        aggregated.append(r)
        print(f"{k[0]:9s} {k[1]:7s} {k[2]} | CPU {r['cpu_fps']:.2f} FPS | GPU {r['gpu_fps']:.2f} FPS | {r['fps_speedup']:.2f}x throughput | {r['inference_speedup']:.2f}x inference")
    save('summary_comparison.csv',aggregated)

if __name__=='__main__': main()
```

### `test_benchmark.py`

```python
"""Host-side smoke tests; not evidence of real model inference or Jetson performance."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np
import benchmark
import report
from vision import prepare, decode, render

class Tests(unittest.TestCase):
    def test_preprocessing_and_decode(self):
        image=np.full((480,640,3),120,np.uint8)
        for task,size in [('face',640),('object',640),('classify',224),('segment',320)]:
            x,m=prepare(task,image); self.assertEqual(x.shape,(1,3,size,size)); self.assertEqual(x.dtype,np.float32)
            if task=='face':
                out={}
                for s in (8,16,32):
                    n=(640//s)**2
                    for prefix,ch in [('cls',1),('obj',1),('bbox',4)]: out[f'{prefix}_{s}']=np.zeros((1,n,ch),np.float32)
                out['cls_8'][0,810]=.9; out['obj_8'][0,810]=.9
                out['bbox_8'][0,810]=[.5,.5,2,2]
                labels=['face']; expected=1
            elif task=='object':
                a=np.zeros((1,6,3),np.float32); a[0,:4,0]=[320,320,80,100]; a[0,4,0]=.9
                a[0,:4,1]=[320,320,80,100]; a[0,4,1]=.8
                a[0,:4,2]=[320,320,80,100]; a[0,5,2]=.85
                out={'output':a}; labels=['a','b']; expected=2  # class-aware NMS
            elif task=='classify':
                out={'output':np.arange(8,dtype=np.float32)[None]}; labels=list('abcdefgh'); expected=5
            else:
                a=np.zeros((1,2,320,320),np.float32); a[:,1,:,160:]=2
                out={'output':a}; labels=['background','person']; expected=480
            result=decode(task,out,m,len(labels)); self.assertEqual(len(result),expected)
            self.assertEqual(render(task,image,result,labels).shape,image.shape)
    def test_tegrastats(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'stats'; p.write_text('RAM 2100/7620MB CPU [20%@1000,40%@1000,off] GR3D_FREQ 50%@[918,918] gpu@45.5C\nRAM 2200/7620MB CPU [40%@1000,60%@1000] GR3D_FREQ 70% gpu@46C\n')
            summary,rows=benchmark.read_tegrastats(p)
            self.assertEqual(summary['cpu_pct_mean'],40); self.assertEqual(summary['gpu_pct_mean'],60); self.assertEqual(summary['ram_mb_peak'],2200); self.assertEqual(len(rows),2)
    def test_serial_overlap_and_report(self):
        class Fake:
            def __init__(self,*args): pass
            def run(self,x): return {'output':np.arange(6,dtype=np.float32)[None]}
            def close(self): pass
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'models').mkdir(); (root/'engines').mkdir()
            (root/'models/classify.onnx').write_bytes(b'fake'); (root/'engines/classify_fp32.engine').write_bytes(b'fake')
            (root/'models/classify.json').write_text(json.dumps(list('abcdef')))
            video=root/'input.avi'; writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(64,48))
            self.assertTrue(writer.isOpened())
            for i in range(8): writer.write(np.full((48,64,3),i*20,np.uint8))
            writer.release()
            with patch.object(benchmark,'ROOT',root),patch.object(benchmark,'CPU',Fake),patch.object(benchmark,'GPU',Fake),contextlib.redirect_stdout(io.StringIO()):
                for backend in ('cpu','gpu'):
                    for pipeline in ('serial','overlap'):
                        with patch('sys.argv',['benchmark.py','--source',str(video),'--task','classify','--backend',backend,'--pipeline',pipeline,'--frames','8','--warmup','1','--no-tegrastats','--out',str(root/'results')]): benchmark.main()
                with patch('sys.argv',['report.py','--results',str(root/'results')]): report.main()
            self.assertTrue((root/'results/comparison.csv').is_file())
            self.assertEqual(len((root/'results/summary_comparison.csv').read_text().splitlines()),3)
            self.assertIn('True',(root/'results/output_agreement.csv').read_text())

if __name__=='__main__': unittest.main()
```
