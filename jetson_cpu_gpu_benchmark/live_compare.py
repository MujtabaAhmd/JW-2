"""USB-camera preview: select exactly one backend with --CPU or --GPU.

Inference rate is 1000 / rolling mean inference ms, NOT camera/display FPS.
Compatible with the original JW-2 modules.
"""
import argparse
from collections import deque
from pathlib import Path
import time
import cv2
import numpy as np
from backends import CPU, GPU
from vision import prepare, decode, render, load_labels

ROOT = Path(__file__).resolve().parent
WINDOW = 'JW-2 | Live inference | Q to quit'
COLORS = {'cpu': (225, 180, 100), 'gpu': (100, 230, 155)}


def process_frame(frame, task, labels, runner, clock=time.perf_counter):
    """Time only selected backend execution, then consume its output immediately."""
    x, meta = prepare(task, frame)
    start = clock()
    outputs = runner.run(x)
    elapsed_ms = (clock() - start) * 1000
    predictions = decode(task, outputs, meta, len(labels))
    return render(task, frame, predictions, labels), elapsed_ms


def text(image, message, xy, scale=.65, color=(230, 235, 240), thick=1):
    cv2.putText(image, message, xy, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thick, cv2.LINE_AA)


def dashboard(image, history, refresh, task, panel_width, backend):
    mean_ms = float(np.mean(history))
    height = round(image.shape[0] * panel_width / image.shape[1])
    panel = np.full((height + 255, panel_width, 3), (30, 23, 16), np.uint8)
    panel[135:135 + height] = cv2.resize(image, (panel_width, height))
    title = 'CPU | ONNX Runtime' if backend == 'cpu' else 'GPU | TensorRT FP32'
    text(panel, title, (18, 32), .8, COLORS[backend], 2)
    text(panel, f'Inference: {mean_ms:.2f} ms', (18, 70), .8, thick=2)
    rate = 1000 / max(mean_ms, 1e-9)
    text(panel, f'Inference-only rate: {rate:.1f} /s*', (18, 104), .65)
    y = height + 135
    refresh_text = f'{refresh:.1f} FPS' if refresh is not None else 'measuring...'
    text(panel, f'{task.upper()} | Preview loop: {refresh_text}', (18, y + 28), .65, thick=2)
    text(panel, 'Q / Esc: quit; R: reset averages.', (18, y + 55), .5)
    text(panel, '*Rate = 1000 / mean inference ms; not camera FPS.', (18, y + 80), .47)
    note = 'GPU inference includes copies + synchronization.' if backend == 'gpu' else 'CPU inference only; GPU backend is not loaded.'
    text(panel, note, (18, y + 104), .47)
    return panel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--CPU', '--cpu', dest='backend', action='store_const', const='cpu', help='Run CPU inference only')
    mode.add_argument('--GPU', '--gpu', dest='backend', action='store_const', const='gpu', help='Run GPU inference only')
    p.add_argument('--camera', default='0', help='USB camera index or /dev/videoN')
    p.add_argument('--task', default='face', choices=['face', 'object', 'classify', 'segment'])
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=480)
    p.add_argument('--camera-fps', type=int, default=30, help='Requested camera rate; device may choose another')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--window', type=int, default=60, help='Rolling timing sample count')
    p.add_argument('--panel-width', type=int, default=640)
    p.add_argument('--mjpeg', action='store_true', help='Request MJPG if supported by the USB camera')
    a = p.parse_args()
    if min(a.width, a.height, a.camera_fps, a.threads, a.window) <= 0 or a.warmup < 0 or a.panel_width < 640:
        p.error('Dimensions/rate/threads/window must be positive; panel width >= 640; warmup >= 0')
    model = ROOT / 'models' / f'{a.task}.onnx'
    engine = ROOT / 'engines' / f'{a.task}_fp32.engine'
    for path in ((model,) if a.backend == 'cpu' else (engine,)):
        if not path.is_file():
            p.error(f'Missing {path}. Download/export the model and run: bash build_engines.sh fp32 {a.task}')
    cv2.setNumThreads(1)
    runner = None
    cap = None
    try:
        print(f'Loading {a.backend.upper()} backend only...', flush=True)
        runner = CPU(model, a.threads) if a.backend == 'cpu' else GPU(engine)
        labels = load_labels(a.task, ROOT)
        source = int(a.camera) if a.camera.isdecimal() else a.camera
        cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(f'Cannot open USB camera {a.camera}. Close other camera apps; check camera index and permissions.')
        if a.mjpeg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
        cap.set(cv2.CAP_PROP_FPS, a.camera_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Best effort; driver may ignore this.
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError('Camera opened but returned no frame. Try another resolution or --mjpeg.')
        print(f'Camera frame: {frame.shape[1]}x{frame.shape[0]}; reported rate: {cap.get(cv2.CAP_PROP_FPS):.1f} FPS', flush=True)
        print(f'Warming {a.backend.upper()} ({a.warmup} iterations)...', flush=True)
        for i in range(a.warmup):
            process_frame(frame, a.task, labels, runner)
        history = deque(maxlen=a.window)
        cycles = deque(maxlen=a.window)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, a.panel_width, 760)
        print('Live preview ready. Q/Esc quits; R clears rolling averages.', flush=True)
        while True:
            start = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('Camera stopped delivering frames; check the USB connection.')
            image, inference_ms = process_frame(frame, a.task, labels, runner)
            history.append(inference_ms)
            refresh = len(cycles) / sum(cycles) if cycles else None
            cv2.imshow(WINDOW, dashboard(image, history, refresh, a.task, a.panel_width, a.backend))
            key = cv2.waitKey(1) & 255
            cycles.append(time.perf_counter() - start)
            if key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord('r'), ord('R')):
                history.clear()
                cycles.clear()
    finally:
        if cap is not None:
            cap.release()
        if runner is not None:
            runner.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (RuntimeError, OSError, cv2.error) as exc:
        raise SystemExit(f'Live preview failed: {exc}\nRun on the Jetson graphical desktop with your benchmark .venv activated.')
