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
