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
