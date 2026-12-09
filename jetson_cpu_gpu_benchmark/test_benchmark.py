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
