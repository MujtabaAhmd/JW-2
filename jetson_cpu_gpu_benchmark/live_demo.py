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
