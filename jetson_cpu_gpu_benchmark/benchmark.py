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
