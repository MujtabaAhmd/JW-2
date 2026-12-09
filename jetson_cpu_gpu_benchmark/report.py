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
