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
