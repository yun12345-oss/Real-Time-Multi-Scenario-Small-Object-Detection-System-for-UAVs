"""凌瞰 · 标注与天气增强

读取 VisDrone 标注，构造雨、雾、暗光与运动模糊训练样例。
"""
from pathlib import Path
import argparse, json, hashlib, shutil
import cv2, numpy as np
NAMES='pedestrian people bicycle car van truck tricycle awning-tricycle bus motor'.split()
def weather(im,mode,seed=0):
    if mode=='fog': return cv2.addWeighted(im,.55,np.full_like(im,220),.45,0)
    if mode=='dark': return cv2.LUT(im,np.uint8(160*(np.arange(256)/255)**1.55))
    if mode=='blur': return cv2.blur(im,(7,1))
    if mode=='rain':
        h,w=im.shape[:2]
        r=np.random.default_rng(seed)
        m=np.zeros((h,w),np.uint8)
        for x,y in r.integers(0,[w,h],size=(w*h//850,2)):
            cv2.line(m,(x,y),(x-4,y+13),120,1)
        return cv2.addWeighted(im,.83,cv2.cvtColor(cv2.blur(m,(3,3)),cv2.COLOR_GRAY2BGR),1,7)
    return im
def read(p):
    im=cv2.imdecode(np.fromfile(p,np.uint8),1)
    if im is None: raise ValueError(str(p))
    return im
def labels(p,w,h):
    boxes=set()
    for line in p.read_text().splitlines():
        if not line.strip(): continue
        x,y,a,b,score,c,*_=map(int,line.rstrip(',').split(','))
        if not score or not 1<=c<=10: continue
        l,t,r,d=max(0,x),max(0,y),min(w,x+a),min(h,y+b)
        if r>l and d>t: boxes.add((c-1,l,t,r,d))
    return sorted(boxes)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('data',type=Path)
    a.add_argument('dest',type=Path)
    a.add_argument('--limit',type=int,default=0)
    args=a.parse_args()
    dest=args.dest.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    seen=set()
    log={}
    for split in ('test-dev','val','train'):
        src=args.data/('VisDrone2019-DET-'+split)
        files=sorted((src/'images').glob('*.jpg'))
        if split=='train' and args.limit:files=files[:args.limit]
        if not files:raise FileNotFoundError(src)
        if split!='test-dev':
            for folder in ('images','labels'):(dest/folder/split).mkdir(parents=True)
        info=log[split]=dict(files=len(files),duplicate=0,kept=0,boxes=0,aug=0)
        for i,p in enumerate(files):
            sha=hashlib.sha256(p.read_bytes()).digest()
            if sha in seen and split=='train':
                info['duplicate']+=1
                continue
            seen.add(sha)
            im=read(p)
            h,w=im.shape[:2]
            boxes=labels(src/'annotations'/p.with_suffix('.txt').name,w,h)
            info['kept']+=1
            info['boxes']+=len(boxes)
            if split=='test-dev':continue
            lines=''.join(f'{c} {(l+r)/(2*w):.8f} {(t+d)/(2*h):.8f} {(r-l)/w:.8f} {(d-t)/h:.8f}\n' for c,l,t,r,d in boxes)
            out=dest/'images'/split/p.name
            lab=dest/'labels'/split/p.with_suffix('.txt').name
            shutil.copyfile(p,out)
            lab.write_text(lines)
            if split=='train' and i%8==0:
                mode=['rain','fog','dark','blur'][i//8%4]
                cv2.imencode('.jpg',weather(im,mode,i))[1].tofile(out.with_name(mode+p.name))
                lab.with_name(mode+lab.name).write_text(lines)
                info['aug']+=1
        print(split,info,flush=True)
        (dest/'clean.json').write_text(json.dumps(log,indent=2))
    (dest/'data.yaml').write_text(f'path: {dest.as_posix()}\ntrain: images/train\nval: images/val\nnames: {NAMES}\n',encoding='utf8')
