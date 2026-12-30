"""凌瞰 · 蒸馏样本采集

在训练集上采集双路预测、单路候选和原图尺寸。
"""
from 项目路径 import BASE,WORK,CACHE
import cv2, numpy as np, json, time
from 双视图质量评估 import System
from 教师候选提取 import trace
from 标注与天气增强 import read,weather,labels
from concurrent.futures import ThreadPoolExecutor

def manifest():
    train=WORK/'VisDrone2019-DET-train'
    vid=WORK/'v4/vid/train'
    rng=np.random.default_rng(1147)
    paths=sorted((train/'images').glob('*.jpg'))
    assert len(paths)==6471
    rng.shuffle(paths)
    # Random sample plus images with many small people.
    data=paths[:1152]
    def density(p):
        rows=labels(train/'annotations'/p.with_suffix('.txt').name,10000,10000)
        return sum((2 if b-y<16 else .25) for c,x,y,r,b in rows if c in (0,1))
    with ThreadPoolExecutor(6) as t:
        counts=list(t.map(density,paths[1152:3552]))
    data += [paths[1152+i] for i in np.argsort(-np.array(counts),kind='stable')[:768]]
    data += sorted((vid/'images').glob('*.jpg'))
    rng.shuffle(data)
    return [(p.relative_to(WORK).as_posix(),str(rng.choice(['clean','blur','rain','dark','fog'],p=[.68,.1,.08,.08,.06]))) for p in data]

def load(pair):
    i,(path,mode)=pair
    return weather(read(WORK/path),mode,i)

if __name__=='__main__':
    CACHE.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    files=manifest()
    (CACHE/'train.json').write_text(json.dumps(files,indent=1))
    print(len(files),flush=True)
    model=System('trial')
    model.warm()
    st=time.time()
    with ThreadPoolExecutor(3) as pool:
        for start in range(0,len(files),96):
            out=CACHE/f'train_{start:04d}.npz'
            records=files[start:start+96]
            views=[];sizes=[];counts=[]
            for im in pool.map(load,enumerate(records,start)):
                v=trace(model,im)
                views.extend(v)
                sizes.append(im.shape[:2])
                counts.append(list(map(len,v)))
            np.savez(out,views=np.vstack(views),sizes=sizes,counts=counts,records=records)
            print(start+len(records),round(time.time()-st,2),flush=True)
