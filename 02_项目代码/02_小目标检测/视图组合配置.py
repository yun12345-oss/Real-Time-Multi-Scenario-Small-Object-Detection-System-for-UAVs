"""凌瞰 · 视图组合配置

读取视图顺序、各类融合参数和打分模型。
"""
import torch,cv2,hashlib,json,time
import numpy as np
from pathlib import Path
from 推理流水线 import Pipeline
from 标注与天气增强 import read
from 人车类别映射 import merge
from 运动拖影恢复 import guarded
from 融合算子接口 import ordered,fuse,features,adjusted,D

def load_cfg():
    return json.loads((D/'profile.json').read_text())
class Combiner:
    def __init__(self,mode):
        profiles=load_cfg()
        if mode=='fast':
            self.ids=[4];self.cfg=[2,.65,.65,1,1];self.alpha=0
        elif mode=='compact':
            self.ids=[4,5];self.cfg=[0,.65,.65,1,1];self.alpha=0
        elif mode=='eco':
            self.ids=[0,5];self.cfg=[0,.65,.65,1,1];self.alpha=0
        elif mode=='pyramid':
            self.ids=[0,1,2,3,4,5];self.cfg=[0,.65,.65,1,1];self.alpha=0
        elif mode=='baseline':
            self.ids=[0,1,2,3];self.cfg=[0,.65,.65,1,1];self.alpha=0
        else:
            c=profiles[mode]
            self.ids=c['ids'];self.cfg=c['cfg'];self.alpha=c['alpha']
        if self.alpha:
            import lightgbm as lgb
            self.models=[]
            for i in range(2):
                p=D/(mode+str(i)+'.txt')
                assert hashlib.sha256(p.read_bytes()).hexdigest()==profiles['hashes'][p.name]
                self.models.append(lgb.Booster(model_str=p.read_text(encoding='utf8')))
    def __call__(self,views,hw):
        self.rank_ms=0.
        x=ordered(views)
        det=fuse(x,len(views),self.cfg)
        if self.alpha:
            feat=features(x,len(views),det,hw)
            t=time.perf_counter()
            det=adjusted(det,feat,self.models,self.alpha)
            self.rank_ms=1000*(time.perf_counter()-t)
        return det[np.argsort(-det[:,4],kind='stable')]
