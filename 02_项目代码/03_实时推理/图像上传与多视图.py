"""凌瞰 · 图像上传与多视图

在显卡上完成通道变换、尺寸调整、翻转、填充和归一化。
"""
import torch,cv2,hashlib,json,time
import numpy as np
from pathlib import Path
from 推理流水线 import Pipeline
from 标注与天气增强 import read
from 人车类别映射 import merge
from 运动拖影恢复 import guarded
from 融合算子接口 import ordered,fuse,features,adjusted,D

from 视图组合配置 import load_cfg,Combiner as Parent
from torch.nn import functional as F
class Combiner(Parent):
    def __init__(self,mode):
        super().__init__({'special':'pair','student':'single'}.get(mode,mode))
        if mode=='special':self.ids=[0,7]
        if mode=='student':
            self.ids=[6]
            self.alpha=0.

@torch.inference_mode()
def upload(im,models,ids):
    # A single BGR transfer. Flip the unpadded tensor to keep odd borders correct.
    dev=next(iter(models.values())).device
    bgr=torch.from_numpy(np.ascontiguousarray(im)).to(dev)
    rgb=bgr.permute(2,0,1).flip(0).unsqueeze(0)
    x=rgb.half() if dev=='cuda' else rgb.float()
    h,w=im.shape[:2]
    ready={}
    for H,W in sorted({m.fixed for m in models.values()}):
        scale=min(H/h,W/w)
        a,b=round(h*scale),round(w*scale)
        t,l=(H-a)//2,(W-b)//2
        v=F.interpolate(x,(a,b),mode='bilinear',align_corners=False) if (a,b)!=(h,w) else x
        for flip in sorted({i%2 for i in ids if models[i//2].fixed==(H,W)}):
            z=v.flip(-1) if flip else v
            z=F.pad(z,(l,W-b-l,t,H-a-t),value=114).mul_(1/255)
            if any(m.engine for m in models.values()):z=z.contiguous()
            ready[(H,W),flip]=(z,(l,t,scale,h,w))
    return ready

class System:
    def __init__(self,mode='pair',engine=True,device='cuda',guard=True):
        self.mode=mode
        self.device=device
        self.fixed=(1280,1920) if device=='cuda' else (480,768)
        self.guard=guard
        self.combine=Combiner(mode)
        self.ids=self.combine.ids
        self.rois=[]
        self.mods={}
        self.graph=None
        for k in sorted({i//2 for i in self.ids}):
            name=['v5','v6b_best','v6b_best','student'][k]
            if k==1 and getattr(self,'trial',False):name='trial'
            path=D/(name+'.pt')
            expected=json.loads((D.parent/'训练记录/selection.json').read_text())['hash'] if name=='trial' else load_cfg()['hashes'][path.name]
            if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
                raise ValueError('权重与配置不匹配')
            shape=(960,1536) if k==2 and device=='cuda' else self.fixed
            file='compact' if k==2 else name
            m=Pipeline(path,shape,D/(file+'.engine') if engine else None,.25,False,device)
            m.cal='legacy'
            self.mods[k]=m
    def accelerate(self):
        for m in self.mods.values():m.accelerate()
    def warm(self):
        im=read(D/'preview.jpg')
        self(im);self.accelerate()
        for _ in range(10):self(im)
    @torch.inference_mode()
    def __call__(self,im):
        h,w=im.shape[:2]
        if self.guard:im=guarded(im)
        self.fixed=next(iter(self.mods.values())).fixed
        prepared=upload(im,self.mods,self.ids)
        results=[]
        self.forward_ms=[]
        for i in self.ids:
            m=self.mods[i//2]
            x,meta=prepared[m.fixed,i%2]
            raw=m.run_tensor(x,meta)
            self.forward_ms.append(m.ms)
            det=m.finish(m.proposals(raw),group_gpu=True)
            if i%2:det[:,[0,2]]=w-det[:,[2,0]]
            results.append(det)
        out=self.combine(results,(h,w))
        self.ms=sum(self.forward_ms)+self.combine.rank_ms
        self.graph=True if all(m.graph is not None for m in self.mods.values()) else None
        return out
