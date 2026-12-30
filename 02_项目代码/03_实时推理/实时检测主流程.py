"""凌瞰 · 实时检测主流程

单路或双路推理。GPU 保留主头前 5000 个与 P2 前 1000 个候选，再交给 C++ 解码。
"""
from 项目路径 import BASE,DEMO
import numpy as np
import torch,time,ctypes as ct
from 几何校正适配 import System as Previous
from 图像上传与多视图 import upload
from 候选框轻量校正 import Refiner,single
from 人员框几何校正 import adjust
from 运动拖影恢复 import guarded
from 推理流水线 import Pipeline
from 标注与天气增强 import read
from types import SimpleNamespace

def pack(raw):
    main,aux=raw
    o=main[0]
    assert o.shape[0]==6
    prob,c=o[4:].max(0)
    score,ix=prob.clamp_max(.9995).topk(5000)
    x,y,w,h=o[:4,ix].float()
    primary=torch.stack([x-w*.5,y-h*.5,x+w*.5,y+h*.5,score.float(),c[ix].float()*3],1)
    u=aux[0]
    W=u.shape[-1]
    z,pos=u[0].flatten().topk(1000)
    a=u.flatten(1)[:,pos].float()
    x=(pos%W+.5+a[1].clamp(-1.5,1.5))*4
    y=(pos//W+.5+a[2].clamp(-1.5,1.5))*4
    w=a[3].clamp(-3,2).exp()*6
    h=a[4].clamp(-3,2).exp()*12
    detail=torch.stack([x-w,y-h,x+w,y+h,z.float().sigmoid().square(),(a[5]>0).float()],1)
    return torch.cat([primary,detail],0).contiguous()

class Gather:
    def __init__(self):
        self.graph=None
        self.host=torch.empty((6000,6),dtype=torch.float32,pin_memory=True)
        self.fn=ct.CDLL(str(BASE/'sparse.dll')).decode
        mat=np.ctypeslib.ndpointer(dtype=np.float32,ndim=2,flags='C_CONTIGUOUS')
        self.fn.argtypes=[mat,ct.c_float,ct.c_float,ct.c_float,ct.c_int,ct.c_int,mat]
        self.fn.restype=ct.c_int

    def __call__(self,raw,meta,capture):
        # TRT owns static output buffers, so the gather graph can read them directly.
        if capture and self.graph is None:
            self.buffers=[v.data_ptr() for v in raw]
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=torch.cuda.current_stream()):
                self.y=pack(raw)
        if self.graph is not None:
            assert self.buffers==[v.data_ptr() for v in raw]
            self.graph.replay()
            y=self.y
        else:y=pack(raw)
        self.host.copy_(y,non_blocking=True)
        torch.cuda.current_stream().synchronize()
        output=np.empty((500,14),'f')
        n=self.fn(self.host.numpy(),*meta,output)
        assert 0<=n<=500
        v=output[:n]
        return v[(v[:,4]>=.005)|(v[:,6]>0)]

class System(Previous):
    def __init__(self,mode='dual',engine=True,device='cuda',guard=True):
        self.new=mode in ('dual','student','turbo')
        self.variant=mode
        if not self.new:
            super().__init__(mode,engine,device,guard)
            return
        if not engine or device!='cuda':
            raise ValueError('V11 需要 TensorRT 和 CUDA。其他环境请选择 V10 或单视图。')
        if mode=='student':
            self.ids=[3];self.fixed=(1280,1920);self.device=device;self.guard=guard
            self.rois=[];self.graph=None
            self.mods={1:Pipeline(DEMO/'trial.pt',self.fixed,DEMO/'trial.engine',.25,False,device)}
            self.combine=SimpleNamespace(native=False,rank_ms=0.)
        else:super().__init__('trial',True,device,guard)
        self.refiner=None if mode=='turbo' else Refiner(mode)
        self.stream=torch.cuda.Stream()
        self.gathers={k:Gather() for k in self.mods}
        self.stream.wait_stream(torch.cuda.current_stream())

    @torch.inference_mode()
    def __call__(self,im):
        if not self.new:return super().__call__(im)
        with torch.cuda.stream(self.stream):
            return self.detect(im)

    def detect(self,im):
        start=time.perf_counter()
        if self.guard:im=guarded(im)
        prepared=upload(im,self.mods,self.ids)
        self.stream.synchronize()
        preprocess=(time.perf_counter()-start)*1000
        views=[];self.forward_ms=[];post=0
        for i in self.ids:
            k=i//2
            m=self.mods[k]
            raw,meta=m.run_tensor(*prepared[m.fixed,i%2])
            self.forward_ms.append(m.ms)
            t=time.perf_counter()
            out=self.gathers[k](raw,meta,m.graph is not None)
            if i%2:
                out[:,[0,2]]=im.shape[1]-out[:,[2,0]]
                out[:,10]*=-1
            views.append(out)
            post+=1000*(time.perf_counter()-t)
        self.last=views
        t=time.perf_counter()
        if self.variant=='student':
            p,extra=single(views[0])
        else:
            p=self.combine(views,im.shape[:2])
            extra=None
        self.original=p
        refine=time.perf_counter()
        result=self.refiner(p,im.shape[:2],extra) if self.refiner else adjust(p,im.shape[:2])
        end=time.perf_counter()
        self.refine_ms=(end-refine)*1000
        self.ms=sum(self.forward_ms)+self.combine.rank_ms+self.refine_ms
        self.timings=[preprocess,sum(self.forward_ms),post,1000*(refine-t),self.refine_ms,self.ms,1000*(end-start)]
        self.graph=True if all(m.graph is not None for m in self.mods.values()) else None
        return result

if __name__=='__main__':
    import cv2
    cv2.setNumThreads(3)
    im=read(DEMO/'preview.jpg')
    for mode in ('dual','student','turbo'):
        m=System(mode);m.warm()
        records=[]
        for _ in range(60):
            y=m(im)
            records.append(m.timings)
        print(mode,len(y),np.mean(records,0),flush=True)
        del m
