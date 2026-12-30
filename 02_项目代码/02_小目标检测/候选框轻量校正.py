"""凌瞰 · 候选框轻量校正

单路使用 36 维特征，输出评分、四个坐标偏移和门控值。
"""
from 项目路径 import BASE
import numpy as np
from 人员框几何校正 import adjust
from 融合算子接口 import features

def single(view):
    p=view[view[:,4]>=.005]
    return p[:,:6].copy(),p[:,6:14]

def inputs(p,hw,extra=None):
    # Shared context and per-candidate predictions.
    w,h=(p[:,2:4]-p[:,:2]).clip(.1).T
    score=p[:,4]
    aspect=w/h
    people=(p[:,5]==0)&(score>=.25)
    weight=people.astype('f')/max(1,people.sum())
    context=np.array([weight@np.minimum(aspect,2),weight@(h<16),weight@score,
                      weight@np.minimum(h,80),np.log1p(people.sum())],dtype='f')
    geom=adjust(p,hw)
    mult=np.tile(np.stack([w,h],1),(1,2))
    offset=(geom[:,:4]-p[:,:4])/mult
    x=np.column_stack([np.log1p(w),np.log1p(h),np.minimum(aspect,3),p[:,5],
       np.log(score.clip(.0001)),np.broadcast_to(context,(len(p),5))])
    if extra is not None:
        z=np.column_stack([p,np.zeros(len(p),'f')])
        f=features(z,1,np.ascontiguousarray(p),hw)
        x=np.column_stack([x,f[:,[4,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30]],offset[:,0],extra])
    else:x=np.column_stack([x,offset[:,0]])
    return x.astype('f'),mult,offset

class Refiner:
    def __init__(self,kind):
        self.kind=kind
        with np.load(BASE/(kind+'.npz')) as data:
            self.params=dict(data)
    def predict(self,x):
        a=self.params
        x=((x-a['mu'])*a['scale']).clip(-5,5)
        for i in [0,2,4]:
            x=x@a[str(i)+'.weight'].T+a[str(i)+'.bias']
            if i<4:np.maximum(x,0,out=x)
        return x
    def __call__(self,p,hw,extra=None):
        if not len(p):return p
        x,mult,offset=inputs(p,hw,extra)
        q=self.predict(x)
        out=p.copy()
        w,h=mult[:,:2].T
        person=(p[:,5]==0)
        gate=1/(1+np.exp(-q[:,5].clip(-12,12)))
        reg=(q[:,1:5]*.1).clip(-.08,.08)
        # Give the geometric prior precedence in strong, collective foreshortening.
        strength=np.clip(offset[:,0]*12,0,1)
        blend=np.maximum(strength,gate)
        if self.kind=='dual':
            # Preserve large boxes and vehicle output in the accuracy path.
            shift=offset*blend[:,None]+reg*(.40*(1-strength)*person*np.clip((30-h)/12,0,1))[:,None]
        else:
            shift=offset*blend[:,None]+reg*(1-strength[:,None])*.7
            teacher=1/(1+np.exp(-q[:,0].clip(-16,16)))
            out[:,4]=np.maximum(teacher,1e-6)**.6 * p[:,4]**.4
        out[:,:4]+=shift*mult
        out[:,0:4:2]=out[:,0:4:2].clip(0,hw[1])
        out[:,1:4:2]=out[:,1:4:2].clip(0,hw[0])
        out=out[(out[:,2]>out[:,0])&(out[:,3]>out[:,1])]
        return out[np.argsort(-out[:,4],kind='stable')]
