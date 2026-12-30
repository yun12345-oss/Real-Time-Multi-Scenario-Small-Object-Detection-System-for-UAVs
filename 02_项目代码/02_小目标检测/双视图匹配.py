"""凌瞰 · 双视图匹配

计算跨视图对应关系、置信度与位置差异。
"""
import numpy as np, ctypes as ct
from 融合算子接口 import lib,arr,features
indices=np.ctypeslib.ndpointer(dtype=np.int32,ndim=2,flags='C_CONTIGUOUS')
lib.pair_index.argtypes=[arr,ct.c_int,arr,indices]
lib.pair_index.restype=ct.c_int

def group(views,hw):
    # V7 candidate cutoff and association. Keep coordinates and vehicle features fixed.
    if len(views)!=2 or any(x.shape[1]!=14 for x in views):raise ValueError('expected two traced views')
    z=np.vstack([np.column_stack((v[v[:,4]>=.005],np.full((v[:,4]>=.005).sum(),i,'f'))) for i,v in enumerate(views)]).astype('f')
    pieces=[]
    for c in (0,1):
        part=z[z[:,5]==c]
        pieces.append(part[np.argsort(-part[:,4])])
    z=np.vstack(pieces)
    x=np.ascontiguousarray(z[:,[0,1,2,3,4,5,14]])
    y=np.empty((len(x),6),'f');idx=np.full((len(x),2),-1,'i')
    m=lib.pair_index(x,len(x),y,idx)
    if m<0:raise MemoryError()
    y=y[:m];idx=idx[:m]
    base=features(x,2,y,hw)
    n=int(np.count_nonzero(y[:,5]==0))
    src=np.vstack((z,np.zeros((1,15),'f')))[idx[:n]]
    a,b=src[:,0],src[:,1]
    both=(idx[:n]>=0).all(1)
    box=y[:n,:4]
    size=np.maximum(box[:,2:]-box[:,:2],1)
    # sigma^2 proxy, disagreement between heads raises variance on each axis.
    def variance(t):
        d=np.abs(t[:,10:12])+.5*np.abs(t[:,12:14])
        err=np.where(t[:,6:7]>0,.55,np.where(t[:,9:10]>.1,1-t[:,9:10],.58))
        return .18+.45*(1-t[:,4:5])+err*.45+d.clip(0,1)
    va,vb=variance(a),variance(b)
    wa,wb=a[:,4:5]/va,b[:,4:5]/vb
    weight=np.tile(wa/(wa+wb).clip(1.e-8),(1,2))
    alt=(a[:,:4]*weight+b[:,:4]*(1-weight))
    alt[~both]=box[~both]
    # signed differences use the same orientation for original and reflected views
    delta=(a[:,:4]-b[:,:4])/np.tile(size,(1,2))
    delta[~both]=0
    enc=np.column_stack([base[:n],a[:,4],b[:,4],a[:,6:14],b[:,6:14],both,
                         delta,abs(delta),va,vb,np.minimum(a[:,8],b[:,8]),
                         np.maximum(a[:,8],b[:,8]),np.maximum(a[:,9],b[:,9])]).astype('f')
    p2=src[:,:,6]*src[:,:,4]
    small=((src[:,:,3]-src[:,:,1])*min(1920/hw[1],1280/hw[0]))<20
    # Gains apply to the independent contribution before the averaged score is calibrated.
    gain=np.column_stack((np.zeros(n,'f'),p2.sum(1)*.5,
          (p2*np.where(small,2.6,1.2)).sum(1)*.5,p2.sum(1)*1.5)).astype('f')
    return y,base,enc,gain,alt-box

def scored(y,enc,gain,k,rich):
    f=enc.copy() if rich else enc[:,:32].copy()
    f[:,0]=y[:len(f),4]+gain[:,k]
    return f
def mix(raw,p,alpha):
    return np.maximum(raw,.000001)**(1-alpha)*np.maximum(p,.000001)**alpha
