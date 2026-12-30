"""凌瞰 · 融合算子接口

连接 C++ 加权框融合和候选上下文特征提取。
"""
from pathlib import Path
import ctypes as ct
import numpy as np,os
from 项目路径 import DEMO as D
lib=ct.CDLL(str(D/('fusion8.dll' if os.name=='nt' else 'fusion8.so')))
arr=np.ctypeslib.ndpointer(dtype=np.float32,ndim=2,flags='C_CONTIGUOUS')
lib.combine.argtypes=[arr,ct.c_int,ct.c_int,ct.c_int,*[ct.c_float]*4,arr]
lib.combine.restype=ct.c_int
lib.describe.argtypes=[arr,ct.c_int,ct.c_int,arr,ct.c_int,ct.c_int,ct.c_int,arr]
lib.describe.restype=None
def ordered(views):
    x=np.vstack([np.column_stack((z,np.full(len(z),i,np.float32))) for i,z in enumerate(views)]).astype('f')
    parts=[]
    for c in (0,1):
        z=x[x[:,5]==c]
        parts.append(z[np.argsort(-z[:,4])])
    return np.vstack(parts)
def fuse(x,n,cfg):
    out=np.empty((len(x),6),'f')
    m=lib.combine(x,len(x),n,*cfg,out)
    if m<0:raise MemoryError()
    return out[:m]
def features(x,n,det,hw):
    if n>4 or len(x) and (x[:,6].max()>=4 or x[:,6].min()<0):raise ValueError('特征最多支持四视图')
    out=np.zeros((len(det),32),'f')
    lib.describe(x,len(x),n,det,len(det),int(hw[0]),int(hw[1]),out)
    return out
def adjusted(rows,feat,models,alpha):
    out=rows.copy()
    for i,m in enumerate(models):
        mask=rows[:,5]==i
        if not mask.any():continue
        p=m.predict(feat[mask],num_threads=1)
        out[mask,4]=np.maximum(.000001,p)**alpha * np.maximum(.000001,rows[mask,4])**(1-alpha)
    return out
