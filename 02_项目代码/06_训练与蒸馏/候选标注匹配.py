"""凌瞰 · 候选标注匹配

计算 IoU 并按置信度将候选与标注一对一匹配。
"""
import numpy as np
def iou(a,b):
    inter=(np.minimum(a[:,None,2:],b[:,2:])-np.maximum(a[:,None,:2],b[:,:2])).clip(0).prod(2)
    return inter/((a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)-inter).clip(1e-8)
def assign(mat,s):
    v=mat.copy()
    target=np.full(len(v),-1,'i')
    if v.size:
        order=np.argsort(-s,kind='stable')
        for j in order[v.max(1)[order]>=.5]:
            k=v[j].argmax()
            if v[j,k]>=.5:
                target[j]=k;v[:,k]=0
    return target
