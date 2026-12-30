"""凌瞰 · 人车类别映射

将人员和车辆对应的 VisDrone 类别映射到两类，进行同类去重。
"""
import os,time
os.environ.setdefault('YOLO_OFFLINE','true')
os.environ.setdefault('YOLO_AUTOINSTALL','False')
import torch,cv2,numpy as np

from 标注与天气增强 import NAMES
GROUP=np.array([0,0,-1,1,1,1,-1,-1,1,-1])
MAIN=['person','vehicle']
def nms(rows,thr=.55):
    if len(rows)==0:return rows
    b=rows[:,:4].copy()
    b[:,2:]-=b[:,:2]
    b[:,:2]+=rows[:,5:6]*10000
    keep=cv2.dnn.NMSBoxes(b.tolist(),rows[:,4].tolist(),0.,thr)
    return rows[np.asarray(keep,dtype=int).reshape(-1)]
def merge(rows):
    out=rows.copy()
    out[:,5]=GROUP[rows[:,5].astype(int)]
    return nms(out[out[:,5]>=0])
