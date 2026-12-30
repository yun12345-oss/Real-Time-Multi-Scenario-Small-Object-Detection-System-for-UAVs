"""凌瞰 · 教师候选提取

记录已还原到同一坐标系的教师候选及两路匹配所需的特征。
"""
from pathlib import Path
import cv2,numpy as np,torch,sys,time
from 图像上传与多视图 import System,upload
from 运动拖影恢复 import guarded
from 标注与天气增强 import read
@torch.inference_mode()
def trace(model,im):
    h,w=im.shape[:2]
    if model.guard:im=guarded(im)
    batch=upload(im,model.mods,model.ids)
    views=[];model.forward_ms=[]
    for i in model.ids:
        m=model.mods[i//2]
        raw=m.run_tensor(*batch[m.fixed,i%2])
        model.forward_ms.append(m.ms)
        out=m.finish(m.proposals(raw),group_gpu=True,trace=True)
        if i%2:
            out[:,[0,2]]=w-out[:,[2,0]]
            out[:,10]*=-1
        views.append(out)
    return views
