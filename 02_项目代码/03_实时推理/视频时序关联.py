"""凌瞰 · 视频时序关联

按连续帧进行可选的检测关联，在文件检测器中默认关闭。
"""
import numpy as np
import cv2

class Temporal:
    def __init__(self,legacy=False):
        self.legacy=legacy
        self.gray=None
        self.last=np.empty((0,6),np.float32)
        self.speed=np.empty((0,2),np.float32)
        self.age=np.empty(0,int)
        self.added=0
    def apply(self,im,rows,conf):
        h,w=im.shape[:2]
        gray=cv2.cvtColor(cv2.resize(im,(320,180)),cv2.COLOR_BGR2GRAY).astype(np.float32)
        move=np.zeros(2)
        if self.gray is not None:
            (x,y),quality=cv2.phaseCorrelate(self.gray,gray)
            if quality>.15 and abs(x)<40 and abs(y)<25:
                move=np.array([x*w/320,y*h/180])
            elif np.mean(np.abs(self.gray-gray))>36:self.last=self.last[:0]
        self.gray=gray
        rows=rows[rows[:,4]>=max(.005,min(conf,.32*conf))].copy()
        vel=np.zeros((len(rows),2),np.float32)
        age=np.zeros(len(rows),int)
        show=rows[:,4]>=conf
        if len(self.last) and len(rows):
            pred=self.last[:,:4]+np.tile(move+self.speed,(1,2))
            overlap=(np.minimum(rows[:,None,2:4],pred[None,:,2:])-np.maximum(rows[:,None,:2],pred[None,:,:2])).clip(0).prod(2)
            area=(rows[:,2:4]-rows[:,:2]).prod(1)[:,None]+(pred[:,2:]-pred[:,:2]).prod(1)
            iou=overlap/np.maximum(1,area if self.legacy else area-overlap)
            iou*=rows[:,5,None]==self.last[None,:,5]
            for i in np.argsort(-rows[:,4]):
                j=int(iou[i].argmax())
                if iou[i,j] < (.28 if show[i] else .48):continue
                if not show[i]:
                    if self.age[j]>=2:continue
                    age[i]=self.age[j]+1
                    show[i]=True
                    self.added+=1
                diff=(rows[i,:4]-self.last[j,:4]).reshape(2,2).mean(0)-move
                vel[i]=.65*self.speed[j]+.35*diff
                iou[:,j]=0
        self.speed,self.age=vel[show],age[show]
        self.last=rows[show]
        return self.last
