"""凌瞰 · 场景判断与复检

按亮度、清晰度、局部密度与剩余预算选择全图、裁片或翻转复检。
"""
import cv2
import numpy as np
from time import perf_counter

def scene(im, pred):
    h,w=im.shape[:2]
    gray=cv2.cvtColor(cv2.resize(im,(192,108)),cv2.COLOR_BGR2GRAY)
    lum=float(gray.mean())
    sharp=float(cv2.Laplacian(gray,cv2.CV_32F).var())
    # Candidates, including weak detections, aggregated into overlapping 3x3 windows.
    p=pred[pred[:,4]>=.16]
    xy=(p[:,:2]+p[:,2:4])*.5
    ix=np.clip((xy[:,0]*8/w).astype(int),0,7)
    iy=np.clip((xy[:,1]*6/h).astype(int),0,5)
    tiny=(p[:,3]-p[:,1])<32*h/1080
    weak=p[:,4]<.4
    weights=(1+tiny*1.5+weak*.5)*np.minimum(1,p[:,4]/.35)
    grid=np.bincount(iy*8+ix,weights=weights,minlength=48).reshape(6,8)
    heat=cv2.boxFilter(grid,-1,(3,3),normalize=False,borderType=cv2.BORDER_CONSTANT)
    y,x=np.unravel_index(heat.argmax(),heat.shape)
    peak=float(heat[y,x])
    density=peak/(peak+24)
    dark=float(np.clip((96-lum)/65,0,1))
    blur=float(np.clip((360-sharp)/340,0,1))
    uncertainty=float(weak.sum()/max(10,len(p)))
    challenge=.45*dark+.3*blur+.25*uncertainty
    rw,rh=max(1,w//2),max(1,h//2)
    l=int(np.clip((x+.5)*w/8-rw/2,0,w-rw))
    t=int(np.clip((y+.5)*h/6-rh/2,0,h-rh))
    return dict(luma=round(lum,1),sharpness=round(sharp,1),candidates=len(p),
                small=int(tiny.sum()),peak=round(peak,2),complexity=round(challenge,3),
                density=round(density,3),window=[l,t,l+rw,t+rh])

class Policy:
    def __init__(self,target=25):
        self.budget=1000/target
        self.credit=0.
        self.extra=24.
        self.cooldown=0
        self.priority=0.
    def choose(self,s,base):
        self.credit=max(-self.budget,min(self.extra*1.5,self.credit+self.budget-2-base))
        d,c=s['density'],s['complexity']
        roi=d>=.52 and s['small']>=2
        if c>=.32:
            action='flip'
        elif roi:
            action='roi'
        elif d>=.85:
            action='flip'
        else:
            action='single'
        self.priority=min(1.5,self.priority+(.16+.32*max(d,c))) if action!='single' else 0
        self.cooldown=max(0,self.cooldown-1)
        if action=='single':return 'single','simple'
        if self.credit<self.extra:return 'single','budget'
        if self.cooldown or self.priority<1:return 'single','interval'
        self.priority-=1
        self.cooldown=2
        return action,'cluster' if action=='roi' else 'complex'
    def update(self,elapsed):
        self.credit=max(-self.budget,self.credit-elapsed)
        self.extra=.8*self.extra+.2*elapsed

def supplement(base,extra,box,shape,conf):
    """Require cross-view evidence for weak interior candidates. Reject cut edges and duplicates, including among additions."""
    h,w=shape
    l,t,r,b=box
    # Apply the check to fully visible boxes only. Leave boundary objects alone.
    weak=(base[:,4]>=conf)&(base[:,4]<.55)&(base[:,0]>l+6)&(base[:,1]>t+6)&(base[:,2]<r-6)&(base[:,3]<b-6)
    if weak.any():
        a=extra[extra[:,4]>=.12].copy()
        a[:,:4]+=[l,t,l,t]
        z=base[weak,None,:]
        wh=np.minimum(z[:,:,2:4],a[:,2:4])-np.maximum(z[:,:,:2],a[:,:2])
        inter=wh.clip(0).prod(2)
        union=(z[:,:,2:4]-z[:,:,:2]).prod(2)+(a[:,2:4]-a[:,:2]).prod(1)-inter
        accept=((inter>.30*union)&(z[:,:,5]==a[:,5])).any(1)
        keep=~weak
        keep[weak]=accept
        base=base[keep]
    a=extra[extra[:,4]>=max(.60,conf)].copy()
    a[:,:4]+=[l,t,l,t]
    if l or t or r<w or b<h:
        a=a[((l==0)|(a[:,0]>l+3))&((t==0)|(a[:,1]>t+3))&
            ((r==w)|(a[:,2]<r-3))&((b==h)|(a[:,3]<b-3))]
    if not len(a):return base,0
    p=base[base[:,4]>=conf]
    allbox=np.vstack((p,a))
    xy=allbox[:,:4].copy()
    xy[:,2:]-=xy[:,:2]
    xy[:,:2]+=allbox[:,5:6]*max(w,h)*2
    scores=allbox[:,4].copy()
    scores[:len(p)]+=1
    # Only suppress secondary proposals. Retain confirmed primary boxes.
    kept=cv2.dnn.NMSBoxes(xy.tolist(),scores.tolist(),0.,.42)
    new=allbox[[int(i) for i in np.asarray(kept).ravel() if i>=len(p)]]
    if not len(new):return base,0
    result=np.vstack((base,new))
    return result[result[:,4].argsort()[::-1]],len(new)

def make_model(engine,device,guard,conf):
    from 实时检测主流程 import System
    class Adaptive(System):
        def __init__(self):
            super().__init__('student',engine,device,guard)
            self.policy=Policy()
            self.warming=False
            self.info={}
        def warm(self):
            self.warming=True
            try: super().warm()
            finally: self.warming=False
        def __call__(self,im):
            if self.warming:return super().__call__(im)
            start=perf_counter()
            base=super().__call__(im)
            ms=self.ms
            s=scene(im,base)
            h,w=im.shape[:2]
            first=(perf_counter()-start)*1000
            action,reason=self.policy.choose(s,first)
            self.rois=[]
            added=0
            if action!='single':
                st=perf_counter()
                if action=='roi':
                    l,t,r,b=s['window']
                    self.rois=[[l,t,r,b]]
                    other=super().__call__(im[t:b,l:r])
                else:
                    l,t,r,b=0,0,w,h
                    other=super().__call__(cv2.flip(im,1))
                    other[:,[0,2]]=w-other[:,[2,0]]
                ms+=self.ms
                before=len(base)
                base,added=supplement(base,other,[l,t,r,b],(h,w),conf)
                self.policy.update((perf_counter()-st)*1000)
            self.ms=ms
            self.info=dict(**s,action=action,reason=reason,added=added,removed=before+added-len(base) if action!='single' else 0,base_ms=round(first,3),
                           detect_ms=round((perf_counter()-start)*1000,3))
            return base
    return Adaptive()

def overlay(im,rows,s,rois):
    h,w=im.shape[:2]
    color=(245,220,64)
    for l,t,r,b in rois:
        for x,dx in [(l,1),(r-1,-1)]:
            for y,dy in [(t,1),(b-1,-1)]:
                cv2.line(im,(x,y),(x+dx*27,y),color,3)
                cv2.line(im,(x,y),(x,y+dy*27),color,3)
    if w<540 or h<130:return
    p=int((rows[:,5]==0).sum())
    cv2.rectangle(im,(16,16),(519,87),(35,24,13),-1)
    cv2.rectangle(im,(16,16),(20,87),color,-1)
    label={'single':'FULL FRAME','roi':'DENSITY CROP','flip':'FLIP CHECK'}[s['action']]
    cv2.putText(im,'LINGKAN   /   '+label,(34,43),0,.64,color,2,cv2.LINE_AA)
    cv2.putText(im,'P %02d    V %02d'%(p,len(rows)-p),(366,43),0,.57,(249,249,242),1,cv2.LINE_AA)
    cv2.putText(im,'DENSITY %.2f    COMPLEXITY %.2f    %5.1f ms'%(s['density'],s['complexity'],s['detect_ms']),(34,72),0,.50,(230,222,211),1,cv2.LINE_AA)
