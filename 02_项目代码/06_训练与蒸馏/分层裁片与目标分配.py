"""凌瞰 · 分层裁片与目标分配

按微小人员尺度选择训练裁片，对 P2 网格构造高斯监督。
"""
from pathlib import Path
import random,math
import numpy as np,cv2
from 标注与天气增强 import read

def assign(boxes,hm,gaussian):
    n=len(hm)
    extra=[]
    def add(j,r,x,y,w,h,c,weight):
        hm[max(r-1,0):r+2,max(j-1,0):j+2,6]*=.2
        hm[r,j,:6]=[weight,x-j-.5,y-r-.5,math.log(w/12),math.log(h/24),c-1]
    for x,y,w,h,c in boxes:
        x,y=x/4,y/4
        u,v=int(x),int(y)
        cells=[(u+i,v+k) for i,k in [(0,0),(1,0),(-1,0),(0,1),(0,-1)]]
        if gaussian and h<16:
            # KL from isotropic grid Gaussian to the GT Gaussian. Coordinates in P2 units.
            sx,sy=max(.25,w/8),max(.25,h/8)
            cand=[]
            for j in range(u-1,u+2):
                for r in range(v-1,v+2):
                    if not (0<=j<n and 0<=r<n):continue
                    dx=j+.5-x;dy=r+.5-y
                    def rfd(sig):
                        kl=.5*((sig*sig+dx*dx)/(sx*sx)+(sig*sig+dy*dy)/(sy*sy)-2+2*math.log(sx*sy/(sig*sig)))
                        return 1/(1+kl)
                    cand.append((rfd(1.),rfd(.65),j,r))
            cells=[(j,r) for _,_,j,r in sorted(cand,reverse=True)]
        for j,r in cells:
            if 0<=j<n and 0<=r<n and not hm[r,j,0]:
                add(j,r,x,y,w,h,c,1.)
                if gaussian and h<16:
                    for _,q,a,b in cand:
                        if (a,b)!=(j,r) and q>=.36:
                            extra.append((q,a,b,x,y,w,h,c))
                break
    done=set()
    for q,j,r,x,y,w,h,c in sorted(extra,reverse=True):
        key=(x,y,w,h,c)
        if key in done or hm[r,j,0] or not hm[r,j,6]:continue
        add(j,r,x,y,w,h,c,.35*q)
        done.add(key)
    return len(done)


import json
class Crops:
    def __init__(self,work,s=512):
        self.work=work
        self.root={'det':work/'VisDrone2019-DET-train','vid':work/'v4/vid/train','tiny':work/'v9/tiny','uav':work/'v9/uav'}
        from 项目路径 import RECORD
        raw=json.loads((RECORD/'manifest.json').read_text())
        self.names=[(a,b) for a,b,*_ in raw]
        for k,n in [('tiny',800),('uav',407)]:
            items=sorted(p.name for p in (self.root[k]/'images').glob('*.jpg'))
            assert len(items)>=n,(k,len(items))
            self.names.extend((k,j) for j in random.Random(917).sample(items,n))
        random.Random(901).shuffle(self.names)
        assert len(self.names)==len(set(self.names))==8000
        self.scale=self.gaussian=True
        self.s=s
    def __len__(self):return len(self.names)
    def __getitem__(self,i):
        src,name=self.names[i];root=self.root[src];s=self.s;g=random.Random(87023+i)
        im=read(root/'images'/name);h,w=im.shape[:2]
        boxes=np.float32([list(map(float,l.split(',')[:6])) for l in (root/'annotations'/Path(name).with_suffix('.txt')).read_text().splitlines() if l.strip()]).reshape(-1,6)
        ppl=boxes[(boxes[:,4]>0)&np.isin(boxes[:,5],[1,2])&(boxes[:,3]>=3)]
        small=ppl[ppl[:,3]<16]
        a=g.choice(small) if len(small) else (g.choice(ppl) if len(ppl) else None)
        base=min(1920/w,1280/h)
        if src=='uav':base=1.45
        if src=='tiny':base=1.10
        scale=base*g.uniform(.82,1.17)
        # Stratified target heights, not fitted to test annotations.
        if self.scale and a is not None and i%4!=0:
            k=random.Random(3509+i)
            goal=k.uniform(6,8) if i%4==1 else k.uniform(8,16)
            scale=base*float(np.clip(goal/(a[3]*base),.50,1.25))
        px,py=g.uniform(.12,.88),g.uniform(.12,.88)
        if a is not None and g.random()<.86:
            x,y,b,d=a[:4]
            L=(x+b*.5)*scale-px*s;T=(y+d*.5)*scale-py*s
        else:L=px*(w*scale-s);T=py*(h*scale-s)
        L=max(0,min(w*scale-s,L));T=max(0,min(h*scale-s,T))
        im=cv2.warpAffine(im,np.float32([[scale,0,-L],[0,scale,-T]]),(s,s),borderValue=(114,114,114))
        boxes[:,:4]*=scale;boxes[:,:2]-=[L,T]
        if g.random()<.5:
            im=cv2.flip(im,1);boxes[:,0]=s-boxes[:,0]-boxes[:,2]
        if g.random()<.25:im=cv2.convertScaleAbs(im,alpha=g.uniform(.78,1.18),beta=g.randint(-12,12))
        if g.random()<.12:im=cv2.blur(im,g.choice([(3,1),(1,3),(5,1),(1,5)]))
        n=s//4
        # channels 6,7,8 = P2 negative weight, eligible hard background, non-ignore.
        hm=np.zeros((n,n,11),'f');hm[:,:,6:]=1
        # 9 and 10 indicate presence of person and vehicle labels.
        if src=='tiny':hm[:,:,10]=0
        if src=='uav':hm[:,:,9]=0
        gt=[];ps=[];hist=[0]*4
        for x,y,b,d,score,c in boxes:
            l,t,r,f=max(x,0),max(y,0),min(x+b,s),min(y+d,s)
            if r<=l or f<=t:continue
            il,it,ir,ib=int(l/4),int(t/4),math.ceil(r/4),math.ceil(f/4)
            hm[max(0,it-2):ib+2,max(0,il-2):ir+2,7]=0
            if not score or c<=0:
                hm[it:ib,il:ir,6:9]=0;continue
            if c not in (1,2,4,5,6,9) or r-l<1.8 or f-t<2 or (r-l)*(f-t)<.5*b*d:continue
            cx,cy=(l+r)/2,(t+f)/2
            gt.append([int(c>2),cx/s,cy/s,(r-l)/s,(f-t)/s])
            if c<=2:
                hist[int(f-t>=8)+int(f-t>=16)+int(f-t>=32)]+=1
                if 3<=f-t<=128:ps.append((cx,cy,r-l,f-t,c))
        n_extra=assign(ps,hm,self.gaussian)
        return cv2.cvtColor(im,cv2.COLOR_BGR2RGB),hm,np.float32(gt).reshape(-1,5),hist+[n_extra,int((hm[:,:,0]==1).sum())]+[int(src==z) for z in self.root]
def batch(items):
    import torch
    x,y,a,m=zip(*items)
    v=torch.from_numpy(np.concatenate(a))
    return torch.from_numpy(np.stack(x)),torch.from_numpy(np.stack(y)),dict(batch_idx=torch.cat([torch.full((len(z),),i) for i,z in enumerate(a)]),cls=v[:,:1],bboxes=v[:,1:]),np.sum(m,axis=0)
