"""凌瞰 · 校正网络蒸馏

按人工标注与教师预测联合监督单路校正器，并训练双路校正器。
"""
from 项目路径 import CACHE,WORK,BASE
import hashlib,json,torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from 双视图质量评估 import Quality
from 候选标注匹配 import iou,assign
from 标注与天气增强 import labels
from 人车类别映射 import GROUP
from 候选框轻量校正 import inputs,single

def samples(p,hw,gt,teacher,extra=None):
    x,mult,off=inputs(p,hw,extra)
    mat=iou(p[:,:4],gt[:,1:])*(p[:,5:6]==gt[:,0])
    hits=assign(mat,p[:,4])>=0
    quality=mat.max(1,initial=0)
    reg=np.zeros_like(mult)
    improved=np.full(len(p),.5,'f')
    if len(gt):
        g=gt[mat.argmax(1),1:]
        reg=((g-p[:,:4])/mult).clip(-.25,.25)
        alt=p[:,:4]+off*mult
        new=iou(alt,gt[:,1:])*(p[:,5:6]==gt[:,0])
        improved=np.clip(.5+4*(new.max(1)-quality),0,1)
    score=hits.astype('f')
    if extra is not None and len(teacher):
        m=iou(p[:,:4],teacher[:,:4])*(p[:,5:6]==teacher[:,5])
        top=m.argmax(1)
        valid=m.max(1)>=.45
        soft=teacher[top,4]*valid
        score=.35*score+.65*soft
        distill=((teacher[top,:4]-p[:,:4])/mult).clip(-.25,.25)
        reg=np.where(valid[:,None],.5*reg+.5*distill,reg)
    return np.column_stack([x,score,10*reg,improved,quality>=.35,off[:,0]>0]).astype('f')

def prepare():
    files=json.loads((CACHE/'train.json').read_text())
    q=Quality()
    chunks={'dual':[],'student':[]}
    for start in range(0,len(files),96):
        with np.load(CACHE/f'train_{start:04d}.npz') as data:
            assert data['records'].tolist()==files[start:start+96]
            rows=data['views'];at=0
            for (path,mode),hw,(a,b) in zip(data['records'],data['sizes'],data['counts']):
                file=WORK/path
                assert file.parent.parent.name in ('train','VisDrone2019-DET-train')
                gt=np.array(labels(file.parents[1]/'annotations'/file.with_suffix('.txt').name,*hw[::-1]),int).reshape(-1,5)
                gt[:,0]=GROUP[gt[:,0]]
                views=rows[at:at+a],rows[at+a:at+a+b];at+=a+b
                teacher=q(views,hw)
                solo,extra=single(views[1])
                chunks['dual'].append(samples(teacher,hw,gt,teacher))
                chunks['student'].append(samples(solo,hw,gt,teacher,extra))
        print('assembled',min(start+96,len(files)),flush=True)
    return {key:np.vstack(value) for key,value in chunks.items()}

def fit(kind,rows):
    torch.manual_seed(1147)
    x=rows[:,:-8]
    mu=x.mean(0,dtype='d').astype('f')
    scale=1/x.std(0,dtype='d').clip(.02).astype('f')
    dev='cuda'
    x=torch.tensor(((x-mu)*scale).clip(-5,5),device=dev)
    y=torch.tensor(rows[:,-8:],device=dev)
    net=nn.Sequential(nn.Linear(x.size(1),32),nn.ReLU(),nn.Linear(32,24),nn.ReLU(),nn.Linear(24,6)).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    history=[]
    for epoch in range(12):
        losses=[]
        for ix in torch.randperm(len(x),device=dev).split(4096):
            z=net(x[ix]);t=y[ix]
            cls=F.binary_cross_entropy_with_logits(z[:,0],t[:,0])
            err=F.smooth_l1_loss(z[:,1:5],t[:,1:5],reduction='none').mean(1)
            reg=(err*t[:,6]).sum()/t[:,6].sum().clamp_min(1)
            gain=F.binary_cross_entropy_with_logits(z[:,5],t[:,5],reduction='none')
            active=t[:,6]*t[:,7]
            gate=(gain*active).sum()/active.sum().clamp_min(1)
            loss=cls+.8*reg+.2*gate
            opt.zero_grad(set_to_none=True)
            loss.backward();opt.step()
            losses.append(torch.stack([cls,reg,gate]).detach())
        history.append(torch.stack(losses).mean(0).cpu().tolist())
    path=CACHE/(kind+'.npz')
    np.savez(path,mu=mu,scale=scale,**{k:v.cpu().numpy() for k,v in net.state_dict().items()})
    return dict(n=len(x),matched=int(y[:,6].sum()),gate=int((y[:,6]*y[:,7]).sum()),params=sum(v.numel() for v in net.parameters()),loss=history,sha256=hashlib.sha256(path.read_bytes()).hexdigest())

if __name__=='__main__':
    torch.set_num_threads(3)
    result={k:fit(k,v) for k,v in prepare().items()}
    (CACHE/'training.json').write_text(json.dumps(result,indent=2))
    print(result)
