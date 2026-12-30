"""凌瞰 · 双检测头联合训练

局部解冻主干，将主检测损失与 0.32 倍 P2 辅助损失联合优化。
"""
from 微小人员检测头 import MultiTask
from pathlib import Path
import torch,cv2,json,sys,time,math,os
from torch.nn import functional as F
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
from 双检测头网络 import create,binary
from 分层裁片与目标分配 import Crops,batch
from 项目路径 import DEMO as D, OUTPUT
R=OUTPUT/'训练记录'
R.mkdir(parents=True,exist_ok=True)
def stream(ds,b):
    with ThreadPoolExecutor(4) as pool:
        q=deque()
        for i in range(0,len(ds),b):
            q.append([pool.submit(ds.__getitem__,k) for k in range(i,i+b)])
            if len(q)>=6:yield batch([r.result() for r in q.popleft()])
        while q:yield batch([r.result() for r in q.popleft()])


class ProtectedBCE:
    def __call__(self,logits,labels):
        y=self.target
        raw=F.binary_cross_entropy_with_logits(logits,labels,reduction='none')
        safe=torch.cat([(-F.max_pool2d(-y[:,8:9],j,j)).flatten(1) for j in (2,4,8)],1)
        valid=torch.maximum(safe[:,:,None],(labels>0).float())
        return raw*valid*y[:,None,9:11,0,0]

def dense(z,y):
    t=y[:,0]
    p=z[:,0].sigmoid()
    weight=1+.45*(y[:,4]<math.log(16/24)).float()
    pos=(1-p).square()*F.softplus(-z[:,0])*t*weight
    neg=p.square()*F.softplus(z[:,0])*(t==0)*y[:,6]*y[:,9]
    reg=F.smooth_l1_loss(z[:,1:5],y[:,1:5],reduction='none',beta=.2).sum(1)
    sub=F.binary_cross_entropy_with_logits(z[:,5],y[:,5],reduction='none')*y[:,10]
    def dims(q):
        return q[:,3:5].clamp(-5,5).exp()*q.new_tensor([12,24]).view(1,2,1,1)
    a,b=dims(z),dims(y)
    side=torch.minimum(torch.minimum(a,b),.5*(a+b)-(z[:,1:3]-y[:,1:3]).abs()*4)
    inter=side.clamp_min(0).prod(1)
    iou=inter/(a.prod(1)+b.prod(1)-inter).clamp_min(.01)
    q=F.binary_cross_entropy_with_logits(z[:,6],iou.detach(),reduction='none')
    return ((pos+neg).sum()+((reg*2+.25*sub+.25*q+.35*(1-iou))*t*weight).sum())/t.sum().clamp_min(3)
def train(work):
    from ultralytics.utils.loss import v8DetectionLoss
    torch.manual_seed(8787);torch.set_num_threads(4);cv2.setNumThreads(1)
    b=4;ds=Crops(work);steps=len(ds)//b
    variant='v9'
    run=work/'v9';run.mkdir(exist_ok=True,parents=True)
    model=binary(create(4))
    model.load_state_dict(torch.load(D/'v6b_best.pt',map_location='cpu',weights_only=True)['model'])
    model.head=MultiTask(model.head)
    model.requires_grad_(False).train()
    head=model.base.model[-1]
    parts=[model.base.model[6:11],model.base.model[11:17],head.cv2[0],head.cv3[0],
           torch.nn.ModuleList([model.head.detail,model.head.context,model.head.mix,model.head.person,model.head.box]),
           torch.nn.ModuleList([model.head.reclass,model.head.refine,model.head.quality])]
    for m in parts:m.requires_grad_(True)
    for m in model.modules():
        if isinstance(m,torch.nn.BatchNorm2d):m.eval()
    model=model.cuda().to(memory_format=torch.channels_last)
    model.base.args=SimpleNamespace(box=7.5,cls=.5,dfl=1.5)
    criterion=v8DetectionLoss(model.base);criterion.bce=ProtectedBCE()
    ema=deepcopy(model).eval().requires_grad_(False)
    live=[p for p in model.parameters() if p.requires_grad]
    avg=[v for v,p in zip(ema.parameters(),model.parameters()) if p.requires_grad]
    lrs=[.000008,.000014,.000029,.000019,.000063,.00065]
    opt=torch.optim.AdamW([dict(params=m.parameters(),lr=lr) for m,lr in zip(parts,lrs)],weight_decay=.0005,fused=True)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,lrs,total_steps=steps,pct_start=.10)
    sc=torch.amp.GradScaler('cuda',init_scale=128)
    state=dict(variant=variant,seed=8787,steps=steps,batch=b,lrs=lrs,trainable=sum(p.numel() for p in live),
               skipped=0,counts=[0]*10,history=[])
    print('start',variant,state['trainable'],flush=True)
    st=time.time()
    for i,(im,y,gt,count) in enumerate(stream(ds,b),1):
        x=im.cuda().permute(0,3,1,2).float()/255
        y=y.cuda().permute(0,3,1,2);criterion.bce.target=y
        gt={k:v.cuda() for k,v in gt.items()}
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda'):
            det,aux=model(x)
            primary=criterion(det,gt)[0].sum()/b
        aux_loss=dense(aux.float(),y)
        loss=primary+.32*aux_loss
        if not torch.isfinite(loss):raise FloatingPointError(i)
        sc.scale(loss).backward();sc.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(live,10.)
        old=sc.get_scale();sc.step(opt);sc.update()
        if sc.get_scale()>=old:
            sch.step()
            with torch.no_grad():torch._foreach_lerp_(avg,live,max(.02,2/(i+2)))
        else:state['skipped']+=1
        state['counts']=(count+state['counts']).tolist()
        
        if i in (1,10) or i%60==0:
            rec=[i,round(primary.item(),5),round(aux_loss.item(),5),round(time.time()-st,2)]
            state['history'].append(rec)
            print(variant,rec,flush=True)

        if i in (500,1200,2000):
            a=run/f'step{i}.pt'
            torch.save(dict(stride=4,binary=True,v9=True,step=i,model={k:v.detach().half().cpu() for k,v in ema.state_dict().items()}),a.with_suffix('.tmp'))
            a.with_suffix('.tmp').replace(a)
            (R/f'train_{variant}.json').write_text(json.dumps(state,indent=2))
            print('saved',i,state['counts'],flush=True)
if __name__=='__main__':train(Path(sys.argv[1]))
