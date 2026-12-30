"""凌瞰 · 双检测头网络

共享 YOLO11m 的特征，用 LogSumExp 汇总人车类别，为 P2 分支保留浅层特征。
"""
from 人员特征提取 import People,conv
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path
class Fine(People):
    def __init__(self,stride):
        super().__init__()
        self.stride=stride
        if stride==2:
            self.early=conv(64,8)
            self.refine=nn.Sequential(conv(24,16,3),nn.Conv2d(16,6,1))
            self.up=nn.Conv2d(32,16,1)
            nn.init.zeros_(self.refine[-1].weight)
            nn.init.zeros_(self.refine[-1].bias)
    def forward(self,p1,p2,p3):
        x=torch.cat((self.detail(p2),F.interpolate(self.context(p3),scale_factor=2.,mode='nearest')),1)
        x=self.mix[1](self.mix[0](x))
        y=self.mix[-1](x)
        if self.stride==2:
            a=F.interpolate(self.up(x),scale_factor=2.,mode='nearest')
            t=self.refine(torch.cat((self.early(p1),a),1))
            y=F.interpolate(y,scale_factor=2.,mode='bilinear',align_corners=False)
            y=torch.cat((y[:,:1]-1.35,y[:,1:3]*2,y[:,3:]),1)+t
        return y

class Full(nn.Module):
    def __init__(self,base,head):
        super().__init__()
        self.base,self.head=base,head
    def forward(self,x):
        v=[]
        for m in self.base.model:
            if m.f!=-1:x=v[m.f] if isinstance(m.f,int) else [x if j==-1 else v[j] for j in m.f]
            x=m(x)
            v.append(x if m.i in self.base.save or m.i in (0,2,16) else None)
        return (x if self.training else x[0],self.head(v[0],v[2],v[16]))
class TwoLogits(nn.Module):
    """Two-class head with two person and four vehicle prototypes per location."""
    def __init__(self,old):
        super().__init__()
        self.prototypes=nn.Conv2d(old.in_channels,6,1)
        ix=[0,1,3,4,5,8]
        with torch.no_grad():
            self.prototypes.weight.copy_(old.weight[ix])
            self.prototypes.bias.copy_(old.bias[ix])
    def forward(self,x):
        z=self.prototypes(x).float()
        return torch.cat([torch.logsumexp(z[:,:2],1,keepdim=True),
                          torch.logsumexp(z[:,2:],1,keepdim=True)],1).to(x.dtype)

def binary(model):
    h=model.base.model[-1]
    assert h.nc==11
    for level in h.cv3:level[-1]=TwoLogits(level[-1])
    h.nc=2
    h.no=h.reg_max*4+2
    model.base.names={0:'person',1:'vehicle'}
    model.base.nc=2
    return model

def create(stride):
    from ultralytics import YOLO
    from 项目路径 import DEMO as home
    b=YOLO(str(home/'flight.pt'),task='detect').model.float().requires_grad_(True)
    b.model[-1].dfl.requires_grad_(False)
    h=Fine(stride)
    h.load_state_dict(torch.load(home/'people.pt',map_location='cpu',weights_only=True),strict=False)
    return Full(b,h)


def slim(model,prune=False):
    # Structured selection in the stride-4 mixing block, 48/32 -> 32/24.
    old=model.head.mix
    new=nn.Sequential(conv(72,32,3),conv(32,24,3),nn.Conv2d(24,6,1))
    if prune:
        with torch.no_grad():
            inputs=torch.arange(72)
            for j,n in enumerate([32,24]):
                bn=old[j][1]
                following=old[j+1][0] if j==0 else old[2]
                signal=(bn.weight.square()+bn.bias.square()).sqrt()
                impact=following.weight.square().sum((0,2,3)).sqrt()
                keep=(signal*impact).topk(n).indices.sort().values
                new[j][0].weight.copy_(old[j][0].weight[keep][:,inputs])
                for k,v in new[j][1].state_dict().items():
                    a=bn.state_dict()[k]
                    v.copy_(a[keep] if a.ndim else a)
                inputs=keep
            new[2].weight.copy_(old[2].weight[:,inputs])
            new[2].bias.copy_(old[2].bias)
    model.head.mix=new
    return model
