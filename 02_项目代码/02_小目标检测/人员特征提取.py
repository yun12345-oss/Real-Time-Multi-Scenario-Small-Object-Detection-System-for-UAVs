"""凌瞰 · 人员特征提取

投影低层纹理与深层语义，构造高分辨率的人员预测分支。
"""
import torch
from torch import nn
from torch.nn import functional as F

def conv(i,o,k=1):
    return nn.Sequential(nn.Conv2d(i,o,k,padding=k//2,bias=False),nn.BatchNorm2d(o),nn.SiLU())

class People(nn.Module):
    def __init__(self):
        super().__init__()
        self.detail=conv(256,24)
        self.context=nn.Sequential(conv(256,64,3),conv(64,48))
        self.mix=nn.Sequential(conv(72,48,3),conv(48,32,3),nn.Conv2d(32,6,1))
        self.mix[-1].bias.data[0]=-4.3
    def forward(self,d,c):
        f=torch.cat([self.detail(d),F.interpolate(self.context(c),scale_factor=2.,mode='nearest')],1)
        return self.mix(f)

def features(net,x):
    # 与 YOLO 的前向图保持一致，训练时只执行到 neck P3
    saved=[]
    for m in net.model:
        if m.f!=-1:
            x=saved[m.f] if isinstance(m.f,int) else [x if j==-1 else saved[j] for j in m.f]
        x=m(x)
        saved.append(x if m.i in net.save or m.i==2 else None)
        if m.i==16:return saved[2],x

class Dual(nn.Module):
    def __init__(self,net,pt):
        super().__init__()
        self.net=net
        self.head=People()
        self.head.load_state_dict(torch.load(pt,map_location='cpu',weights_only=True))
        self.head.eval()
        for mod in self.head.modules():
            if isinstance(mod,nn.Sequential) and isinstance(mod[0],nn.Conv2d) and isinstance(mod[1],nn.BatchNorm2d):
                mod[0]=torch.nn.utils.fuse_conv_bn_eval(mod[0],mod[1])
                mod[1]=nn.Identity()
    def forward(self,x):
        saved=[]
        for m in self.net.model:
            if m.f!=-1:
                x=saved[m.f] if isinstance(m.f,int) else [x if j==-1 else saved[j] for j in m.f]
            x=m(x)
            saved.append(x if m.i in self.net.save or m.i==2 else None)
        return ((x[0],self.head(saved[2],saved[16])),)

def decode(out,cut=.025):
    prob=out[0].float().sigmoid()
    mask=(prob>=F.max_pool2d(prob[None],3,1,1)[0])&(prob>cut)
    y,x=mask.nonzero(as_tuple=True)
    vals=out[:,y,x].T.float()
    xy=(torch.stack((x,y),1)+.5+vals[:,1:3].clamp(-1,1))*4
    wh=vals[:,3:5].clamp(-3,2).exp()*vals.new_tensor([12,24])
    return torch.cat((xy-wh/2,xy+wh/2,prob[y,x,None],(vals[:,5:6]>0).float()),1)
