"""凌瞰 · 微小人员检测头

融合浅层 P2 与上采样后的 P3。质量监督只在训练时启用。
"""
import torch
from torch import nn
from torch.nn import functional as F

class MultiTask(nn.Module):
    def __init__(self,original):
        super().__init__()
        self.detail=original.detail
        self.context=original.context
        self.mix=original.mix[:2]
        prev=original.mix[2]
        def tower(indices):
            conv=nn.Conv2d(32,len(indices),1)
            with torch.no_grad():
                conv.weight.copy_(prev.weight[indices])
                conv.bias.copy_(prev.bias[indices])
            return conv
        self.person=tower([0,5])
        self.box=tower([1,2,3,4])
        self.reclass=nn.Sequential(nn.Conv2d(32,16,1),nn.SiLU(),nn.Conv2d(16,2,1))
        self.refine=nn.Sequential(nn.Conv2d(32,16,1),nn.SiLU(),nn.Conv2d(16,4,1))
        self.quality=nn.Sequential(nn.Conv2d(32,16,1),nn.SiLU(),nn.Conv2d(16,1,1))
        for branch in (self.reclass,self.refine):
            nn.init.zeros_(branch[-1].weight)
            nn.init.zeros_(branch[-1].bias)
    def forward(self,p1,p2,p3):
        x=self.mix(torch.cat((self.detail(p2),F.interpolate(self.context(p3),scale_factor=2.,mode='nearest')),1))
        c=self.person(x)+self.reclass(x)
        b=self.box(x)+self.refine(x)
        y=torch.cat([c[:,:1],b,c[:,1:]],1)
        if self.training:return torch.cat([y,self.quality(x)],1)
        return y
