"""凌瞰 · 推理流水线

载入权重，执行模型前向图重放，解码教师模型的原始输出。
"""
import os,time,hashlib,json
from pathlib import Path
import torch,numpy as np,cv2
from torch.nn import functional as F
from torchvision.ops import nms,box_iou
from 双检测头网络 import create,binary,slim
from 运动拖影恢复 import guarded

def load_model(path,device):
    p=torch.load(path,map_location='cpu',weights_only=True)
    m=create(p['stride'])
    if p.get('binary'):binary(m)
    if p.get('slim'):slim(m)
    if p.get('v9'):
        from 微小人员检测头 import MultiTask
        m.head=MultiTask(m.head)
    m.load_state_dict(p['model'])
    m.eval()
    m.base.fuse(verbose=False)
    for mod in m.head.modules():
        if isinstance(mod,torch.nn.Sequential) and isinstance(mod[0],torch.nn.Conv2d) and isinstance(mod[1],torch.nn.BatchNorm2d):
            mod[0]=torch.nn.utils.fuse_conv_bn_eval(mod[0],mod[1])
            mod[1]=torch.nn.Identity()
    return m.to(device)

class Pipeline:
    def __init__(self,weights,shape,engine=None,mix=.5,guard=False,device=None):
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.half=self.device=='cuda'
        self.engine=engine
        self.fixed=tuple(shape)
        self.mix=mix
        self.guard=guard
        self.graph=None
        self.rois=[]
        self.capture=False
        self.multi=self.flip=False
        if engine:
            from 推理引擎 import Engine
            meta=json.loads(Path(engine).with_suffix('.json').read_text())
            sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
            if sha(weights)!=meta['base'] or sha(engine)!=meta['engine']:raise ValueError('模型或引擎指纹不一致')
            self.net=Engine(engine)
            if self.net.shape!=(1,3,*self.fixed):raise ValueError('请使用与引擎一致的尺寸')
        else:
            self.net=load_model(weights,self.device)
            if self.half:self.net.half().to(memory_format=torch.channels_last)
    def accelerate(self):self.capture=self.half and not os.getenv('LINGKAN_NO_GRAPH')
    def sync(self):
        if self.half:torch.cuda.synchronize()
    def forward(self,x):
        if self.capture and self.graph is None:
            try:
                stream=torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                buf=x.clone()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):self.net(buf)
                torch.cuda.current_stream().wait_stream(stream)
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=stream):y=self.net(buf)
                self.graph=buf,g,y
            except RuntimeError as e:
                print('CUDA graph fallback',e,flush=True)
                self.capture=False
        if self.graph is None:return self.net(x)
        buf,g,y=self.graph
        buf.copy_(x)
        g.replay()
        return y

    @torch.inference_mode()
    def raw(self,im):
        return self.run_tensor(*self.prepare(im))

    @torch.inference_mode()
    def prepare(self,im):
        if self.guard:im=guarded(im)
        h,w=im.shape[:2]
        H,W=self.fixed
        scale=min(H/h,W/w)
        a,b=round(h*scale),round(w*scale)
        t,l=(H-a)//2,(W-b)//2
        x=torch.from_numpy(np.ascontiguousarray(im)).to(self.device).permute(2,0,1).flip(0).unsqueeze(0)
        x=x.half() if self.half else x.float()
        if (h,w)!=(a,b):x=F.interpolate(x,(a,b),mode='bilinear',align_corners=False)
        x=F.pad(x,(l,W-b-l,t,H-a-t),value=114).mul_(1/255)
        if self.engine:x=x.contiguous()
        return x,(l,t,scale,h,w)

    @torch.inference_mode()
    def run_tensor(self,x,meta):
        self.sync()
        start=time.perf_counter()
        y=self.forward(x)
        self.sync()
        self.ms=(time.perf_counter()-start)*1000
        if self.engine:y=y[0]
        return y,meta

    @torch.inference_mode()
    def proposals(self,raw):
        (main,aux),meta=raw
        o=main[0]
        prob,cl=o[4:].max(0)
        if o.shape[0]==6:
            # Maintain original class slots for the main-category adapter.
            cl=cl*3
        else:
            prob=torch.where(cl<2,o[4:6].sum(0),torch.where(((cl>=3)&(cl<=5))|(cl==8),o[7:10].sum(0)+o[12],prob))
        prob=prob.masked_fill(cl>=10,0).clamp_max(.9995)
        s,ix=prob.topk(min(5000,prob.numel()))
        c=cl[ix].float()
        bb=o[:4,ix].T.float()
        xy,hw=bb[:,:2],bb[:,2:]*.5
        boxes=torch.cat((xy-hw,xy+hw),1)
        keep=nms(boxes+c[:,None]*8192,s.float(),.55)[:500]
        main=torch.cat((boxes[keep],s[keep,None].float(),c[keep,None]),1)
        # 使用框重叠消除重复，允许相邻中心同时保留
        u=aux[0]
        H,W=u.shape[-2:]
        stride=self.fixed[1]//W
        z,pos=u[0].flatten().topk(min(1000,H*W))
        a=u.flatten(1)[:,pos].T.float()
        xy=(torch.stack((pos%W,pos//W),1)+.5+a[:,1:3].clamp(-1.5,1.5))*stride
        wh=a[:,3:5].clamp(-3,2).exp()
        wh[:,0]*=6;wh[:,1]*=12
        b=torch.cat((xy-wh,xy+wh),1)
        sc=z.float().sigmoid().square()
        k=nms(b,sc,.50)[:320]
        ext=torch.cat((b[k],sc[k,None],(a[k,5:6]>0).float()),1)
        return main,ext,meta

    @torch.inference_mode()
    def finish(self,proposals,mix=None,cal=None,group_gpu=False,trace=False):
        main,extra,(l,t,scale,h,w)=proposals
        beta=self.mix if mix is None else mix
        if beta:
            iou=box_iou(main[:,:4],extra[:,:4]).masked_fill((main[:,5]>=2)[:,None],0)
            val,ix=iou.max(1)
            chosen=extra[ix]
            sc=chosen[:,4]*(val>.40)
            alpha=(beta*sc/(main[:,4]+sc).clamp_min(.01)*(val>.55))[:,None]
            a=main.clone()
            a[:,:4]+=alpha*(chosen[:,:4]-a[:,:4])
            a[:,4]+=beta*(1-main[:,4])*sc
            b=extra.clone()
            cal=cal or getattr(self,'cal','legacy')
            if cal=='legacy':
                b[:,4]*=beta*(iou.max(0).values<=.45)
            else:
                # The quality of a standalone detection is independent of the box blending gain.
                raw=extra[:,4].sqrt().clamp(.0001,.9999)
                small=(b[:,3]-b[:,1])<20
                if cal=='direct':score=extra[:,4]
                elif cal=='scale':score=extra[:,4]*torch.where(small,.90,.55)
                elif cal=='logit':score=torch.sigmoid((torch.logit(raw)-.8)*2.5)
                else:raise ValueError(cal)
                b[:,4]=score*(iou.max(0).values<=.45)
            if trace:
                # Append independent-P2 flag, raw head scores, IoU and normalized offsets.
                # Never use these attributes in per-view NMS.
                wh=(main[:,2:4]-main[:,:2]).clamp_min(1)
                diff=(chosen[:,:4]-main[:,:4])
                delta=torch.cat(((diff[:,:2]+diff[:,2:])*.5/wh,
                                 (diff[:,2:]-diff[:,:2])/wh),1).clamp(-2,2)
                meta_a=torch.cat((torch.zeros_like(val[:,None]),main[:,4:5],
                                  chosen[:,4:5]*(val[:,None]>.1),val[:,None],delta*(val[:,None]>.1)),1)
                meta_b=torch.zeros((len(b),8),device=b.device,dtype=b.dtype)
                meta_b[:,0]=1
                meta_b[:,2]=extra[:,4]
                meta_b[:,3]=iou.max(0).values
                a=torch.cat((a,meta_a),1)
                b=torch.cat((b,meta_b),1)
            main=torch.cat((a,b))
        kept=nms(main[:,:4]+main[:,5:6]*8192,main[:,4],.55)[:500]
        r=main[kept]
        r[:,0:4:2].sub_(l).div_(scale).clamp_(0,w)
        r[:,1:4:2].sub_(t).div_(scale).clamp_(0,h)
        if group_gpu:
            # Map the two person prototypes to a common class before the final GPU NMS.
            # All supported deployment weights have two output groups.
            r[:,5]=(r[:,5]>=2).to(r.dtype)
            k=nms(r[:,:4]+r[:,5:6]*10000,r[:,4],.55)
            r=r[k]
        # 单次小张量回传，保留原十类接口
        out=r.cpu().numpy()
        # Retain weak independent P2 proposals until the gain has been applied.
        floor=np.where(out[:,6]>0,.00125,.005) if trace else .005
        return out[(out[:,4]>=floor)&(out[:,2]>out[:,0])&(out[:,3]>out[:,1])]
    def __call__(self,im):return self.finish(self.proposals(self.raw(im)))
    @torch.inference_mode()
    def benchmark(self,n=200):
        x=torch.rand(1,3,*self.fixed,device=self.device,dtype=torch.float16 if self.half else torch.float32)
        if not self.engine:x=x.contiguous(memory_format=torch.channels_last)
        self.accelerate()
        for i in range(30):self.forward(x)
        self.sync()
        vals=[]
        for i in range(n):
            t=time.perf_counter()
            self.forward(x);self.sync()
            vals.append((time.perf_counter()-t)*1000)
        return dict(n=n,h=self.fixed[0],w=self.fixed[1],mean_ms=np.mean(vals),fps=1000/np.mean(vals),p95_ms=np.percentile(vals,95),graph=self.graph is not None)
