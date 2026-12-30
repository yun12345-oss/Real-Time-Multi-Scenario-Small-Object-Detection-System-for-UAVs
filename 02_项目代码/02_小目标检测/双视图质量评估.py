"""凌瞰 · 双视图质量评估

运行固定的质量模型，合并原图与翻转图预测。
"""
import ctypes as ct, numpy as np, hashlib, json,time
import torch,os
from 融合算子接口 import lib,arr,D
from 双视图匹配 import group,scored,mix
from 教师候选提取 import trace
from 图像上传与多视图 import System as Original
from 视图组合配置 import load_cfg

dbl=np.ctypeslib.ndpointer(dtype=np.float64,ndim=2,flags='C_CONTIGUOUS')
lib.infer_trees.argtypes=[arr,ct.c_int,ct.c_int,dbl,ct.c_int,ct.c_int,dbl]
lib.infer_trees.restype=None

def compiled():
    if os.getenv('LINGKAN_PORTABLE'):return None
    path=D/('quality_trees.dll' if os.name=='nt' else 'quality_trees.so')
    index=D/'compiled.json'
    if not path.exists() or not index.exists():return None
    sums=json.loads(index.read_text())
    if path.name not in sums:return None
    for name,v in sums.items():
        if hashlib.sha256((D/name).read_bytes()).hexdigest()!=v:return None
    mod=ct.CDLL(str(path))
    for key in ('person','vehicle','edge'):
        fun=getattr(mod,key)
        fun.argtypes=[arr,ct.c_int,ct.c_int,dbl]
        fun.restype=None
    return mod

class Forest:
    def __init__(self,files,hashes):
        import lightgbm as lgb
        self.fast=None
        self.models=[]
        for name in files:
            p=D/name
            if hashlib.sha256(p.read_bytes()).hexdigest()!=hashes[name]:raise ValueError(name)
            self.models.append(lgb.Booster(model_str=p.read_text(encoding='utf8')))
        self.sigmoid=self.models[0].dump_model()["objective"].startswith("binary")
        self.width=max(t.num_feature() for t in self.models)
        self.count=sum(t.num_trees() for t in self.models)
        nodes=[None]*self.count
        def add(node,id,col):
            if 'leaf_value' in node:
                nodes[id]=[-1,node['leaf_value'],col,0]
                return
            if node['decision_type']!='<=' or node['missing_type']=='Zero':raise ValueError('unsupported split')
            left=len(nodes);nodes.extend([None,None])
            nodes[id]=[node['split_feature'],node['threshold'],left,left+1]
            add(node['left_child'],left,col);add(node['right_child'],left+1,col)
        k=0
        for col,t in enumerate(self.models):
            for tree in t.dump_model()['tree_info']:
                add(tree['tree_structure'],k,col);k+=1
        self.nodes=np.array(nodes,'d')
    def __call__(self,x):
        if x.shape[1]<self.width or not np.isfinite(x).all():raise ValueError('Invalid features')
        x=np.ascontiguousarray(x,dtype='f')
        out=np.zeros((len(x),len(self.models)),'d')
        if self.fast is None:lib.infer_trees(x,len(x),x.shape[1],self.nodes,self.count,out.shape[1],out)
        else:self.fast(x,len(x),x.shape[1],out)
        if self.sigmoid:out[:,0]=1/(1+np.exp(-out[:,0]))
        return out
    def check(self,x):
        if not len(x):return
        real=self(x)
        for j,m in enumerate(self.models):
            ref=m.predict(x[:,:m.num_feature()],num_threads=1)
            np.testing.assert_allclose(real[:,j],ref,atol=1.e-10,rtol=1.e-10)
class Quality:
    def __init__(self):
        c=json.loads((D/'v8.json').read_text())
        self.ids=c['ids'];self.alpha=c['alpha'];self.cfg=c
        self.rank_ms=0
        self.reg=c['coord'] in ('residual','both_coords')
        self.person=Forest(['person8.txt'],c['hashes'])
        self.vehicle=Forest(['pair1.txt'],load_cfg()['hashes'])
        self.edge=Forest([f'edge{i}.txt' for i in range(4)],c['hashes']) if self.reg else None
        self.native=compiled()
        if self.native:
            self.person.fast=self.native.person
            self.vehicle.fast=self.native.vehicle
            if self.edge:self.edge.fast=self.native.edge
    def __call__(self,views,hw,verify=False):
        det,base,f,gain,move=group(views,hw)
        c=self.cfg;n=len(f)
        # Keep all 66 input columns available to the optional edge models.
        x=scored(det,f,gain,c['gain'],True)
        if verify:
            self.person.check(x);self.vehicle.check(base[n:])
            if self.edge:self.edge.check(f)
        st=time.perf_counter()
        pred=self.person(x)
        veh=self.vehicle(base[n:])
        if self.edge:reg=self.edge(f)

        det[:n,4]=mix(x[:,0],pred[:,0],self.alpha)
        det[n:,4]=mix(det[n:,4],veh[:,0],.5)
        if self.reg:
            wh=(det[:n,2:4]-det[:n,:2]).clip(1)
            det[:n,:4]+=reg.clip(-.12,.12)*np.tile(wh,(1,2))
        self.rank_ms=1000*(time.perf_counter()-st)
        if c['coord'] in ('uncertainty','both_coords'):det[:n,:4]+=move
        if c['coord']!='none':
            det[:n,0:4:2]=det[:n,0:4:2].clip(0,hw[1])
            det[:n,1:4:2]=det[:n,1:4:2].clip(0,hw[0])
            det=det[(det[:,2]>det[:,0])&(det[:,3]>det[:,1])]
        return det[np.argsort(-det[:,4],kind='stable')]

class System(Original):
    def __init__(self,mode='v8',engine=True,device='cuda',guard=True):
        self.trial=(mode=='trial')
        super().__init__('pair' if mode in ('v8','trial') else mode,engine,device,guard)
        self.mode=mode
        if mode in ('v8','trial'):self.combine=Quality()
    @torch.inference_mode()
    def __call__(self,im):
        if self.mode not in ('v8','trial'):return super().__call__(im)
        self.last=trace(self,im)
        out=self.combine(self.last,im.shape[:2])
        self.ms=sum(self.forward_ms)+self.combine.rank_ms
        self.graph=True if all(m.graph is not None for m in self.mods.values()) else None
        return out
