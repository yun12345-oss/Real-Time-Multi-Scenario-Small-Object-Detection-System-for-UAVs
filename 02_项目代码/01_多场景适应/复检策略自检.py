"""凌瞰 · 复检策略自检

用构造样例验证调度、坐标还原、同类抑制和弱框复核。
"""
import numpy as np
from 场景判断与复检 import Policy,scene,supplement
im=np.random.default_rng(0).integers(0,255,(720,1280,3),dtype=np.uint8)
p=np.array([[1000+10*i,520,1006+10*i,530,.8,0] for i in range(11)],np.float32)
def simulate(s,cost):
    scheduler=Policy()
    actions=[]
    for _ in range(60):
        a,_=scheduler.choose(s,cost)
        if a!='single':scheduler.update(26)
        actions.append(a)
    return actions
s=scene(im,p)
assert s['window'][0]<=1000<s['window'][2]
assert 'roi' in simulate(s,26)
assert set(simulate(s,43))=={'single'}
assert set(simulate(scene(im,p[:0]),26))=={'single'}
assert 'flip' in simulate(scene(im*0,p[:0]),26)
a=np.array([[100,20,106,30,.92,0],[100,20,106,30,.88,1],[0,20,6,30,.95,0],[120,20,126,30,.9,0]],np.float32)
q,n=supplement(p[:1],a,[900,500,1200,700],im.shape[:2],.35)
assert n==2 and len(q)==3 and np.any(q[:,0]==1020)
print('policy, timing, remapping, clipping, class-aware suppression OK')

weak=p[:1].copy()
weak[:,4]=.46
assert len(supplement(weak,a[:0],[900,500,1200,700],im.shape[:2],.35)[0])==0
assert len(supplement(weak,a[:1],[900,500,1200,700],im.shape[:2],.35)[0])==1
print('weak confirmation OK')
