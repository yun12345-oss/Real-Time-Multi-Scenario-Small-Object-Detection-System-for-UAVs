"""凌瞰 · 地面站会话

在工作线程调用检测器，管理日志、模拟遥测和帧时延。
"""
import csv,json,math,threading,subprocess as sp,collections
from datetime import datetime
from 图传接入与重连 import Link,ROOT,HERE,HIDE,cv2,np,now
import psutil

from 项目路径 import OUTPUT,VIDEO
RESULTS=OUTPUT/'地面站'

LABELS={'single':'全图检测','roi':'局部放大复检','flip':'翻转复检'}
REASONS={'simple':'画面常规','budget':'预算保护','interval':'控制复检频率','complex':'场景复杂','cluster':'小目标聚集','forced':'固定单路基线'}
def dump(path,x):
    path.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')

def resources(stop,callback):
    psutil.cpu_percent()
    while not stop.is_set():
        r=dict(cpu=psutil.cpu_percent())
        try:
            line=sp.check_output(['nvidia-smi','-i','0','--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu','--format=csv,noheader,nounits'],text=True,creationflags=HIDE,timeout=3)
            for k,v in zip(['gpu','vram','power','temp'],line.strip().split(',')):
                try:r[k]=float(v)
                except ValueError:pass
        except (OSError,sp.SubprocessError):pass
        callback(r)
        stop.wait(.85)

def telemetry(t):
    return dict(simulated=True,height_m=round(102+16*math.sin(t/15),1),
                speed_mps=round(7.2+1.7*math.sin(t/6),1),battery_pct=max(0,97-int(t/18)))

def load_model():
    from 场景判断与复检 import make_model
    m=make_model(True,'cuda',True,.35)
    m.warm()
    return m

def detect(model,im,budget):
    from 场景判断与复检 import scene,Policy
    if getattr(model,'station_budget',None)!=budget:
        model.policy=Policy(1000/(budget or 40))
        model.station_budget=budget
    start=now()
    if budget:
        z=model(im)
        s=model.info.copy();regions=model.rois
    else:
        z=super(type(model),model).__call__(im)
        s=dict(scene(im,z),action='single',reason='forced',added=0,removed=0)
        regions=[]
    rows=z[z[:,4]>=.35]
    s.update(budget=budget,ms=round(1000*(now()-start),3),model_ms=round(model.ms,3),
             people=int(sum(rows[:,5]==0)),vehicles=int(sum(rows[:,5]==1)),roi=regions)
    return rows,s

def paint(im,rows,s,heat=False):
    out=im.copy()
    h,w=out.shape[:2]
    if heat and len(rows):
        grid=np.zeros((6,8),np.float32)
        xy=(rows[:,:2]+rows[:,2:4])/2
        np.add.at(grid,(np.clip((xy[:,1]*6/h).astype(int),0,5),np.clip((xy[:,0]*8/w).astype(int),0,7)),1)
        v=cv2.resize(grid/max(1,grid.max()),(w,h))
        color=cv2.applyColorMap((v*255).astype('uint8'),cv2.COLORMAP_TURBO)
        cv2.addWeighted(out,.63,color,.37,0,out)
    for x,y,r,b,score,c in rows:
        cv2.rectangle(out,(round(x),round(y)),(round(r),round(b)),(112,247,102) if not c else (51,193,255),1 if b-y<22 else 2)
    for l,t,r,b in s['roi']:
        for x,dx in [(l,1),(r-1,-1)]:
            for y,dy in [(t,1),(b-1,-1)]:
                cv2.line(out,(x,y),(x+dx*40,y),(235,231,44),4)
                cv2.line(out,(x,y),(x,y+dy*40),(235,231,44),4)
    return out

def rate(q):
    a=list(q)
    return (len(a)-1)/max(.001,a[-1]-a[0]) if len(a)>1 else 0

def stats(values):
    if not values:return {}
    return dict(mean=round(float(np.mean(values)),2),p50=round(float(np.median(values)),2),
                p95=round(float(np.percentile(values,95)),2),p99=round(float(np.percentile(values,99)),2))

class Session:
    def __init__(self,source='demo',budget=40):
        self.source=source
        self.budget=budget
        self.stop=threading.Event()
        self.link=None
        self.output=RESULTS/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        self.output.mkdir(parents=True)
        self.status='载入 V11 引擎并预热…'
        self.sample={}
        self.frame=None
        self.error=None
        self.heat=False
        self.progress=''
        self.done=False
        self.report=[]
        self.monitor=None
    def start(self):
        self.thread=threading.Thread(target=self.run,daemon=True)
        self.thread.start()
    def run(self):
        try:
            model=load_model()
            self.monitor=threading.Thread(target=resources,args=(self.stop,lambda v:setattr(self,'sample',v)),daemon=True)
            self.monitor.start()
            if self.stop.is_set():return
            if self.source=='bench':self.benchmark(model)
            else:self.live(model)
        except Exception as e:
            import traceback
            self.error=str(e)
            (self.output/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
        finally:
            self.stop.set()
            if self.link:self.link.disconnect()
            if self.monitor:self.monitor.join(3)
            self.done=True
    def get_telemetry(self,elapsed):
        # Attach a device telemetry adapter here. Never invent readings for real streams.
        return telemetry(elapsed) if self.source=='demo' else None
    def live(self,m):
        self.status='连接视频源'
        l=self.link=Link(self.source)
        l.connect()
        fps=collections.deque(maxlen=51)
        ms=[];ages=[];delays=[];counts=collections.Counter()
        start=now();last=0
        with (self.output/'frames.jsonl').open('w',encoding='utf8') as log:
            while not self.stop.is_set():
                if l.error:break
                self.status=l.state
                packet=l.read_frame()
                if not packet:continue
                im,t,sid,tx=packet
                if last and t-last>1:fps.clear()
                last=t
                rows,s=detect(m,im,self.budget)
                out=paint(im,rows,s,self.heat)
                end=now();fps.append(end);ms.append(s['ms']);counts[s['action']]+=1
                s.update(n=len(ms),id=sid,t=round(end-start,3),received=l.received,skipped=l.skipped,
                         recovered=l.recovered,gaps=l.gaps,rx_fps=round(rate(l.rx.copy()),2),fps=round(rate(fps),2),
                         resource=self.sample,heat=self.heat,lag=None,age=None)
                if tx:
                    s.update(lag=round(1000*(t-tx),2),age=round(1000*(end-tx),2))
                    delays.append(s['lag']);ages.append(s['age'])
                tele=self.get_telemetry(end-start)
                if tele is not None:s.update(telemetry=tele)
                self.frame=(out,s)
                # Bound log volume during long live demonstrations.
                if len(ms)<=15000:
                    log.write(json.dumps(dict(**s,boxes=rows.round(3).tolist()),separators=(',',':'))+'\n')
                    if len(ms)%25==0:log.flush()
        dump(self.output/'summary.json',dict(frames=len(ms),received=l.received,sync_discarded=l.sync_drops,queue_skipped=l.skipped,
             reconnects=l.recovered,actions=counts,detect_ms=stats(ms),transport_ms=stats(delays),send_to_boxes_ms=stats(ages)))
        from 地面站实验报告 import session_report
        session_report(self.output,json.loads((self.output/'summary.json').read_text()))
        if l.error:raise RuntimeError('图传服务异常，请重新启动或选择本地视频。'+l.error)
    def benchmark(self,m):
        import torch
        self.status='计算预算对照 · 本机 GPU'
        gpu=torch.cuda.get_device_name(0)
        for budget in [0,25,40,60]:
            if self.stop.is_set():return
            times=[];entries=[];actions=collections.Counter()
            cap=cv2.VideoCapture(str(VIDEO))
            try:
                if not cap.isOpened():raise RuntimeError('找不到随包航拍样例')
                for i in range(150):
                    if self.stop.is_set():return
                    if not cap.grab():raise RuntimeError('对照样例不足 150 帧')
                    ok,im=cap.retrieve()
                    if not ok:raise RuntimeError('读取对照视频失败')
                    rows,s=detect(m,im,budget)
                    out=paint(im,rows,s)
                    times.append(s['ms']);actions[s['action']]+=1
                    s.update(n=len(times),id=i+1,resource=self.sample,fps=1000/np.mean(times[-30:]),rx_fps=0,heat=False)
                    entries.append(dict(frame=i,detect_ms=s['ms'],action=s['action'],**self.sample))
                    self.frame=(out,s)
                    self.progress=('固定单路' if not budget else f'{budget} ms')+f'   {len(times)} / 150'
            finally:cap.release()
            def avg(k):
                v=[a[k] for a in entries if k in a]
                return round(float(np.mean(v)),1) if v else None
            row=dict(budget=budget,frames=len(times),fps=round(1000*len(times)/sum(times),2),**stats(times),
                     under40_pct=round(100*np.mean(np.array(times)<=40),1),extra=len(times)-actions['single'],
                     gpu_pct=avg('gpu'),cpu_pct=avg('cpu'),vram_mib=avg('vram'),watts=avg('power'),temp_c=avg('temp'))
            self.report.append(row)
            with (self.output/f'timing_{budget}.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['frame','detect_ms','action','cpu','gpu','vram','power','temp'])
                w.writeheader();w.writerows(entries)
            dump(self.output/'benchmark.json',dict(gpu=gpu,results=self.report))
            from 地面站实验报告 import write
            write(self.output,gpu,self.report)
        self.progress='四组对照完成'
