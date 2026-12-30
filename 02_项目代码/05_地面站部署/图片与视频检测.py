"""凌瞰 · 图片与视频检测

提供界面与批处理入口，输出标框结果、逐帧记录、目标表与统计摘要。
"""
import argparse,json,csv,threading,queue,time,os
from datetime import datetime,timezone
from pathlib import Path
from collections import Counter
import cv2,numpy as np
from 实时检测主流程 import System, DEMO
from 人车类别映射 import merge,MAIN,NAMES
from 标注与天气增强 import read
cv2.setNumThreads(3)
DEFAULT='student'
from 项目路径 import OUTPUT,VIDEO,ROOT
HOME=OUTPUT
COLORS=[(98,240,79),(25,187,255),(255,195,70)]
def annotate(frame,rows,names):
    out=frame.copy()
    for x,y,r,b,score,c in rows[::-1]:
        c=int(c)
        col=COLORS[c if names==MAIN else [0,0,2,1,1,1,2,2,1,2][c]]
        x,y,r,b=map(round,(x,y,r,b))
        cv2.rectangle(out,(x,y),(r,b),col,2,cv2.LINE_AA)
        label=f'{names[c]} {score:.2f}'
        pos=max(16,y)
        width=cv2.getTextSize(label,0,.40,1)[0][0]+5
        if len(rows)<45 or r-x>=55:
            x=min(x,max(0,out.shape[1]-width))
            cv2.rectangle(out,(x,pos-16),(x+width,pos),col,-1)
            cv2.putText(out,label,(x+2,pos-4),0,.40,(12,24,33),1,cv2.LINE_AA)
    return out

def process(src,conf=.35,folder=HOME/'文件检测',show=None,stop=None,limit=0,
            profile='auto',mode=DEFAULT,temporal=False,deblur=True):
    """单线程推理和单线程有序输出。队列满时等待，绝不丢弃文件帧。"""
    from concurrent.futures import ThreadPoolExecutor
    from collections import deque
    if not .005<=conf<=1:raise ValueError('置信度范围为 0.005 到 1')
    src=str(src)
    live=src.isdigit() or '://' in src
    still=not live and Path(src).suffix.lower() in ['.jpg','.jpeg','.bmp','.png','.webp']
    begin=time.perf_counter()
    from 视频时序关联 import Temporal
    import torch
    if profile=='auto':
        profile=('trt' if os.getenv('LINGKAN_TRT') else 'torch') if torch.cuda.is_available() else 'cpu'
    if profile=='trt' and not torch.cuda.is_available():raise ValueError('TensorRT 需要本机 NVIDIA GPU')
    if profile!='trt' and mode!='single':
        raise ValueError('V11 三个运行模式均需 TensorRT。可选 --mode single --profile cpu 进行兼容演示。')
    tracker=Temporal() if temporal and not still else None
    if mode=='adaptive':
        from 场景判断与复检 import make_model
        model=make_model(profile=='trt','cuda',deblur,conf)
    else:model=System(mode,profile=='trt',device='cpu' if profile=='cpu' or not torch.cuda.is_available() else 'cuda',guard=deblur)
    names=MAIN
    dest=Path(folder)/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    dest.mkdir(parents=True)
    cap=writer=None
    n=0
    ts=[]
    decisions=Counter()
    latencies=[]
    init=time.perf_counter()
    warmup=getattr(model,'new',False) and not still
    if warmup:model.warm()
    start=time.perf_counter()
    try:
        if not still:
            cap=cv2.VideoCapture(int(src) if src.isdigit() else src)
            if not cap.isOpened():raise OSError('无法打开视频，请检查路径或流地址')
            fps=cap.get(cv2.CAP_PROP_FPS)
            if not 0<fps<=240:fps=25
            if live:cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
        with (dest/'frames.jsonl').open('w',encoding='utf8') as js,(dest/'objects.csv').open('w',encoding='utf-8-sig',newline='') as cf:
            tab=csv.writer(cf)
            tab.writerow('frame time_ms utc class confidence x1 y1 x2 y2'.split())
            overlap=not still
            def save(i,im,raw,stamp,utc,ms,rois,info):
                nonlocal writer
                h,w=im.shape[:2]

                rows=raw
                rows=tracker.apply(im,rows,conf) if tracker else rows[rows[:,4]>=conf]
                out=annotate(im,rows,names)
                if info:
                    from 场景判断与复检 import overlay
                    overlay(out,rows,info,rois)
                objects=[]
                for x,y,r,b,score,c in rows:
                    box=[round(float(v),2) for v in (x,y,r,b)]
                    label=names[int(c)]
                    score=round(float(score),5)
                    objects.append(dict(label=label,confidence=score,xyxy=box,associated=bool(tracker and score<conf)))
                    tab.writerow([i,round(stamp,3),utc,label,score,*box])
                js.write(json.dumps(dict(frame=i,time_ms=round(stamp,3),utc=utc,width=w,height=h,
                    infer_ms=round(ms,3),tiles=rois,policy=info,objects=objects))+'\n')
                if still:cv2.imencode('.jpg',out)[1].tofile(dest/'result.jpg')
                else:
                    if writer is None:
                        writer=cv2.VideoWriter(str(dest/'result.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
                        if not writer.isOpened():raise OSError('MP4 编码器不可用')
                    writer.write(out)
                if show:
                    counts=Counter(v['label'] for v in objects)
                    show(out,(dict(single='全图',roi='局部复检',flip='翻转复检')[info['action']]+'  ' if info else '')+f'第 {i+1} 帧    推理 {ms:.1f} ms    目标 {len(rows)}    '+ '   '.join(f'{k} {v}' for k,v in counts.most_common(4)))
            with ThreadPoolExecutor(max_workers=1) as pool, ThreadPoolExecutor(max_workers=1) as decoder:
                # 文件只预读一帧，实时流直接读取以免增加缓冲延迟
                prefetch=None
                pending=deque()
                while not (stop and stop.is_set()):
                    if still:im=read(Path(src))
                    else:
                        ok,im=cap.read() if prefetch is None else prefetch.result()
                        if ok and not live and (not limit or n+1<limit):
                            prefetch=decoder.submit(cap.read)
                        if not ok:
                            if n==0 or live:raise OSError('视频无有效帧或实时流已中断')
                            break
                    utc=datetime.now(timezone.utc).isoformat(timespec='milliseconds')
                    stamp=(time.perf_counter()-start)*1000 if live else (0 if still else 1000*n/fps)
                    if n==1 and not warmup:model.accelerate()
                    if n==5:
                        while pending:pending.popleft().result()
                        steady=time.perf_counter()
                    tick=time.perf_counter()
                    raw=model(im)
                    latencies.append(1000*(time.perf_counter()-tick))
                    decisions[getattr(model,'info',{}).get('action',mode)]+=1
                    ts.append(model.ms)
                    pending.append(pool.submit(save,n,im,raw,stamp,utc,model.ms,model.rois,getattr(model,'info',None)))
                    if len(pending)>=3:pending.popleft().result()
                    n+=1
                    if still or (limit and n>=limit):break
                while pending:pending.popleft().result()
    finally:
        if cap:cap.release()
        if writer:writer.release()
    end=time.perf_counter()
    elapsed=end-start
    summary=dict(compiled=bool(getattr(model.combine,'native',None)),overlap=overlap,profile=profile,temporal=bool(tracker),rescued=tracker.added if tracker else 0,deblur=deblur,frames=n,elapsed_s=elapsed,load_s=init-begin,warmup_s=start-init,including_load_fps=n/max(end-begin,.000001),pipeline_fps=n/max(elapsed,.000001),
        size=model.fixed,input_shapes=[m.fixed for m in model.mods.values()],steady_fps=(n-5)/(end-steady) if n>5 else None,
        conf=conf,mode=mode,views=None if mode=="adaptive" else len(model.ids),actions=dict(decisions),detect_p95_ms=float(np.percentile(latencies[5:] or latencies,95)) if latencies else None,device=model.device,
        graph=model.graph is not None,forward_ms_after_5=float(np.mean(ts[5:])) if n>5 else None)
    (dest/'summary.json').write_text(json.dumps(summary,indent=2))
    return dest



def gui():
    import tkinter as tk
    from tkinter import filedialog,ttk
    from PIL import Image,ImageTk
    import torch
    win=tk.Tk()
    win.title('凌瞰 V11   /   航拍目标检测')
    win.geometry('1140x800')
    win.minsize(1110,650)
    win.configure(bg='#0c1d2e')
    def bar():
        b=tk.Frame(win,bg='#0c1d2e')
        b.pack(fill='x',padx=24,pady=7)
        return b
    def label(b,s,sz=11,color='#c7dce7'):
        a=tk.Label(b,text=s,bg='#0c1d2e',fg=color,font=('Microsoft YaHei',sz))
        a.pack(side='left',padx=5)
        return a
    def button(b,s,fn,color='#203c55'):
        a=tk.Button(b,text=s,command=fn,relief='flat',bg=color,fg='white',font=('Microsoft YaHei',11),padx=12,pady=4,cursor='hand2')
        a.pack(side='left',padx=5)
        return a
    head=bar()
    label(head,'凌瞰 V11',22,'#71ead2')
    label(head,'航拍目标检测     /     '+('CUDA   FP16' if torch.cuda.is_available() else 'CPU   FP32'))
    src=tk.StringVar(value=str(VIDEO))
    source=bar()
    def choose():
        f=filedialog.askopenfilename()
        if f:src.set(f)
    button(source,'选择文件',choose)
    tk.Entry(source,textvariable=src,font=('Microsoft YaHei',11)).pack(side='left',fill='x',expand=True,ipady=5,padx=5)
    button(source,'示例',lambda:src.set(str(VIDEO)))
    button(source,'相机 0',lambda:src.set('0'))
    opts=bar()
    label(opts,'检测模式')
    size=ttk.Combobox(opts,values=['TensorRT','PyTorch','CPU 演示'],width=13,state='readonly')
    size.set(('TensorRT' if os.getenv('LINGKAN_TRT') else 'PyTorch') if torch.cuda.is_available() else 'CPU 演示')
    size.pack(side='left')
    modes={'V11 实时':'student','密度自适应':'adaptive','V11 精度':'dual','兼容单视图':'single'}
    choice=ttk.Combobox(opts,values=list(modes),width=12,state='readonly')
    def backend(event=None):
        if size.get()=='TensorRT':
            choice.config(values=list(modes))
            choice.set('V11 实时')
        else:
            choice.config(values=list(modes)[3:])
            choice.set('兼容单视图')
    size.bind('<<ComboboxSelected>>',backend)
    backend()
    choice.pack(side='left',padx=8)
    label(opts,'置信度')
    conf=tk.StringVar(value='0.35')
    tk.Entry(opts,textvariable=conf,width=6,font=('Arial',12)).pack(side='left')



    temporal=tk.BooleanVar()
    deblur=tk.BooleanVar(value=True)
    more=bar()
    for text,v in [('拖影恢复',deblur),('视频关联',temporal)]:
        tk.Checkbutton(more,text=text,variable=v,bg='#0c1d2e',fg='white',selectcolor='#16475a',font=('Microsoft YaHei',11)).pack(side='left',padx=8)
    dashboard=ROOT/'打开凌瞰.html'
    if dashboard.is_file():
        button(more,'答辩实验台',lambda:os.startfile(str(dashboard)),'#007c72')
    status=label(bar(),'绿色为人员，黄色为四轮机动车。结果自动保存至 06_运行输出。',11,'#71ead2')
    panel=tk.Label(win,bg='#07101a')
    panel.pack(fill='both',expand=True,padx=26,pady=(0,20))
    def display(im):
        factor=min(1,max(10,panel.winfo_width())/im.shape[1],max(10,panel.winfo_height())/im.shape[0])
        if factor<1:im=cv2.resize(im,None,fx=factor,fy=factor,interpolation=cv2.INTER_LINEAR)
        pic=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
        panel.pic=ImageTk.PhotoImage(pic)
        panel.configure(image=panel.pic)
    q=queue.Queue(2)
    preview_at=[0.]
    cancel=threading.Event()
    latest=[HOME/'文件检测']
    def publish(im,msg):
        now=time.perf_counter()
        if q.full() or now<preview_at[0]:return
        preview_at[0]=now+.05
        q.put((im,msg))
    def start():
        profiles={'TensorRT':'trt','PyTorch':'torch','CPU 演示':'cpu'}
        try:args=dict(src=src.get().strip(),conf=float(conf.get()),profile=profiles[size.get()],mode=modes[choice.get()],
            temporal=temporal.get(),deblur=deblur.get())
        except ValueError:
            status.config(text='请填写数值置信度')
            return
        run.config(state='disabled')
        cancel.clear()
        preview_at[0]=0.
        status.config(text='正在加载模型并读取画面…')
        def worker():
            try:
                path=process(**args,stop=cancel,show=publish)
                latest[0]=path
                q.put((None,'已停止并保存  ' + path.name if cancel.is_set() else '检测完成　'+path.name+'　全程 %.2f FPS　点击打开结果查看记录'%json.loads((path/'summary.json').read_text())['pipeline_fps']))
            except Exception as e:q.put((None,'处理失败    '+str(e)[:105]))
        threading.Thread(target=worker,daemon=True).start()
    def pump():
        while not q.empty():
            im,msg=q.get()
            if im is None:run.config(state='normal')
            else:display(im)
            status.config(text=msg)
        win.after(20,pump)
    run=button(opts,'开始检测',start,'#007c72')
    button(opts,'停止',cancel.set)
    def browse():
        latest[0].mkdir(exist_ok=True)
        os.startfile(latest[0])
    button(opts,'打开结果',browse)
    def close():
        cancel.set()
        if run['state']=='disabled':win.after(100,close)
        else:win.destroy()
    win.protocol('WM_DELETE_WINDOW',close)
    win.update_idletasks()
    if (DEMO/'preview.jpg').exists():display(read(DEMO/'preview.jpg'))
    pump()
    win.mainloop()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src',nargs='?')
    p.add_argument('--profile',choices=['auto','torch','trt','cpu'],default='auto')
    p.add_argument('--mode',choices=['adaptive','dual','student','single'],default=DEFAULT)
    p.add_argument('--temporal',action='store_true')
    p.add_argument('--no-deblur',dest='deblur',action='store_false')
    p.add_argument('--conf',type=float,default=.35)

    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--folder',default=HOME/'文件检测')
    a=p.parse_args()
    if not a.src:gui()
    else:print(process(**vars(a)))
