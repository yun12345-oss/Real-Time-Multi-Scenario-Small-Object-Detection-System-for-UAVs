"""凌瞰 · 地面站界面

展示最新一帧、目标统计、设备负载和复检区域，提供视频源与预算切换。
"""
import tkinter as tk
from tkinter import filedialog,simpledialog,messagebox
import os,sys,math
from pathlib import Path
from PIL import Image,ImageTk
from 地面站会话 import *

BG='#08131f';PANEL='#101f30';BORDER='#233b50';MUTED='#9cb4c7';TEXT='#edf5ff'
CYAN='#56e2ce';GOLD='#f9c974';GREEN='#8ce589';BLUE='#79b9ff'
def font(n,b=False):return ('Microsoft YaHei UI',n,'bold' if b else 'normal')
def pretty(v,unit='',digits=1):
    return '—' if v is None else f'{v:.{digits}f}'+unit

class Station:
    def __init__(self,w):
        self.w=w;self.job=None;self.prev=None;self.quit=False
        self.source='demo';self.budget=40;self.heat=False
        self.points=collections.deque(maxlen=120)
        self.next=None;self.snapshot=None;self.page='live'
        w.title('凌瞰    /    智能视觉地面站')
        w.configure(bg=BG);w.tk.call('tk','scaling',1.38)
        w.geometry(f'{min(w.winfo_screenwidth()-40,1480)}x{min(w.winfo_screenheight()-95,900)}')
        w.minsize(1010,650)
        def row():
            r=tk.Frame(w,bg=BG);r.pack(fill='x',padx=18,pady=5);return r
        def label(r,t,c=TEXT,n=11,b=False,side='left'):
            v=tk.Label(r,text=t,bg=BG,fg=c,font=font(n,b));v.pack(side=side,padx=5);return v
        def button(r,text,fn,c=PANEL):
            a=tk.Button(r,text=text,command=fn,bg=c,fg=TEXT,activebackground='#22695f',
                activeforeground='white',relief='flat',bd=0,padx=12,pady=7,cursor='hand2',font=font(10,True))
            a.pack(side='left',padx=3);return a
        r=row();label(r,'凌瞰',CYAN,21,True);label(r,'智能视觉地面站',TEXT,15,True)
        label(r,'   /   V11    TensorRT  FP16',MUTED,10)
        self.status=label(r,'正在初始化',CYAN,11,True,'right')
        r=row()
        button(r,'模拟图传',lambda:self.launch('demo'),'#10786c')
        button(r,'外部 RTSP',self.network)
        button(r,'本地视频',self.file)
        self.cut=button(r,'断流 3 秒',self.fault)
        self.heatbtn=button(r,'密度图',self.toggle)
        button(r,'性能验证',lambda:self.launch('bench'),'#29496a')
        button(r,'保存画面',self.save)
        button(r,'实验记录',self.open_results)
        button(r,'对照报告',self.open_report)
        self.pause=button(r,'停止',self.halt)
        r=row()
        self.src=label(r,'RTSP / TCP     127.0.0.1:18554/flight',MUTED,10)
        self.buttons={}
        for b,k in [(0,'固定单路'),(25,'25 ms'),(40,'40 ms'),(60,'60 ms')]:
            self.buttons[b]=button(r,k,lambda b=b:self.change(b))
        self.change(40)
        label(r,'计算预算',MUTED,10)
        self.tag=label(r,'',GOLD,10,False,'right')
        self.bottom=tk.Label(w,text='绿色框  人员      黄色框  车辆      青色角标  复检区域      ·      F11 全屏      Esc 退出全屏',
                 bg=BG,fg=MUTED,font=font(10),pady=7);self.bottom.pack(side='bottom')
        self.c=tk.Canvas(w,bg=BG,highlightthickness=0)
        self.c.pack(fill='both',expand=True,padx=18)
        w.bind('<F11>',lambda e:w.attributes('-fullscreen',not w.attributes('-fullscreen')))
        w.bind('<Escape>',lambda e:w.attributes('-fullscreen',False))
        w.protocol('WM_DELETE_WINDOW',self.close)
        w.after(50,self.tick)
    def change(self,b):
        self.budget=b
        for k,v in self.buttons.items():v.config(bg='#15776b' if k==b else PANEL)
        if self.job:self.job.budget=b
    def toggle(self):
        self.heat=not self.heat;self.heatbtn.config(bg='#15776b' if self.heat else PANEL)
        if self.job:self.job.heat=self.heat
    def fault(self):
        if self.job and self.job.link and not self.job.done:self.job.link.interrupt()
    def launch(self,source):
        if self.job and not self.job.done:
            self.next=source;self.job.stop.set();return
        self.source=source
        self.points.clear();self.prev=None;self.snapshot=None;self.key=None
        self.job=Session(source,self.budget)
        self.job.heat=self.heat
        self.job.start()
        self.src.config(text={'demo':'模拟图传    127.0.0.1:18554/flight','bench':'性能验证    样例 150 帧'}.get(source,'外部 RTSP 流' if source.startswith('rtsp') else '本地视频    '+Path(source).name[:18]))
        self.heatbtn.config(state='disabled' if source=='bench' else 'normal')
        self.cut.config(state='normal' if source=='demo' else 'disabled')
        self.pause.config(text='停止')
        self.tag.config(text='')
        for a in self.buttons.values():a.config(state='disabled' if source=='bench' else 'normal')
    def halt(self):
        if self.job and not self.job.done:
            self.next=None;self.job.stop.set()
        else:self.launch(self.source)
    def network(self):
        s=simpledialog.askstring('接入网络视频','请输入已有的 RTSP 或 RTSPS 图传地址',parent=self.w)
        if s:
            if not s.strip().lower().startswith(('rtsp://','rtsps://')):
                messagebox.showwarning('地址格式','请输入 rtsp:// 或 rtsps:// 开头的地址');return
            self.launch(s.strip())
    def file(self):
        p=filedialog.askopenfilename(filetypes=[('视频','*.mp4 *.avi *.mov *.mkv *.m4v')],initialdir=ROOT)
        if p:self.launch(p)
    def save(self):
        if self.snapshot is None:return
        im,s=self.snapshot
        name=f"frame_{s['n']:06}"
        cv2.imencode('.jpg',im)[1].tofile(self.job.output/(name+'.jpg'))
        dump(self.job.output/(name+'.json'),s)
        self.tag.config(text='已保存画面及指标')
    def open_results(self):
        if self.job:
            p=self.job.output
            os.startfile(p)
    def open_report(self):
        paths=sorted(RESULTS.glob('*/report.html'),reverse=True)
        for f in paths:
            if len(json.loads((f.parent/'benchmark.json').read_text(encoding='utf8'))['results'])==4:
                os.startfile(f);return
        messagebox.showinfo('对照报告','请先运行一次完整的性能验证。')
    def close(self):
        self.quit=True;self.next=None
        if self.job:self.job.stop.set()
    def draw(self):
        c=self.c;j=self.job
        W,H=c.winfo_width(),c.winfo_height()
        if W<500:return
        side=286 if W<1200 else 330
        a=W-side-14
        vh=min(H-114,int(a*9/16))
        c.delete('all')
        def box(x,y,r,b,col=PANEL):c.create_rectangle(x,y,r,b,fill=col,outline='')
        def txt(x,y,t,n=11,col=TEXT,bold=False,anchor='w',**kw):
            return c.create_text(x,y,text=t,fill=col,font=font(n,bold),anchor=anchor,**kw)
        box(0,0,a,vh,'#030913')
        box(a+14,0,W,H)
        packet=j.frame
        if not packet:
            txt(a//2,vh//2-25,'凌瞰    /    VISION',22,CYAN,True,'center')
            txt(a//2,vh//2+32,j.error or j.status,12,GOLD if j.error else MUTED,False,'center',width=a-55)
            txt(a+36,40,'航拍目标检测',14,TEXT,True)
            txt(a+36,117,'V11 自适应引擎\n\n人员与车辆识别\n\n图传链路及性能监测',11,MUTED)
            return
        im,s=packet
        self.snapshot=packet
        scale=min(a/im.shape[1],vh/im.shape[0])
        small=cv2.resize(im,(max(1,round(im.shape[1]*scale)),max(1,round(im.shape[0]*scale))))
        self.pic=ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(small,cv2.COLOR_BGR2RGB)))
        c.create_image(a//2,vh//2,image=self.pic)
        interrupted=j.link and ('断流' in j.link.state or now()<j.link.cut_until)
        if interrupted or j.done:
            box(0,0,a,42,'#452d20' if interrupted else PANEL)
            txt(16,21,'图传中断    /    保留最后一帧，正在重连' if interrupted else '已停止    /    最后一帧',11,GOLD,True)
        y=vh+11;box(0,y,a,H)
        txt(16,y+22,'检测耗时',11,TEXT,True);txt(117,y+22,'最近 120 帧   /   橙线 40 ms',10,MUTED)
        txt(a-18,y+22,pretty(s['ms'],' ms'),13,CYAN,True,'e')
        low=H-15;high=y+42
        def yy(v):return low-min(100,v)/100*(low-high)
        c.create_line(17,yy(40),a-16,yy(40),fill='#dd9955',dash=(5,4))
        pts=[(a-16-(a-34)*i/119,yy(v)) for i,v in enumerate(reversed(self.points))]
        if len(pts)>1:c.create_line(*pts,fill=CYAN,width=2)
        x=a+34;r=W-19
        def line(t,k,v,co=TEXT):
            txt(x,t,k,10,MUTED);txt(r,t,v,11,co,True,'e')
        if self.source=='bench':
            txt(x,29,'计算预算对照',14,CYAN,True)
            txt(x,66,j.progress,11)
            txt(x,100,'预算           检测 FPS          P95',10,MUTED)
            for idx,v in enumerate(j.report):
                t=139+idx*55
                txt(x,t,str(v['budget'])+' ms' if v['budget'] else '单路',11)
                txt(x+101,t,str(v['fps']),12,CYAN,True)
                txt(r,t,str(v['p95'])+' ms',10,TEXT,False,'e')
                box(x,t+19,x+(r-x)*min(1,v['fps']/60),t+23,'#238e85')
            txt(x,380,'本机 GPU 预算验证\n不含图传、显示和编码\n\n点击「对照报告」查看详情',10,MUTED)
            return
        dy=min(1.28,(H-14)/480)
        def Y(t):return t*dy
        txt(x,Y(24),LABELS[s['action']],14,CYAN,True)
        txt(r,Y(24),REASONS[s['reason']],10,MUTED,False,'e')
        txt(x,Y(62),'人员  '+str(s['people']),15,GREEN,True)
        txt(r,Y(62),'车辆  '+str(s['vehicles']),15,GOLD,True,'e')
        for i,(k,v) in enumerate([('局部密度',s['density']),('复杂度',s['complexity'])]):
            t=Y(96+i*31)
            txt(x,t,k,10,MUTED);box(x+76,t-3,r-52,t+3,BORDER)
            box(x+76,t-3,x+76+v*(r-52-x-76),t+3,CYAN if i==0 else BLUE)
            txt(r,t,f'{v:.2f}',10,TEXT,True,'e')
        for t in [149,321,405]:box(x,Y(t),r,Y(t)+1,BORDER)
        line(Y(170),'接收 / 处理 FPS',f"{s['rx_fps']:.1f}  /  {s['fps']:.1f}",CYAN)
        line(Y(196),'图传延迟',pretty(s['lag'],' ms'))
        line(Y(222),'发送至标框',pretty(s['age'],' ms'))
        line(Y(248),'队列跳帧率',pretty(100*s['skipped']/max(1,s['received']),' %'))
        line(Y(274),'重连次数',str(s['recovered']))
        line(Y(300),'已处理帧数',str(s['n']))
        z=s['resource']
        line(Y(341),'CPU / GPU',pretty(z.get('cpu'),'%',0)+'  /  '+pretty(z.get('gpu'),'%',0))
        line(Y(365),'显存占用',pretty(z.get('vram'),' MiB',0))
        line(Y(389),'GPU 功耗 / 温度',pretty(z.get('power'),' W')+'  /  '+pretty(z.get('temp'),' °C',0))
        if 'telemetry' in s:
            v=s['telemetry']
            txt(x,Y(429),'模拟遥测   /   非实机数据',10,GOLD,True)
            txt(x,Y(459),f"{v['height_m']} m      {v['speed_mps']} m/s      电量 {v['battery_pct']}%",11)
        else:txt(x,Y(437),'未接入飞行遥测',10,MUTED)
    def tick(self):
        j=self.job
        if self.quit and (not j or j.done):self.w.destroy();return
        if j:
            if j.done and self.next:
                s=self.next;self.next=None;self.launch(s);j=self.job
            if j.done:
                self.pause.config(text='重新启动')
                self.status.config(text=('异常  '+j.error[:44]) if j.error else ('对照完成' if len(j.report)==4 else '已停止'),fg=GOLD if j.error else CYAN)
            else:
                self.status.config(text='正在关闭…' if j.stop.is_set() else j.status,fg=GOLD if '断流' in j.status else CYAN)
            if j.frame is not self.prev and j.frame:self.points.append(j.frame[1]['ms'])
            key=(id(j.frame),j.status,j.done,self.c.winfo_width(),self.c.winfo_height(),len(j.report))
            if key!=getattr(self,'key',None):self.draw();self.key=key
            self.prev=j.frame
        self.w.after(20,self.tick)
if __name__=='__main__':
    w=tk.Tk();ui=Station(w)
    ui.launch('bench' if '--bench' in sys.argv else str(VIDEO) if '--file' in sys.argv else 'demo')
    w.mainloop()
