"""凌瞰 · 图传接入与重连

通过本机 RTSP 或本地视频收帧，用帧号核对发送与显示时刻。
"""
import os,threading,time,subprocess as sp,socket,collections
from pathlib import Path
from time import perf_counter as now
import numpy as np
os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS']='rtsp_transport;tcp|analyzeduration;1|probesize;2048|flags;low_delay|fflags;nobuffer'
import cv2
from imageio_ffmpeg import get_ffmpeg_exe
from 项目路径 import SERVICE as HERE, ROOT, VIDEO
URL='rtsp://127.0.0.1:18554/flight'
HIDE=sp.CREATE_NO_WINDOW
cv2.setNumThreads(2)

def stop_proc(p):
    if p and p.poll() is None:
        p.terminate()
        try:p.wait(2)
        except sp.TimeoutExpired:p.kill();p.wait()

class Link:
    def __init__(self,source='demo',clip=VIDEO):
        self.source,self.clip=source,clip
        self.stop=threading.Event()
        self.ready=threading.Event()
        self.threads=[]
        self.pub=self.server=None
        self.state='正在接入'
        self.error=''
        self.sync_drops=0
        self.received=self.skipped=self.recovered=self.gaps=self.sent=0
        self.last=None
        self.cut_until=0
        self.available=threading.Event()
        self.rx=collections.deque(maxlen=51)
        self.sent_at={}
        self.lock=threading.Lock()
    def launch(self,fn):
        def safe():
            try:fn()
            except Exception as e:
                if not self.stop.is_set(): self.error=str(e);self.stop.set()
        t=threading.Thread(target=safe,daemon=True)
        self.threads.append(t);t.start()
    def connect(self):
        if self.source=='demo':
            with socket.socket() as sock:sock.bind(('127.0.0.1',18554))
            self.server=sp.Popen([str(HERE/'mediamtx.exe'),'local.yml'],cwd=HERE,creationflags=HIDE)
            for _ in range(50):
                if self.server.poll()!=None:raise RuntimeError('本机 RTSP 服务启动失败')
                try:
                    with socket.create_connection(('127.0.0.1',18554),.1):break
                except OSError:time.sleep(.08)
            else:raise RuntimeError('本机 RTSP 端口未就绪')
            self.launch(self.publish)
        self.launch(self.receive)
    def publish(self):
        src=cv2.VideoCapture(str(self.clip))
        if not src.isOpened():raise RuntimeError('找不到演示视频 航拍样例_150帧.mp4')
        buf=np.empty((772,1344,3),np.uint8)
        cmd=[get_ffmpeg_exe(),'-loglevel','error','-f','rawvideo','-s','1344x772','-pix_fmt','bgr24','-framerate','25','-i','pipe:0','-an','-c:v','libx264','-threads','4','-pix_fmt','yuv420p','-preset','ultrafast','-tune','zerolatency','-crf','19','-g','10','-bf','0','-f','rtsp','-rtsp_transport','tcp',URL]
        try:
            while not self.stop.is_set():
                if now()<self.cut_until:self.stop.wait(.05);continue
                self.pub=sp.Popen(cmd,stdin=sp.PIPE,creationflags=HIDE)
                due=now();initial=self.sent
                try:
                    while not self.stop.is_set() and now()>=self.cut_until:
                        ok,im=src.read()
                        if not ok:
                            src.set(1,0);ok,im=src.read()
                            if not ok:raise RuntimeError('演示视频无法解码')
                        buf[16:]=im if im.shape[:2]==(756,1344) else cv2.resize(im,(1344,756))
                        self.sent+=1
                        # 24 bits of sequence ID + magic byte. Removed before inference.
                        bits=np.unpackbits(np.frombuffer((0xA5000000|self.sent%2**24).to_bytes(4,'big'),np.uint8))
                        buf[:16]=np.repeat(bits*255,42)[None,:,None]
                        self.stop.wait(max(0,due-now()))
                        self.sent_at[self.sent]=now()
                        self.sent_at.pop(self.sent-500,None)
                        self.pub.stdin.write(memoryview(buf))
                        if self.sent-initial>=5:self.available.set()
                        due=max(due+.04,now()-.04)
                finally:
                    self.available.clear()
                    stop_proc(self.pub)
                    self.pub.stdin.close()
        finally:src.release()
    def interrupt(self):
        if self.source=='demo':self.cut_until=now()+3
    def receive(self):
        local=self.source=='demo'
        stream=local or self.source.lower().startswith(('rtsp://','rtsps://'))
        while not self.stop.is_set():
            if local and (not self.available.is_set() or now()<self.cut_until):
                self.stop.wait(.1);continue
            url=URL if local else self.source
            cap=cv2.VideoCapture(url,cv2.CAP_FFMPEG,[cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,3000,cv2.CAP_PROP_READ_TIMEOUT_MSEC,1500,cv2.CAP_PROP_N_THREADS,1]) if stream else cv2.VideoCapture(url)
            first=True;prev=None
            try:
                due=now()
                fps=cap.get(5) or 25
                while not self.stop.is_set() and cap.isOpened():
                    ok,im=cap.read()
                    if not ok:break
                    if not stream:
                        self.stop.wait(max(0,due-now()));due+=1/fps
                    t=now();sid=None;tx=None
                    if local:
                        if im.shape[:2]!=(772,1344):raise RuntimeError('图传帧尺寸异常')
                        code=int.from_bytes(np.packbits(im[8,21::42,0]>128).tobytes(),'big')
                        if code>>24==165:
                            sid=code&0xffffff;tx=self.sent_at.get(sid)
                            if prev is not None:self.gaps+=max(0,sid-prev-1)
                            prev=sid
                        im=im[16:]
                        # Drain decoder probe backlog on initial connect / reconnect only.
                        if first and tx and t-tx>.25:
                            self.sync_drops+=1
                            continue
                    if first:
                        if stream and self.received:self.recovered+=1
                        self.rx.clear();first=False
                    self.state='图传在线' if stream else '文件回放'
                    self.rx.append(t);self.received+=1
                    with self.lock:
                        if self.last is not None:self.skipped+=1
                        self.last=(im,t,sid,tx)
                        self.ready.set()
            finally:cap.release()
            if not stream and first:raise RuntimeError('无法读取文件')
            self.state='断流 · 自动重连中' if stream else '循环回放'
            self.stop.wait(.35 if stream else .01)
    def read_frame(self):
        self.ready.wait(.12)
        with self.lock:
            packet=self.last;self.last=None;self.ready.clear()
        return packet
    def disconnect(self):
        self.stop.set()
        for t in self.threads:t.join(4)
        stop_proc(self.pub);stop_proc(self.server)

if __name__=='__main__':
    l=Link();ages=[]
    try:
        l.connect();start=now()
        while now()-start<14:
            x=l.read_frame()
            if l.error:raise RuntimeError(l.error)
            if not x:continue
            if x[3]:ages.append((x[1]-x[3])*1000)
            if len(ages)==55:l.interrupt()
            if l.recovered and len(ages)>115:break
        print('frames, recovered, delay ms',len(ages),l.recovered,np.median(ages))
        assert l.recovered and len(ages)>100
    finally:l.disconnect()
