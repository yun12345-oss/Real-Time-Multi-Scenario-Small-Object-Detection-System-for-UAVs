"""凌瞰 · 运动拖影恢复

先确认方向性拖影，再对符合条件的帧做逆滤波。
"""
import numpy as np,cv2
from functools import lru_cache

@lru_cache(maxsize=24)
def inverse(k):
    # 线性最小二乘逆核，限制振铃并保持直流分量
    n=6*k+1
    a=np.zeros((n+k-1,n))
    for i in range(n):a[i:i+k,i]=1/k
    b=np.zeros(n+k-1)
    b[len(b)//2]=1
    f=np.linalg.solve(a.T@a+.0025*np.eye(n),a.T@b)
    return (f/f.sum()).astype(np.float32)

def radius(a):
    x=np.diff(a[::max(1,len(a)//28)].astype(np.float32),axis=1)
    e=np.mean(x*x)
    if e<.25 or x.shape[1]<40:return 0
    vals=[np.mean(x[:,k:]*x[:,:-k])/e for k in range(3,16)]
    j=int(np.argmin(vals))
    k=j+3
    return k if k%2 and vals[j]<-.23 else 0

def restore(im):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    h,v=radius(gray),radius(gray.T)
    if not (h or v):return im
    one=np.ones(1,np.float32)
    return cv2.sepFilter2D(im,-1,inverse(h) if h else one,inverse(v) if v else one)

def supported(a,k):
    """匀速盒式拖影的频谱在 1/k 处应有凹口。用多条扫描线交叉验证。"""
    if not k:return False
    x=np.diff(a[::max(1,len(a)//32)].astype(np.float32),axis=1)
    n=x.shape[1]//(2*k)*(2*k)
    if n<12*k:return False
    f=np.mean(np.abs(np.fft.rfft(x[:,:n]*np.hanning(n),axis=1))**2,axis=0)
    j=n//k
    r=max(1,j//18)
    hole=f[j-r:j+r+1].mean()
    side=.5*(f[j-5*r:j-3*r].mean()+f[j+3*r:j+5*r].mean())
    return bool(hole<.21*side)

def guarded(im):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    h,v=radius(gray),radius(gray.T)
    if not supported(gray,h):h=0
    if not supported(gray.T,v):v=0
    if not (h or v):return im
    one=np.ones(1,np.float32)
    return cv2.sepFilter2D(im,-1,inverse(h) if h else one,inverse(v) if v else one)
