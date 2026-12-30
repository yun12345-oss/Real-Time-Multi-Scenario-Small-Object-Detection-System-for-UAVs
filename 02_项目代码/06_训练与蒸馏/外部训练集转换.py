"""凌瞰 · 外部训练集转换

从指定训练集压缩包中抽取 TinyPerson 与 UAVDT 训练样本。
"""
from pathlib import Path
import zipfile,json,hashlib,cv2,numpy as np,sys,random,collections,io
from 项目路径 import DEMO as D, OUTPUT
R=OUTPUT/'训练记录'
R.mkdir(parents=True,exist_ok=True)
def run(d):
    def save(src,name,im,boxes):
        r=d/src
        for sub in ('images','annotations'):(r/sub).mkdir(exist_ok=True,parents=True)
        (r/'images'/name).write_bytes(im)
        lab=''.join(','.join(map(str,b))+'\n' for b in boxes).encode()
        (r/'annotations'/Path(name).with_suffix('.txt')).write_bytes(lab)
        rec[src][name]=[len(boxes),hashlib.sha256(im+lab).hexdigest()]
    manifest=R/'external.json'
    rec={'tiny':{},'uav':{}}
    from 项目路径 import RECORD
    old=json.loads((RECORD/'external.json').read_text(encoding='utf8'))
    full=next((d/f for f in ['all.zip','tiny.zip'] if (d/f).exists()),None)
    assert full and hashlib.sha256(full.read_bytes()).hexdigest()=='0ec0a31fcf45199beb5bd27fe453642129bbcac9e0c5aa3fdfe108a20dfb4d76'
    z=zipfile.ZipFile(full)
    items=[a for a in z.infolist() if a.filename.startswith('images/train/') and a.filename.endswith('.jpg')]
    random.Random(1978).shuffle(items)
    for a in items:
        name=Path(a.filename).name
        if old and name not in old['tiny']:continue
        try:
            label=z.read('labels/train/'+Path(name).stem+'.txt').decode()
            if not label.strip():continue
            data=z.read(a)
        except FileNotFoundError:continue
        h,w=cv2.imdecode(np.frombuffer(data,np.uint8),1).shape[:2]
        boxes=[]
        for l in label.splitlines():
            c,x,y,b,t=map(float,l.split())
            assert c==0 and 0<=x<=1 and 0<=y<=1
            boxes.append([(x-b/2)*w,(y-t/2)*h,b*w,t*h,1,1])
        save('tiny',name,data,boxes)
        if len(rec['tiny'])==800:break
    print('tiny',len(rec['tiny']),flush=True)
    assert len(rec['tiny'])==800
    for f,sha in [('images','b4047f5b1fb50a82817037c7bbd1994f9cdf49ff32fd007901c2f72ec23f7926'),('annotations','096c26dd4c7f2207a33e3a69b27e1581316cb15d5d3805d3ad6bccf24753a122')]:
        assert hashlib.sha256((d/(f+'.zip')).read_bytes()).hexdigest()==sha
    v=zipfile.ZipFile(d/'images.zip')
    j=json.loads(zipfile.ZipFile(d/'annotations.zip').read('annotations/uavdt_train.json'))
    groups=collections.defaultdict(list)
    for a in j['annotations']:
        assert a['category_id']==1
        groups[a['image_id']].append(a['bbox'])
    for a in random.Random(917).sample(j['images'],407):
        f=a['file_name'];assert '/train/' in f
        im=v.read(f);h,w=cv2.imdecode(np.frombuffer(im,np.uint8),1).shape[:2]
        assert h==w==384
        save('uav',Path(f).name,im,[[l*w,t*h,b*w,k*h,1,4] for l,t,b,k in groups[a['id']]])
    if old:assert old==rec
    manifest.write_text(json.dumps(rec,indent=1))
    print({k:(len(v),sum(x[0] for x in v.values())) for k,v in rec.items()})
if __name__=='__main__':run(Path(sys.argv[1])/'v9')
