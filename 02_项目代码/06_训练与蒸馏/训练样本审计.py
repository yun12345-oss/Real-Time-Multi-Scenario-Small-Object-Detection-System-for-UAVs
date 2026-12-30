"""凌瞰 · 训练样本审计

校验输入档案及图片指纹，检查训练样本与验证、开发集之间的相同图片。
"""
import sys,hashlib,json,zipfile
from pathlib import Path
from collections import Counter
from 项目路径 import OUTPUT
R=OUTPUT/'训练记录'
def sha(data):return hashlib.sha256(data).hexdigest()
def run(work):
    root=work/'v9'
    data=json.loads((R/'external.json').read_text())
    info={}
    for k,f,expected in [('tiny','all.zip','0ec0a31fcf45199beb5bd27fe453642129bbcac9e0c5aa3fdfe108a20dfb4d76'),
            ('uav','images.zip','b4047f5b1fb50a82817037c7bbd1994f9cdf49ff32fd007901c2f72ec23f7926'),
            ('annotations','annotations.zip','096c26dd4c7f2207a33e3a69b27e1581316cb15d5d3805d3ad6bccf24753a122')]:
        assert sha((root/f).read_bytes())==expected
        info[k]=expected
        if k=='annotations':continue
        archive=zipfile.ZipFile(root/f)
        for n,(_,fingerprint) in data[k].items():
            p=root/k/'images'/n
            img=p.read_bytes()
            assert archive.read(('images/train/' if k=='tiny' else 'images/UAVDT/train/images/')+n)==img
            assert sha(img+(root/k/'annotations'/p.with_suffix('.txt').name).read_bytes())==fingerprint
    from 分层裁片与目标分配 import Crops
    ds=Crops(work)
    train=[sha((ds.root[k]/'images'/n).read_bytes()) for k,n in ds.names]
    checks={}
    for tag in ['val','test-dev']:
        files=sorted((work/('VisDrone2019-DET-'+tag)/'images').glob('*.jpg'))
        hashes={sha(p.read_bytes()) for p in files}
        checks[tag]=dict(total=len(files),exact_overlap=len(set(train)&hashes))
    rec=dict(source_sha256=info,counts=Counter(k for k,_ in ds.names),unique_bytes=len(set(train)),checks=checks)
    print(rec,flush=True)
    (R/'audit.json').write_text(json.dumps(rec,indent=2))
if __name__=='__main__':run(Path(sys.argv[1]))
