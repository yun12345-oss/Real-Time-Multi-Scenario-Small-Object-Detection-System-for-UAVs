"""凌瞰统一入口。所有相对位置从本文件定位，不要求在固定盘符解压。"""
from pathlib import Path
import sys, os, runpy, importlib.util, argparse, shutil, hashlib
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'02_项目代码'
MODS=[SRC]+sorted(p for p in SRC.iterdir() if p.is_dir() and p.name[:2].isdigit())
sys.path[:0]=list(map(str,MODS))
from 项目路径 import OUTPUT, DEMO, SERVICE, VIDEO, BASE, WORK
os.environ.setdefault('YOLO_CONFIG_DIR',str(OUTPUT/'配置'))
for key,val in [('LINGKAN_TRT','1'),('YOLO_OFFLINE','true'),('YOLO_AUTOINSTALL','False'),
                ('OMP_NUM_THREADS','4'),('OPENBLAS_NUM_THREADS','1'),('MKL_NUM_THREADS','1')]:
    os.environ.setdefault(key,val)
handles=[]
for p in list(sys.path)+[str(Path(sys.prefix)/'Lib/site-packages')]:
    for leaf in ('torch/lib','tensorrt_libs'):
        q=Path(p)/leaf
        if os.name=='nt' and q.is_dir() and hasattr(os,'add_dll_directory'):
            os.environ['PATH']=str(q)+os.pathsep+os.environ['PATH']
            handles.append(os.add_dll_directory(str(q)))

任务={'地面站':'地面站界面','本地视频':'地面站界面','检测':'图片与视频检测','评测':'离线复核','评测自检':'评测自检',
    '策略自检':'复检策略自检','图传自检':'图传断流自检','构建引擎':'推理引擎','样本转换':'外部训练集转换',
    '样本审计':'训练样本审计','网络训练':'双检测头联合训练','蒸馏采集':'蒸馏样本采集','蒸馏训练':'校正网络蒸馏',
    '标注转换':'标注与天气增强'}
def 环境检查():
    print('解释器',sys.executable,'\n项目位置',ROOT)
    print('剩余空间 %.2f GB'%(shutil.disk_usage(ROOT).free/1e9))
    for name in ('torch','torchvision','numpy','cv2','PIL','psutil','tkinter','lightgbm','ultralytics','imageio_ffmpeg','tensorrt_bindings','onnx'):
        print('已找到' if importlib.util.find_spec(name) else '未找到',name)
    try:
        import torch
        print('PyTorch', torch.__version__, 'CUDA', torch.version.cuda)
        print('显卡',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA 不可用')
        from 推理引擎 import api
        print('TensorRT',api().__version__)
    except Exception as e:print('环境提示',e)
    print('本机演示片',VIDEO,'已找到' if VIDEO.is_file() else '缺失')
    print('评测和评测自检只需要 Python 标准库。')
def 校验文件():
    files=(ROOT/'文件校验.sha256').read_text(encoding='utf8').splitlines()
    missing=[]
    for line in files:
        code,rel=line.split('  ',1)
        q=ROOT/rel
        if not q.is_file():missing.append(rel);continue
        h=hashlib.sha256()
        with q.open('rb') as stream:
            for part in iter(lambda:stream.read(1<<20),b''):h.update(part)
        if h.hexdigest()!=code:missing.append(rel)
    if missing:raise SystemExit('文件有变动或缺失\n'+'\n'.join(missing))
    print(f'{len(files)} 个文件校验通过')
def main():
    p=argparse.ArgumentParser(description='凌瞰 · 课程项目入口')
    p.add_argument('模块',choices=[*任务,'环境检查','文件校验'])
    p.add_argument('参数',nargs=argparse.REMAINDER)
    args=p.parse_args()
    key=args.模块
    if key=='环境检查':return 环境检查()
    if key=='文件校验':return 校验文件()
    entry=next(q/(任务[key]+'.py') for q in MODS if (q/(任务[key]+'.py')).is_file())
    argv=args.参数
    if key=='本地视频':argv=['--file',*argv]
    if key in ('蒸馏采集','蒸馏训练','网络训练','样本转换','样本审计'):
        if not WORK.is_dir():raise SystemExit('请先按模块说明设置 LINGKAN_DATA_ROOT，指向外部训练数据目录。')
        if key in ('网络训练','样本转换','样本审计') and not argv:argv=[str(WORK)]
    if key not in ('评测','评测自检'):
        (OUTPUT/'配置').mkdir(parents=True,exist_ok=True)
    sys.argv=[str(entry),*argv]
    runpy.run_path(str(entry),run_name='__main__')
if __name__=='__main__':main()
