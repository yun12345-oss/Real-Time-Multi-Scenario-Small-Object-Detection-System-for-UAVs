"""项目根目录从脚本位置推导，输入素材、模型、实验输出互相独立。"""
import os
from pathlib import Path
SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
WORK = Path(os.environ.get('LINGKAN_DATA_ROOT', ROOT/'训练数据')).resolve()
OUTPUT = Path(os.environ.get('LINGKAN_OUTPUT',ROOT/'06_运行输出')).resolve()
CACHE = WORK/'v11'
BASE = ROOT/'03_模型与运行库'/'校正参数'
DEMO = ROOT/'03_模型与运行库'/'检测模型'
RECORD = ROOT/'03_模型与运行库'/'训练记录'
SERVICE = ROOT/'03_模型与运行库'/'图传服务'
VIDEO = ROOT/'05_演示素材'/'航拍样例_150帧.mp4'
