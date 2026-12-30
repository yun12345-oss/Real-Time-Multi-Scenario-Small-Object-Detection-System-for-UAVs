"""从逐帧预测和人工标注重算人车双类 AP50，仅依赖 Python 标准库。"""
import argparse
import csv
import gzip
import json
import math
import struct
from collections import Counter
from pathlib import Path
from operator import itemgetter

数据目录 = Path(__file__).resolve().parent / "数据"
字段 = ["数据集", "模式", "样本", "人员AP50(%)", "车辆AP50(%)", "双类mAP50(%)", "历史FPS", "计时范围"]


def 读取记录(文件名):
    文件 = 数据目录 / 文件名
    打开 = gzip.open if 文件.suffix == ".gz" else open
    with 打开(文件, "rt", encoding="utf-8") as 输入:
        return json.load(输入)


def 读取预测(名称, 帧数):
    """各帧保存一个无符号框数及对应的 6 列 FP32，完全保留原始精度和顺序。"""
    with gzip.open(数据目录 / f"{名称}.bin.gz", "rb") as 输入:
        for 帧号 in range(帧数):
            头 = 输入.read(4)
            if len(头) != 4:
                raise ValueError(f"{名称} 在第 {帧号 + 1} 帧缺少框数")
            数量, = struct.unpack("<I", 头)
            if 数量 > 1000:
                raise ValueError(f"{名称} 第 {帧号 + 1} 帧超过单帧候选上限")
            二进制 = 输入.read(24 * 数量)
            if len(二进制) != 24 * 数量:
                raise ValueError(f"{名称} 第 {帧号 + 1} 帧数据不完整")
            yield list(struct.iter_unpack("<6f", 二进制))
        if 输入.read(1):
            raise ValueError(f"{名称} 存在多余数据")


def 帧内匹配(标注, 预测):
    """同帧、同类别贪心匹配，重复预测不得重复命中同一真值。"""
    可用 = [[], []]
    for 左, 上, 右, 下, 类 in 标注:
        可用[int(类)].append((左, 上, 右, 下, (右 - 左) * (下 - 上)))
    for 左, 上, 右, 下, 分数, 类 in sorted(预测, key=itemgetter(4), reverse=True):
        if 类 not in (0, 1) or not math.isfinite(分数):
            raise ValueError("预测类别或得分异常")
        类 = int(类)
        面积 = (右 - 左) * (下 - 上)
        最佳, 位置 = 0.0, None
        for 序号, (甲, 乙, 丙, 丁, 真值面积) in enumerate(可用[类]):
            if 左 >= 丙 or 右 <= 甲 or 上 >= 丁 or 下 <= 乙:
                continue
            交集 = (min(右, 丙) - max(左, 甲)) * (min(下, 丁) - max(上, 乙))
            交并比 = 交集 / max(面积 + 真值面积 - 交集, 1e-8)
            if 交并比 >= 0.5 and 交并比 > 最佳:
                最佳, 位置 = 交并比, 序号
        if 位置 is not None:
            可用[类].pop(位置)
        yield 类, 分数, 位置 is not None


def 平均精度(事件, 真值数):
    """全点插值。每个命中贡献 1/真值数 的召回增量，向后取精度包络。"""
    if not 真值数:
        raise ValueError("该类没有真值，无法计算 AP")
    事件.sort(key=itemgetter(0), reverse=True)
    命中数 = sum(命中 for _, 命中 in 事件)
    包络, 面积 = 0.0, 0.0
    for 序号 in range(len(事件), 0, -1):
        包络 = max(包络, 命中数 / 序号)
        if 事件[序号 - 1][1]:
            面积 += 包络
            命中数 -= 1
    return 面积 / 真值数


def 复核(条目):
    集, 模式, 帧数 = 条目["数据集"], 条目["模式"], 条目["样本"]
    名称 = f"{集}_{模式}"
    标注列表 = 读取记录(集 + ".json.gz")
    if len(标注列表) != 帧数:
        raise ValueError(f"{名称} 的标注帧数不符")
    命中事件, 真值数 = [[], []], Counter()
    for 序号, 预测 in enumerate(读取预测(名称, 帧数)):
        标注 = 标注列表[序号]["标注"]
        真值数.update(int(框[4]) for 框 in 标注)
        for 类, 得分, 命中 in 帧内匹配(标注, 预测):
            命中事件[类].append((得分, 命中))
    人员, 车辆 = (平均精度(命中事件[c], 真值数[c]) for c in (0, 1))
    均值 = (人员 + 车辆) / 2
    if 条目["范围"] == "视频":
        记录 = 读取记录(名称 + "_日志.json")
        if 记录["frames"] != 帧数:
            raise ValueError(f"{名称} 运行日志帧数不符")
        帧率 = 帧数 / 记录["elapsed_s"]
        口径 = "视频读写、检测、绘框及编码"
        if 模式 == "自适应":
            调度 = Counter(行["action"] for 行 in 读取记录("逐帧调度.json.gz"))
            if dict(调度) != 记录["actions"] or sum(调度.values()) != 帧数:
                raise ValueError("逐帧调度与运行日志不一致")
    else:
        毫秒 = 读取记录(名称 + "_耗时.json.gz")
        if len(毫秒) != 帧数:
            raise ValueError(f"{名称} 的逐图计时记录不完整")
        帧率 = 1000 * 帧数 / math.fsum(行[1] for 行 in 毫秒)
        口径 = "逐图检测及前后处理"
    结果 = [人员, 车辆, 均值, 帧率]
    if len(条目["原记录"]) != len(结果) or any(
        abs(值 - 原值) > 1e-8 for 值, 原值 in zip(结果, 条目["原记录"])
    ):
        raise ValueError(f"{名称} 与历史记录不符，重算结果为 {结果!r}")
    return [集, 模式, 帧数, *(f"{指标 * 100:.2f}" for 指标 in 结果[:3]), f"{帧率:.2f}", 口径]


def 主程序():
    参数 = argparse.ArgumentParser(description=__doc__)
    参数.add_argument("--范围", choices=["全部", "泛化", "视频"], default="全部")
    参数.add_argument("--导出", type=Path, help="写入新的 CSV 文件，不覆盖已有文件")
    选项 = 参数.parse_args()
    结果 = []
    print("离线重算 AP50，帧率来自原机运行日志。下列百分比依次为人员、车辆、双类均值。")
    for 项 in 读取记录("实测清单.json"):
        if 选项.范围 not in ("全部", 项["范围"]):
            continue
        行 = 复核(项)
        结果.append(行)
        print(f"{行[0]} · {行[1]}（{行[2]} 帧）  {行[3]}%  {行[4]}%  {行[5]}%   {行[6]} FPS（{行[7]}）", flush=True)
    if not 结果:
        raise ValueError("清单中没有对应记录")
    if 选项.导出:
        with 选项.导出.open("x", encoding="utf-8-sig", newline="") as 文件:
            csv.writer(文件).writerows([字段, *结果])
    print(f"{len(结果)} 组精度和帧率均与历史记录一致。")


if __name__ == "__main__":
    主程序()
