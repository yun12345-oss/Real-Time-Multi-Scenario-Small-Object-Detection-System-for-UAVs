"""凌瞰 · 几何校正适配

复用双视图推理基类，为校正实验提供接口。
"""
from pathlib import Path
import sys
import time
from 项目路径 import DEMO, ROOT
from 双视图质量评估 import System as V9
from 人员框几何校正 import adjust

class System(V9):
    def __init__(self, mode='v10', *args, **kwargs):
        self.correct = mode == 'v10'
        super().__init__('trial' if self.correct else mode, *args, **kwargs)

    def __call__(self, im):
        pred = super().__call__(im)
        if not self.correct:
            return pred
        start = time.perf_counter()
        result = adjust(pred, im.shape[:2])
        self.correction_ms = (time.perf_counter()-start)*1000
        # Count geometry even in the model total for conservative timing.
        self.ms += self.correction_ms
        return result
