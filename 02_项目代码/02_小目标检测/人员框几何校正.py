"""凌瞰 · 人员框几何校正

按画面中人员框的形状分布估计俯视缩短程度，限制几何调整。
"""
import numpy as np

def adjust(pred, hw, variant='scene'):
    result = pred.copy()
    box = result[:, :4]
    w,h = (box[:,2:] - box[:,:2]).T
    tiny = np.clip((22-h)/10,0,1) * (result[:,5] == 0)
    wide = np.clip((w / np.maximum(h,1)-.42)/.26,0,1)
    weight = tiny if variant=='size' else tiny * wide
    if variant == 'scene':
        # Broader silhouettes can indicate a steep viewing angle. Require
        # several confident, similarly shaped detections before correcting.
        reliable = (result[:,5] == 0) & (result[:,4] >= .25)
        support = (tiny * wide)[reliable].sum()
        strength = np.clip((support - 1) / max(3, .35 * reliable.sum()), 0, 1)
        weight = strength * tiny * (.5 + .5 * wide)
    dx = .10 * weight * w
    dy = .05 * weight * h
    up = .03 * weight * h
    box[:,0] += dx
    box[:,1] += dy - up
    box[:,2] -= dx
    box[:,3] -= dy + up
    return result
