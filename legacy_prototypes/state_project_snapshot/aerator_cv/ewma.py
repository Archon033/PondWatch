from __future__ import annotations

from collections import deque
from typing import Deque, Iterable, List, Tuple

import numpy as np

from .config import EWMAConfig


class SlidingEWMA:
    """按论文公式(3-12)的“有限窗口”EWMA 计算。

    论文公式写成显式加权平均（并做归一化），这里用滑窗 + 权重实现，
    与公式更贴近；窗口长度默认约为 1 秒（与 fps 相关）。
    """

    def __init__(self, cfg: EWMAConfig):
        self.cfg = cfg
        self.buf: Deque[float] = deque(maxlen=cfg.window_len)

    def reset(self) -> None:
        self.buf.clear()

    def update(self, x: float) -> float:
        self.buf.append(float(x))
        alpha = float(self.cfg.alpha)
        # 权重从“当前帧”往过去衰减：w0=1, w1=(1-a), w2=(1-a)^2, ...
        arr = np.array(list(self.buf), dtype=np.float32)
        n = arr.shape[0]
        powers = np.arange(n-1, -1, -1, dtype=np.float32)  # oldest -> largest power
        weights = (1.0 - alpha) ** powers
        y = float(np.sum(arr * weights) / (np.sum(weights) + 1e-9))
        return y


def build_2d_features(dist_series: Iterable[float], cfg: EWMAConfig) -> np.ndarray:
    """把 Dist 时间序列转换为二维特征 [Dist_t, EWMA_t]。"""
    ew = SlidingEWMA(cfg)
    feats: List[Tuple[float, float]] = []
    for x in dist_series:
        y = ew.update(float(x))
        feats.append((float(x), float(y)))
    return np.array(feats, dtype=np.float32)
