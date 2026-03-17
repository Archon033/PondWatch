from __future__ import annotations

from collections import deque
from typing import Deque, Iterable, List, Tuple

import numpy as np

from .config import EWMAConfig
from .logger import get_logger

logger = get_logger("aerator_cv.ewma")


class SlidingEWMA:
    """按论文公式(3-12)的"有限窗口"EWMA 计算。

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
        # 权重从"当前帧"往过去衰减：w0=1, w1=(1-a), w2=(1-a)^2, ...
        arr = np.array(list(self.buf), dtype=np.float32)
        n = arr.shape[0]
        powers = np.arange(n-1, -1, -1, dtype=np.float32)  # oldest -> largest power
        weights = (1.0 - alpha) ** powers
        weights_sum = np.sum(weights)
        if weights_sum < 1e-6 or not np.isfinite(weights_sum):
            return float(arr[-1]) if len(arr) > 0 else 0.0
        y = float(np.sum(arr * weights) / (weights_sum + 1e-6))
        return y


class AdaptiveSlidingEWMA:
    """自适应 EWMA - 根据信号变化率动态调整窗口大小

    当信号变化剧烈时（增氧机工作），使用较短窗口快速响应；
    当信号稳定时（增氧机停止），使用较长窗口平滑噪声。
    """

    def __init__(self, cfg: EWMAConfig, min_window_ratio: float = 0.5, max_window_ratio: float = 2.0):
        """初始化自适应 EWMA

        Args:
            cfg: EWMA 配置
            min_window_ratio: 最小窗口长度比例（相对于默认窗口）
            max_window_ratio: 最大窗口长度比例（相对于默认窗口）
        """
        self.cfg = cfg
        self.base_window_len = cfg.window_len
        self.min_window_len = max(1, int(self.base_window_len * min_window_ratio))
        self.max_window_len = int(self.base_window_len * max_window_ratio)
        self.current_window_len = self.base_window_len

        # 使用最大窗口长度初始化缓冲区
        self.buf: Deque[float] = deque(maxlen=self.max_window_len)
        self.variance_buf: Deque[float] = deque(maxlen=10)  # 用于计算方差的缓冲区

    def reset(self) -> None:
        self.buf.clear()
        self.variance_buf.clear()
        self.current_window_len = self.base_window_len

    def _estimate_variance(self) -> float:
        """估计信号方差"""
        if len(self.variance_buf) < 2:
            return 0.0
        return float(np.var(list(self.variance_buf)))

    def _adapt_window_size(self, variance: float):
        """根据方差自适应调整窗口大小

        高方差（信号变化剧烈）→ 短窗口（快速响应）
        低方差（信号稳定）→ 长窗口（平滑噪声）
        """
        # 方差阈值（可以根据实际情况调整）
        low_variance_threshold = 1.0
        high_variance_threshold = 10.0

        if variance < low_variance_threshold:
            # 低方差 → 增加窗口长度
            target_window = min(self.current_window_len + 1, self.max_window_len)
        elif variance > high_variance_threshold:
            # 高方差 → 减少窗口长度
            target_window = max(self.current_window_len - 1, self.min_window_len)
        else:
            # 中等方差 → 保持当前窗口
            target_window = self.current_window_len

        if target_window != self.current_window_len:
            self.current_window_len = target_window
            logger.debug(f"自适应 EWMA 窗口调整: {self.current_window_len} (方差: {variance:.2f})")

    def update(self, x: float) -> float:
        """更新 EWMA 值

        Args:
            x: 新的输入值

        Returns:
            EWMA 平滑后的值
        """
        self.buf.append(float(x))
        self.variance_buf.append(float(x))

        # 估计方差并自适应调整窗口
        if len(self.variance_buf) >= 5:
            variance = self._estimate_variance()
            self._adapt_window_size(variance)

        # 使用当前窗口长度计算 EWMA
        alpha = float(self.cfg.alpha)
        window_data = list(self.buf)[-self.current_window_len:]  # 只使用最近的 current_window_len 个数据
        arr = np.array(window_data, dtype=np.float32)
        n = arr.shape[0]

        if n == 0:
            return float(x)

        powers = np.arange(n-1, -1, -1, dtype=np.float32)
        weights = (1.0 - alpha) ** powers
        weights_sum = np.sum(weights)
        if weights_sum < 1e-6 or not np.isfinite(weights_sum):
            return float(arr[-1]) if len(arr) > 0 else float(x)
        y = float(np.sum(arr * weights) / (weights_sum + 1e-6))
        return y

    def get_current_window_len(self) -> int:
        """获取当前窗口长度"""
        return self.current_window_len


def build_2d_features(dist_series: Iterable[float], cfg: EWMAConfig) -> np.ndarray:
    """把 Dist 时间序列转换为二维特征 [Dist_t, EWMA_t]。"""
    ew = SlidingEWMA(cfg)
    feats: List[Tuple[float, float]] = []
    for x in dist_series:
        y = ew.update(float(x))
        feats.append((float(x), float(y)))
    return np.array(feats, dtype=np.float32)


def build_2d_features_adaptive(dist_series: Iterable[float], cfg: EWMAConfig) -> np.ndarray:
    """使用自适应 EWMA 把 Dist 时间序列转换为二维特征 [Dist_t, EWMA_t]。"""
    ew = AdaptiveSlidingEWMA(cfg)
    feats: List[Tuple[float, float]] = []
    for x in dist_series:
        y = ew.update(float(x))
        feats.append((float(x), float(y)))
    return np.array(feats, dtype=np.float32)
