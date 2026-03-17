"""自适应阈值管理器"""
from __future__ import annotations

from typing import List

import numpy as np


class AdaptiveThresholdManager:
    """自适应阈值管理器

    基于历史误差动态调整跟踪阈值，提高跟踪鲁棒性。
    """

    def __init__(
        self,
        base_threshold: float = 50.0,
        history_length: int = 100,
        percentile: float = 90.0,
        min_ratio: float = 0.5,
        max_ratio: float = 2.0
    ):
        """初始化自适应阈值管理器

        Args:
            base_threshold: 基准阈值
            history_length: 历史记录长度
            percentile: 用于计算阈值的百分位数
            min_ratio: 最小阈值比例（相对于基准阈值）
            max_ratio: 最大阈值比例（相对于基准阈值）
        """
        self.base_threshold = base_threshold
        self.history_length = history_length
        self.percentile = percentile
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio
        self.error_history: List[float] = []

    def update(self, error: float):
        """更新误差历史

        Args:
            error: 当前跟踪误差
        """
        if error > 0:
            self.error_history.append(error)
            if len(self.error_history) > self.history_length:
                self.error_history.pop(0)

    def get_threshold(self) -> float:
        """获取自适应阈值

        Returns:
            当前自适应阈值
        """
        if len(self.error_history) < 10:
            return self.base_threshold

        threshold = float(np.percentile(np.array(self.error_history), self.percentile))
        return float(np.clip(
            threshold,
            self.base_threshold * self.min_ratio,
            self.base_threshold * self.max_ratio
        ))

    def reset(self):
        """重置误差历史"""
        self.error_history.clear()
