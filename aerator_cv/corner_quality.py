"""角点质量评分跟踪器"""
from __future__ import annotations

from typing import List

import numpy as np


class CornerQualityTracker:
    """角点质量评分跟踪器

    基于多维度指标评估角点质量:
    - 跟踪成功率 (40%): 角点被成功跟踪的比例
    - 平均跟踪误差 (30%): 跟踪位移的稳定性
    - 运动一致性 (20%): 与其他角点运动的一致性
    - 生命周期奖励 (10%): 长期稳定跟踪的奖励
    """

    def __init__(self, history_length: int = 30):
        self.history_length = history_length
        self.track_success: List[bool] = []
        self.track_errors: List[float] = []
        self.motion_consistency: List[float] = []
        self.lifetime = 0

    def update(self, success: bool, error: float = 0.0, consistency: float = 1.0):
        """更新质量指标"""
        self.track_success.append(success)
        if success:
            self.track_errors.append(error)
            self.motion_consistency.append(consistency)
            self.lifetime += 1

        if len(self.track_success) > self.history_length:
            self.track_success.pop(0)
        if len(self.track_errors) > self.history_length:
            self.track_errors.pop(0)
        if len(self.motion_consistency) > self.history_length:
            self.motion_consistency.pop(0)

    def get_quality_score(self) -> float:
        """计算综合质量分数 (0-1)"""
        if not self.track_success:
            return 0.0

        success_rate = sum(self.track_success) / len(self.track_success)

        if self.track_errors:
            avg_error = np.mean(self.track_errors)
            error_score = max(0.0, 1.0 - avg_error / 50.0)
        else:
            error_score = 0.0

        consistency_score = np.mean(self.motion_consistency) if self.motion_consistency else 0.0
        lifetime_score = min(1.0, self.lifetime / 100.0)

        quality = (success_rate * 0.4 +
                  error_score * 0.3 +
                  consistency_score * 0.2 +
                  lifetime_score * 0.1)

        return float(quality)
