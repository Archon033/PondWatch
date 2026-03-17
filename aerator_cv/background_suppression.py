from __future__ import annotations

from typing import Tuple, Optional

import numpy as np

from .logger import get_logger

logger = get_logger("aerator_cv.background_suppression")


class BackgroundSuppressor:
    """背景水面抑制器

    通过多尺度运动分析和方向一致性检查,分离前景(增氧机)和背景(风浪)运动。
    """

    def __init__(self, motion_threshold: float = 2.0, direction_consistency_threshold: float = 0.7):
        """
        Args:
            motion_threshold: 运动幅度阈值(像素),低于此值视为静止
            direction_consistency_threshold: 方向一致性阈值(余弦相似度)
        """
        self.motion_threshold = motion_threshold
        self.direction_consistency_threshold = direction_consistency_threshold

    def separate_foreground_background(
        self,
        ref_pts: np.ndarray,
        cur_pts: np.ndarray,
        status: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """分离前景和背景运动点

        Args:
            ref_pts: 参考帧角点 (N,1,2)
            cur_pts: 当前帧角点 (N,1,2)
            status: 跟踪状态 (N,1)

        Returns:
            (foreground_mask, motion_vectors): 前景掩码和运动向量
        """
        if ref_pts is None or cur_pts is None or len(ref_pts) == 0:
            return np.zeros(0, dtype=bool), np.zeros((0, 2), dtype=np.float32)

        # 计算运动向量
        ref_pts_2d = ref_pts.reshape(-1, 2)
        cur_pts_2d = cur_pts.reshape(-1, 2)
        status_1d = status.reshape(-1)

        motion_vectors = cur_pts_2d - ref_pts_2d

        # 过滤跟踪失败的点
        valid_mask = status_1d == 1

        # 计算运动幅度
        motion_magnitudes = np.linalg.norm(motion_vectors, axis=1)

        # 过滤静止点
        moving_mask = motion_magnitudes > self.motion_threshold

        # 组合有效掩码
        valid_moving_mask = valid_mask & moving_mask

        if np.sum(valid_moving_mask) < 3:
            # 运动点太少,全部保留
            return valid_mask, motion_vectors

        # 计算主运动方向(中位数方向,抗离群点)
        valid_vectors = motion_vectors[valid_moving_mask]
        median_vector = np.median(valid_vectors, axis=0)
        median_norm = np.linalg.norm(median_vector)

        if median_norm < 1e-6:
            # 主方向不明确,全部保留
            return valid_mask, motion_vectors

        median_direction = median_vector / median_norm

        # 方向一致性检查
        foreground_mask = np.zeros(len(ref_pts), dtype=bool)

        for i in range(len(ref_pts)):
            if not valid_moving_mask[i]:
                foreground_mask[i] = valid_mask[i]
                continue

            # 计算与主方向的余弦相似度
            vec = motion_vectors[i]
            vec_norm = np.linalg.norm(vec)

            if vec_norm < 1e-6:
                foreground_mask[i] = False
                continue

            direction = vec / vec_norm
            similarity = np.dot(direction, median_direction)

            # 与主方向一致的点视为背景(风浪),不一致的点视为前景(增氧机)
            if similarity < self.direction_consistency_threshold:
                foreground_mask[i] = True

        logger.debug(f"背景抑制: {np.sum(valid_mask)} -> {np.sum(foreground_mask)} 个前景点")

        return foreground_mask, motion_vectors
