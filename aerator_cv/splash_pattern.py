"""水花运动模式建模模块"""
from __future__ import annotations

import cv2
import numpy as np

from .logger import get_logger

logger = get_logger("aerator_cv.splash_pattern")


class SplashPatternAnalyzer:
    """水花运动模式分析器

    通过频域特征和纹理复杂度判断 ROI 是否为水花运动模式。
    """

    def __init__(self, frequency_threshold: float = 0.5, texture_threshold: float = 0.3):
        self.frequency_threshold = frequency_threshold
        self.texture_threshold = texture_threshold

    def extract_frequency_features(self, roi_image: np.ndarray) -> float:
        """提取频域特征(高频能量占比)"""
        if roi_image.size == 0:
            return 0.0

        f = np.fft.fft2(roi_image)
        fshift = np.fft.fftshift(f)
        magnitude = np.abs(fshift)

        h, w = magnitude.shape
        cy, cx = h // 2, w // 2
        magnitude[cy-2:cy+2, cx-2:cx+2] = 0

        radius = min(h, w) // 4
        y, x = np.ogrid[:h, :w]
        mask = (y - cy)**2 + (x - cx)**2 > radius**2

        high_freq = float(np.sum(magnitude[mask]))
        total = float(np.sum(magnitude))

        return high_freq / (total + 1e-6) if total > 1e-6 else 0.0

    def compute_texture_complexity(self, roi_image: np.ndarray) -> float:
        """计算纹理复杂度(基于梯度方差)"""
        if roi_image.size == 0:
            return 0.0

        grad_x = cv2.Sobel(roi_image, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(roi_image, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag = np.sqrt(grad_x**2 + grad_y**2)

        return float(np.std(grad_mag) / 100.0)  # 归一化

    def is_splash_pattern(self, roi_image: np.ndarray) -> bool:
        """判断是否为水花运动模式"""
        freq_feature = self.extract_frequency_features(roi_image)
        texture_feature = self.compute_texture_complexity(roi_image)

        is_splash = (freq_feature > self.frequency_threshold and
                     texture_feature > self.texture_threshold)

        logger.debug(f"水花模式检测: freq={freq_feature:.3f}, texture={texture_feature:.3f}, is_splash={is_splash}")
        return is_splash
