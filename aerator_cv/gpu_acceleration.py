"""GPU 加速支持模块"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from .logger import get_logger

logger = get_logger("aerator_cv.gpu_acceleration")


class GPUAccelerator:
    """GPU 加速器 - 使用 OpenCV CUDA 模块加速计算"""

    def __init__(self):
        self.cuda_available = False
        self.device_count = 0

        try:
            # 检查 CUDA 是否可用
            self.device_count = cv2.cuda.getCudaEnabledDeviceCount()
            if self.device_count > 0:
                self.cuda_available = True
                device_info = cv2.cuda.getDevice()
                logger.info(f"CUDA 可用，设备数量: {self.device_count}, 当前设备: {device_info}")
            else:
                logger.warning("未检测到 CUDA 设备，将使用 CPU")
        except Exception as e:
            logger.warning(f"CUDA 初始化失败: {e}，将使用 CPU")

    def is_available(self) -> bool:
        """检查 GPU 是否可用"""
        return self.cuda_available

    def upload(self, img: np.ndarray) -> cv2.cuda.GpuMat:
        """上传图像到 GPU

        Args:
            img: CPU 图像

        Returns:
            GPU 图像
        """
        if not self.cuda_available:
            raise RuntimeError("CUDA 不可用")

        return cv2.cuda.GpuMat(img)

    def download(self, gpu_img: cv2.cuda.GpuMat) -> np.ndarray:
        """从 GPU 下载图像

        Args:
            gpu_img: GPU 图像

        Returns:
            CPU 图像
        """
        return gpu_img.download()

    def gaussian_blur(self, img: np.ndarray, ksize: Tuple[int, int], sigma: float = 0) -> np.ndarray:
        """GPU 加速的高斯模糊

        Args:
            img: 输入图像
            ksize: 核大小
            sigma: 标准差

        Returns:
            模糊后的图像
        """
        if not self.cuda_available:
            return cv2.GaussianBlur(img, ksize, sigma)

        try:
            gpu_img = self.upload(img)
            gaussian_filter = cv2.cuda.createGaussianFilter(
                gpu_img.type(), -1, ksize, sigma
            )
            gpu_result = gaussian_filter.apply(gpu_img)
            return self.download(gpu_result)
        except Exception as e:
            logger.warning(f"GPU 高斯模糊失败，回退到 CPU: {e}")
            return cv2.GaussianBlur(img, ksize, sigma)

    def resize(self, img: np.ndarray, dsize: Tuple[int, int], interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
        """GPU 加速的图像缩放

        Args:
            img: 输入图像
            dsize: 目标尺寸 (width, height)
            interpolation: 插值方法

        Returns:
            缩放后的图像
        """
        if not self.cuda_available:
            return cv2.resize(img, dsize, interpolation=interpolation)

        try:
            gpu_img = self.upload(img)
            gpu_result = cv2.cuda.resize(gpu_img, dsize, interpolation=interpolation)
            return self.download(gpu_result)
        except Exception as e:
            logger.warning(f"GPU 缩放失败，回退到 CPU: {e}")
            return cv2.resize(img, dsize, interpolation=interpolation)

    def cvt_color(self, img: np.ndarray, code: int) -> np.ndarray:
        """GPU 加速的颜色空间转换

        Args:
            img: 输入图像
            code: 转换代码（如 cv2.COLOR_BGR2GRAY）

        Returns:
            转换后的图像
        """
        if not self.cuda_available:
            return cv2.cvtColor(img, code)

        try:
            gpu_img = self.upload(img)
            gpu_result = cv2.cuda.cvtColor(gpu_img, code)
            return self.download(gpu_result)
        except Exception as e:
            logger.warning(f"GPU 颜色转换失败，回退到 CPU: {e}")
            return cv2.cvtColor(img, code)

    def calc_optical_flow_pyr_lk(
        self,
        prev_gray: np.ndarray,
        next_gray: np.ndarray,
        prev_pts: np.ndarray,
        win_size: Tuple[int, int],
        max_level: int
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """GPU 加速的金字塔 LK 光流

        Args:
            prev_gray: 前一帧灰度图
            next_gray: 当前帧灰度图
            prev_pts: 前一帧特征点
            win_size: 窗口大小
            max_level: 金字塔层数

        Returns:
            (当前帧特征点, 状态)
        """
        if not self.cuda_available:
            # 回退到 CPU
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray, next_gray, prev_pts, None,
                winSize=win_size,
                maxLevel=max_level
            )
            return next_pts, status

        try:
            # 上传到 GPU
            gpu_prev = self.upload(prev_gray)
            gpu_next = self.upload(next_gray)
            gpu_prev_pts = cv2.cuda.GpuMat(prev_pts)

            # 创建稀疏光流对象
            sparse_flow = cv2.cuda.SparsePyrLKOpticalFlow_create(
                winSize=win_size,
                maxLevel=max_level
            )

            # 计算光流
            gpu_next_pts, gpu_status = sparse_flow.calc(
                gpu_prev, gpu_next, gpu_prev_pts
            )

            # 下载结果
            next_pts = self.download(gpu_next_pts)
            status = self.download(gpu_status)

            return next_pts, status

        except Exception as e:
            logger.warning(f"GPU 光流计算失败，回退到 CPU: {e}")
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray, next_gray, prev_pts, None,
                winSize=win_size,
                maxLevel=max_level
            )
            return next_pts, status

    def good_features_to_track(
        self,
        img: np.ndarray,
        max_corners: int,
        quality_level: float,
        min_distance: float,
        mask: Optional[np.ndarray] = None
    ) -> Optional[np.ndarray]:
        """GPU 加速的角点检测

        Args:
            img: 输入图像
            max_corners: 最大角点数
            quality_level: 质量阈值
            min_distance: 最小距离
            mask: 掩码

        Returns:
            角点坐标
        """
        if not self.cuda_available:
            return cv2.goodFeaturesToTrack(
                img, max_corners, quality_level, min_distance, mask=mask
            )

        try:
            gpu_img = self.upload(img)
            gpu_mask = self.upload(mask) if mask is not None else None

            # 创建角点检测器
            detector = cv2.cuda.createGoodFeaturesToTrackDetector(
                img.dtype, max_corners, quality_level, min_distance
            )

            # 检测角点
            gpu_corners = detector.detect(gpu_img, gpu_mask)

            # 下载结果
            corners = self.download(gpu_corners)

            # 转换格式以匹配 CPU 版本
            if corners is not None and len(corners) > 0:
                corners = corners.reshape(-1, 1, 2).astype(np.float32)

            return corners

        except Exception as e:
            logger.warning(f"GPU 角点检测失败，回退到 CPU: {e}")
            return cv2.goodFeaturesToTrack(
                img, max_corners, quality_level, min_distance, mask=mask
            )


# 全局 GPU 加速器实例
_gpu_accelerator: Optional[GPUAccelerator] = None


def get_gpu_accelerator() -> GPUAccelerator:
    """获取全局 GPU 加速器实例"""
    global _gpu_accelerator
    if _gpu_accelerator is None:
        _gpu_accelerator = GPUAccelerator()
    return _gpu_accelerator


def is_cuda_available() -> bool:
    """检查 CUDA 是否可用"""
    return get_gpu_accelerator().is_available()
