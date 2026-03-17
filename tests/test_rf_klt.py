"""单元测试 - RF-KLT 特征提取"""
import unittest
import numpy as np
import cv2

from aerator_cv.config import RFKLTConfig
from aerator_cv.rf_klt import RFKLTExtractor, RFKLTResult


class TestRFKLTExtractor(unittest.TestCase):
    """RF-KLT 特征提取器测试"""

    def setUp(self):
        """测试前准备"""
        self.cfg = RFKLTConfig()
        self.extractor = RFKLTExtractor(self.cfg)

        # 创建结构化测试图像（棋盘格）
        self.test_img = self._create_checkerboard(480, 640, 40)
        self.bbox = (100, 100, 200, 200)

    def _create_checkerboard(self, height, width, square_size):
        """创建棋盘格图像"""
        img = np.zeros((height, width), dtype=np.uint8)
        for i in range(0, height, square_size):
            for j in range(0, width, square_size):
                if (i // square_size + j // square_size) % 2 == 0:
                    img[i:i+square_size, j:j+square_size] = 255
        return img

    def test_detect_corners(self):
        """测试角点检测"""
        corners = self.extractor.detect_corners(self.test_img, self.bbox)

        self.assertIsNotNone(corners)
        self.assertIsInstance(corners, np.ndarray)
        self.assertLessEqual(len(corners), self.cfg.max_corners)

    def test_detect_corners_empty_roi(self):
        """测试空 ROI 的角点检测"""
        empty_bbox = (0, 0, 0, 0)
        corners = self.extractor.detect_corners(self.test_img, empty_bbox)

        self.assertEqual(len(corners), 0)

    def test_detect_corners_with_quality_filter(self):
        """测试带质量过滤的角点检测"""
        cfg = RFKLTConfig(min_corner_quality=0.01)
        extractor = RFKLTExtractor(cfg)
        corners = extractor.detect_corners(self.test_img, self.bbox)

        self.assertIsNotNone(corners)

    def test_lk_optical_flow(self):
        """测试光流跟踪"""
        ref_pts = self.extractor.detect_corners(self.test_img, self.bbox)
        shifted_img = np.roll(self.test_img, 5, axis=1)

        cur_pts, status = self.extractor._lk(self.test_img, shifted_img, ref_pts, max_level=3)

        if ref_pts is not None and len(ref_pts) > 0:
            self.assertIsNotNone(cur_pts)
            self.assertIsNotNone(status)

    def test_lk_with_empty_points(self):
        """测试空角点的光流跟踪"""
        empty_pts = np.zeros((0, 1, 2), dtype=np.float32)
        cur_pts, status = self.extractor._lk(self.test_img, self.test_img, empty_pts, max_level=3)

        self.assertIsNone(cur_pts)
        self.assertIsNone(status)

    def test_dist_feature(self):
        """测试距离特征计算"""
        ref_img = self.test_img.copy()
        cur_img = np.roll(self.test_img, 2, axis=1)

        result = self.extractor.dist_feature(ref_img, cur_img, self.bbox, None)

        self.assertIsNotNone(result)
        self.assertGreaterEqual(result.dist, 0.0)
        self.assertIsNotNone(result.ref_pts)

    def test_dist_feature_with_corner_refresh(self):
        """测试角点动态补充"""
        cfg = RFKLTConfig(enable_corner_refresh=True, corner_refresh_threshold=3)
        extractor = RFKLTExtractor(cfg)

        few_pts = np.array([[[100.0, 100.0]], [[110.0, 110.0]]], dtype=np.float32)
        result = extractor.dist_feature(self.test_img, self.test_img, self.bbox, few_pts)

        self.assertIsNotNone(result.ref_pts)

    def test_dist_feature_with_motion_consistency(self):
        """测试运动一致性检查"""
        cfg = RFKLTConfig(enable_motion_consistency=True)
        extractor = RFKLTExtractor(cfg)

        result = extractor.dist_feature(self.test_img, self.test_img, self.bbox, None)

        self.assertIsNotNone(result)

    def test_dist_series(self):
        """测试距离序列计算"""
        frames = [np.roll(self.test_img, i, axis=1) for i in range(10)]

        dist_list, ref_pts = self.extractor.dist_series(
            self.test_img, frames, self.bbox
        )

        self.assertEqual(len(dist_list), len(frames))
        self.assertIsNotNone(ref_pts)
        self.assertTrue(all(isinstance(d, float) for d in dist_list))

    def test_fast_mode(self):
        """测试快速模式"""
        cfg = RFKLTConfig(use_fast_mode=True)
        extractor = RFKLTExtractor(cfg)

        result = extractor.dist_feature(self.test_img, self.test_img, self.bbox, None)

        self.assertIsNotNone(result)


class TestRFKLTConfig(unittest.TestCase):
    """RF-KLT 配置测试"""

    def test_default_config(self):
        """测试默认配置"""
        cfg = RFKLTConfig()

        self.assertEqual(cfg.max_corners, 15)
        self.assertEqual(cfg.max_level, 2)
        self.assertEqual(cfg.criteria_count, 10)

    def test_fast_mode(self):
        """测试快速模式"""
        cfg = RFKLTConfig(use_fast_mode=True)

        self.assertTrue(cfg.use_fast_mode)


if __name__ == '__main__':
    unittest.main()
