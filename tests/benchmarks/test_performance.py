"""性能基准测试 - RF-KLT 与 EWMA"""
import importlib.util

import numpy as np
import pytest

from aerator_cv.rf_klt import RFKLTExtractor
from aerator_cv.ewma import SlidingEWMA, AdaptiveSlidingEWMA
from aerator_cv.config import RFKLTConfig, EWMAConfig


@pytest.fixture
def test_frame():
    """生成测试帧 - 640x480灰度图"""
    img = np.zeros((480, 640), dtype=np.uint8)
    for i in range(0, 480, 40):
        for j in range(0, 640, 40):
            if (i // 40 + j // 40) % 2 == 0:
                img[i:i+40, j:j+40] = 255
    return img


@pytest.fixture
def test_bbox():
    """测试 ROI 区域"""
    return (100, 100, 200, 200)


class TestRFKLTPerformance:
    """RF-KLT特征提取性能测试"""

    def test_detect_corners_benchmark(self, test_frame, test_bbox, benchmark):
        """基准测试: 角点检测"""
        cfg = RFKLTConfig()
        extractor = RFKLTExtractor(cfg)

        result = benchmark(extractor.detect_corners, test_frame, test_bbox)
        assert result is not None

    def test_dist_feature_benchmark(self, test_frame, test_bbox, benchmark):
        """基准测试: 距离特征计算"""
        cfg = RFKLTConfig(
            enable_adaptive_threshold=False,
            enable_background_suppression=False,
            enable_splash_pattern_modeling=False,
            enable_failure_detection=False,
        )
        extractor = RFKLTExtractor(cfg)
        shifted_frame = np.roll(test_frame, 5, axis=1)

        result = benchmark(extractor.dist_feature, test_frame, shifted_frame, test_bbox, None)
        assert result is not None
        assert result.dist >= 0.0

    def test_dist_series_benchmark(self, test_frame, test_bbox, benchmark):
        """基准测试: 距离序列计算"""
        cfg = RFKLTConfig(
            enable_adaptive_threshold=False,
            enable_background_suppression=False,
            enable_splash_pattern_modeling=False,
            enable_failure_detection=False,
        )
        extractor = RFKLTExtractor(cfg)
        frames = [np.roll(test_frame, i, axis=1) for i in range(10)]

        dist_list, ref_pts = benchmark(extractor.dist_series, test_frame, frames, test_bbox)
        assert len(dist_list) == 10


class TestEWMAPerformance:
    """EWMA平滑性能测试"""

    def test_sliding_ewma_update_benchmark(self, benchmark):
        """基准测试: SlidingEWMA更新"""
        cfg = EWMAConfig(fps=10.0, window_seconds=1.0)

        def update_series():
            ewma = SlidingEWMA(cfg)
            for i in range(100):
                ewma.update(float(i))
            return ewma.update(100.0)

        result = benchmark(update_series)
        assert isinstance(result, float)

    def test_adaptive_ewma_update_benchmark(self, benchmark):
        """基准测试: AdaptiveSlidingEWMA更新"""
        cfg = EWMAConfig(fps=10.0, window_seconds=1.0)

        def update_series():
            adaptive_ewma = AdaptiveSlidingEWMA(cfg)
            for i in range(100):
                adaptive_ewma.update(float(i % 10))
            return adaptive_ewma.update(5.0)

        result = benchmark(update_series)
        assert isinstance(result, float)


class TestEndToEndPerformance:
    """端到端性能测试"""

    def test_full_pipeline_benchmark(self, test_frame, test_bbox, benchmark):
        """基准测试: RF-KLT + EWMA 完整处理流程"""
        rf_cfg = RFKLTConfig(
            enable_adaptive_threshold=False,
            enable_background_suppression=False,
            enable_splash_pattern_modeling=False,
            enable_failure_detection=False,
        )
        ewma_cfg = EWMAConfig(fps=10.0, window_seconds=1.0)

        extractor = RFKLTExtractor(rf_cfg)

        def full_pipeline():
            ewma = SlidingEWMA(ewma_cfg)
            shifted_frame = np.roll(test_frame, 2, axis=1)
            rf_result = extractor.dist_feature(test_frame, shifted_frame, test_bbox, None)
            return ewma.update(rf_result.dist)

        result = benchmark(full_pipeline)
        assert isinstance(result, float)


if __name__ == '__main__':
    args = [__file__, '-v']
    if importlib.util.find_spec("pytest_benchmark") is not None:
        args.append('--benchmark-only')
    raise SystemExit(pytest.main(args))
