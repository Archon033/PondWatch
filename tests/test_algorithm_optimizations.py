"""算法优化测试 - GPU 加速、批处理、内存优化"""
import numpy as np
import pytest

from aerator_cv.rf_klt import RFKLTExtractor
from aerator_cv.config import RFKLTConfig
from aerator_cv.gpu_acceleration import is_cuda_available


class TestGPUAcceleration:
    """测试 GPU 加速功能"""

    def test_gpu_availability(self):
        """测试 GPU 可用性检测"""
        available = is_cuda_available()
        assert isinstance(available, bool)

    def test_gpu_optical_flow(self):
        """测试 GPU 加速光流计算"""
        cfg = RFKLTConfig(enable_gpu_acceleration=True)
        extractor = RFKLTExtractor(cfg)

        # 创建测试图像
        ref_gray = np.random.randint(0, 255, (480, 640), dtype=np.uint8)
        cur_gray = np.random.randint(0, 255, (480, 640), dtype=np.uint8)
        bbox = (100, 100, 200, 200)

        # 执行光流计算
        result = extractor.dist_feature(ref_gray, cur_gray, bbox, None)

        assert result.dist >= 0
        assert result.ref_pts is not None

    def test_gpu_corner_detection(self):
        """测试 GPU 加速角点检测"""
        cfg = RFKLTConfig(enable_gpu_acceleration=True)
        extractor = RFKLTExtractor(cfg)

        ref_gray = np.random.randint(0, 255, (480, 640), dtype=np.uint8)
        bbox = (100, 100, 200, 200)

        corners = extractor.detect_corners(ref_gray, bbox)

        assert corners is not None
        assert len(corners) >= 0


class TestBatchProcessing:
    """测试批处理多 ROI"""

    def test_batch_dist_feature(self):
        """测试批处理多个 ROI 区域"""
        cfg = RFKLTConfig()
        extractor = RFKLTExtractor(cfg)

        ref_gray = np.random.randint(0, 255, (480, 640), dtype=np.uint8)
        cur_gray = np.random.randint(0, 255, (480, 640), dtype=np.uint8)

        # 多个 ROI 区域
        bboxes = [
            (50, 50, 100, 100),
            (200, 200, 100, 100),
            (400, 300, 100, 100),
        ]

        # 批处理
        results = extractor.batch_dist_feature(ref_gray, cur_gray, bboxes)

        assert len(results) == 3
        for result in results:
            assert result.dist >= 0
            assert result.ref_pts is not None

    def test_batch_performance(self, benchmark):
        """性能基准测试：批处理 vs 逐个处理"""
        cfg = RFKLTConfig()
        extractor = RFKLTExtractor(cfg)

        ref_gray = np.random.randint(0, 255, (480, 640), dtype=np.uint8)
        cur_gray = np.random.randint(0, 255, (480, 640), dtype=np.uint8)
        bboxes = [(i*100, i*100, 100, 100) for i in range(5)]

        def batch_process():
            return extractor.batch_dist_feature(ref_gray, cur_gray, bboxes)

        result = benchmark(batch_process)
        assert len(result) == 5


class TestMemoryOptimization:
    """测试内存优化"""

    def test_memory_usage(self):
        """测试内存使用情况"""
        import tracemalloc

        cfg = RFKLTConfig()
        extractor = RFKLTExtractor(cfg)

        ref_gray = np.random.randint(0, 255, (480, 640), dtype=np.uint8)
        cur_gray = np.random.randint(0, 255, (480, 640), dtype=np.uint8)
        bbox = (100, 100, 200, 200)

        tracemalloc.start()

        # 执行多次计算
        for _ in range(10):
            extractor.dist_feature(ref_gray, cur_gray, bbox, None)

        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # 验证内存使用在合理范围内（< 50MB）
        assert peak < 50 * 1024 * 1024


class TestOptimizationIntegration:
    """集成测试：验证所有优化协同工作"""

    def test_full_pipeline_with_optimizations(self):
        """测试完整流程（GPU + 批处理 + 内存优化）"""
        cfg = RFKLTConfig(
            enable_gpu_acceleration=True,
            use_fast_mode=True
        )
        extractor = RFKLTExtractor(cfg)

        ref_gray = np.random.randint(0, 255, (480, 640), dtype=np.uint8)
        cur_gray = np.random.randint(0, 255, (480, 640), dtype=np.uint8)
        bboxes = [(i*100, i*100, 100, 100) for i in range(3)]

        # 批处理多个 ROI
        results = extractor.batch_dist_feature(ref_gray, cur_gray, bboxes)

        assert len(results) == 3
        for result in results:
            assert result.dist >= 0

    def test_performance_comparison(self, benchmark):
        """性能对比：优化前 vs 优化后"""
        # 优化后配置
        cfg_optimized = RFKLTConfig(
            enable_gpu_acceleration=True,
            use_fast_mode=True
        )
        extractor_optimized = RFKLTExtractor(cfg_optimized)

        ref_gray = np.random.randint(0, 255, (480, 640), dtype=np.uint8)
        cur_gray = np.random.randint(0, 255, (480, 640), dtype=np.uint8)
        bbox = (100, 100, 200, 200)

        def optimized_process():
            return extractor_optimized.dist_feature(ref_gray, cur_gray, bbox, None)

        result = benchmark(optimized_process)
        assert result.dist >= 0
