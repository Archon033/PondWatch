"""单元测试 - EWMA 平滑模块"""
import unittest
import numpy as np

from aerator_cv.config import EWMAConfig
from aerator_cv.ewma import SlidingEWMA, AdaptiveSlidingEWMA, build_2d_features, build_2d_features_adaptive


class TestSlidingEWMA(unittest.TestCase):
    """SlidingEWMA 测试"""

    def setUp(self):
        self.cfg = EWMAConfig(fps=10.0, window_seconds=1.0)
        self.ewma = SlidingEWMA(self.cfg)

    def test_update_single_value(self):
        """测试单个值更新"""
        result = self.ewma.update(5.0)
        self.assertAlmostEqual(result, 5.0, places=5)

    def test_update_series(self):
        """测试序列更新"""
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        results = [self.ewma.update(v) for v in values]

        self.assertEqual(len(results), len(values))
        self.assertTrue(all(isinstance(r, float) for r in results))
        self.assertTrue(results[-1] > results[0])

    def test_reset(self):
        """测试重置"""
        self.ewma.update(10.0)
        self.ewma.reset()
        result = self.ewma.update(5.0)
        self.assertAlmostEqual(result, 5.0, places=5)

    def test_window_limit(self):
        """测试窗口长度限制"""
        for i in range(20):
            self.ewma.update(float(i))
        self.assertLessEqual(len(self.ewma.buf), 20)


class TestAdaptiveSlidingEWMA(unittest.TestCase):
    """AdaptiveSlidingEWMA 测试"""

    def setUp(self):
        self.cfg = EWMAConfig(fps=10.0, window_seconds=1.0)
        self.adaptive_ewma = AdaptiveSlidingEWMA(self.cfg)

    def test_update_stable_signal(self):
        """测试稳定信号"""
        stable_values = [5.0] * 20
        for v in stable_values:
            self.adaptive_ewma.update(v)

        window_len = self.adaptive_ewma.get_current_window_len()
        self.assertGreaterEqual(window_len, self.adaptive_ewma.base_window_len)

    def test_update_varying_signal(self):
        """测试变化信号"""
        varying_values = [float(i % 10) for i in range(20)]
        for v in varying_values:
            self.adaptive_ewma.update(v)

        self.assertGreater(len(self.adaptive_ewma.buf), 0)

    def test_reset(self):
        """测试重置"""
        self.adaptive_ewma.update(10.0)
        self.adaptive_ewma.reset()
        self.assertEqual(len(self.adaptive_ewma.buf), 0)
        self.assertEqual(self.adaptive_ewma.current_window_len, self.adaptive_ewma.base_window_len)


class TestBuild2DFeatures(unittest.TestCase):
    """二维特征构建测试"""

    def setUp(self):
        self.cfg = EWMAConfig(fps=10.0, window_seconds=1.0)
        self.dist_series = [1.0, 2.0, 3.0, 4.0, 5.0]

    def test_build_2d_features(self):
        """测试标准二维特征构建"""
        features = build_2d_features(self.dist_series, self.cfg)

        self.assertEqual(features.shape, (len(self.dist_series), 2))
        self.assertTrue(np.all(features[:, 0] == self.dist_series))

    def test_build_2d_features_adaptive(self):
        """测试自适应二维特征构建"""
        features = build_2d_features_adaptive(self.dist_series, self.cfg)

        self.assertEqual(features.shape, (len(self.dist_series), 2))
        self.assertTrue(np.all(features[:, 0] == self.dist_series))

    def test_empty_series(self):
        """测试空序列"""
        features = build_2d_features([], self.cfg)
        self.assertEqual(len(features), 0)


if __name__ == '__main__':
    unittest.main()
