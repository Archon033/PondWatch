"""单元测试 - 自适应阈值管理器"""
import unittest
import numpy as np

from aerator_cv.adaptive_threshold import AdaptiveThresholdManager


class TestAdaptiveThresholdManager(unittest.TestCase):
    """自适应阈值管理器测试"""

    def test_init(self):
        """测试初始化"""
        manager = AdaptiveThresholdManager(base_threshold=50.0, history_length=100)
        self.assertEqual(manager.base_threshold, 50.0)
        self.assertEqual(manager.history_length, 100)
        self.assertEqual(len(manager.error_history), 0)

    def test_update(self):
        """测试更新误差历史"""
        manager = AdaptiveThresholdManager()
        manager.update(10.0)
        manager.update(20.0)

        self.assertEqual(len(manager.error_history), 2)
        self.assertIn(10.0, manager.error_history)
        self.assertIn(20.0, manager.error_history)

    def test_update_zero_error(self):
        """测试零误差不被记录"""
        manager = AdaptiveThresholdManager()
        manager.update(0.0)

        self.assertEqual(len(manager.error_history), 0)

    def test_history_length_limit(self):
        """测试历史长度限制"""
        manager = AdaptiveThresholdManager(history_length=10)

        for i in range(20):
            manager.update(float(i))

        self.assertEqual(len(manager.error_history), 10)

    def test_get_threshold_insufficient_history(self):
        """测试历史不足时返回基准阈值"""
        manager = AdaptiveThresholdManager(base_threshold=50.0)

        for i in range(5):
            manager.update(float(i))

        threshold = manager.get_threshold()
        self.assertEqual(threshold, 50.0)

    def test_get_threshold_with_history(self):
        """测试有足够历史时计算自适应阈值"""
        manager = AdaptiveThresholdManager(base_threshold=50.0)

        for i in range(20):
            manager.update(float(i * 2))

        threshold = manager.get_threshold()
        self.assertIsInstance(threshold, float)
        self.assertGreater(threshold, 0)

    def test_threshold_clipping_min(self):
        """测试阈值下限裁剪"""
        manager = AdaptiveThresholdManager(base_threshold=100.0, min_ratio=0.5)

        for i in range(20):
            manager.update(1.0)  # 很小的误差

        threshold = manager.get_threshold()
        self.assertGreaterEqual(threshold, 50.0)  # 不低于 base * min_ratio

    def test_threshold_clipping_max(self):
        """测试阈值上限裁剪"""
        manager = AdaptiveThresholdManager(base_threshold=50.0, max_ratio=2.0)

        for i in range(20):
            manager.update(1000.0)  # 很大的误差

        threshold = manager.get_threshold()
        self.assertLessEqual(threshold, 100.0)  # 不高于 base * max_ratio

    def test_reset(self):
        """测试重置功能"""
        manager = AdaptiveThresholdManager()

        for i in range(10):
            manager.update(float(i))

        manager.reset()
        self.assertEqual(len(manager.error_history), 0)

    def test_percentile_calculation(self):
        """测试百分位数计算"""
        manager = AdaptiveThresholdManager(base_threshold=50.0, percentile=90.0)

        errors = [float(i) for i in range(1, 21)]
        for error in errors:
            manager.update(error)

        threshold = manager.get_threshold()
        expected = np.percentile(errors, 90.0)
        # 阈值会被裁剪到 [base*min_ratio, base*max_ratio] 范围内
        expected_clipped = np.clip(expected, 50.0 * 0.5, 50.0 * 2.0)
        self.assertAlmostEqual(threshold, expected_clipped, places=1)


if __name__ == '__main__':
    unittest.main()
