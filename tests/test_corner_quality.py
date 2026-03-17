"""单元测试 - 角点质量评分跟踪器"""
import unittest
import numpy as np

from aerator_cv.corner_quality import CornerQualityTracker


class TestCornerQualityTracker(unittest.TestCase):
    """角点质量评分跟踪器测试"""

    def test_init(self):
        """测试初始化"""
        tracker = CornerQualityTracker(history_length=30)
        self.assertEqual(tracker.history_length, 30)
        self.assertEqual(len(tracker.track_success), 0)
        self.assertEqual(tracker.lifetime, 0)

    def test_update_success(self):
        """测试成功跟踪更新"""
        tracker = CornerQualityTracker()
        tracker.update(success=True, error=5.0, consistency=0.9)

        self.assertEqual(len(tracker.track_success), 1)
        self.assertEqual(len(tracker.track_errors), 1)
        self.assertEqual(len(tracker.motion_consistency), 1)
        self.assertEqual(tracker.lifetime, 1)

    def test_update_failure(self):
        """测试失败跟踪更新"""
        tracker = CornerQualityTracker()
        tracker.update(success=False)

        self.assertEqual(len(tracker.track_success), 1)
        self.assertEqual(len(tracker.track_errors), 0)
        self.assertEqual(tracker.lifetime, 0)

    def test_history_length_limit(self):
        """测试历史长度限制"""
        tracker = CornerQualityTracker(history_length=5)

        for i in range(10):
            tracker.update(success=True, error=float(i), consistency=0.8)

        self.assertEqual(len(tracker.track_success), 5)
        self.assertEqual(len(tracker.track_errors), 5)

    def test_quality_score_empty(self):
        """测试空历史的质量分数"""
        tracker = CornerQualityTracker()
        score = tracker.get_quality_score()
        self.assertEqual(score, 0.0)

    def test_quality_score_perfect(self):
        """测试完美跟踪的质量分数"""
        tracker = CornerQualityTracker()

        for _ in range(100):
            tracker.update(success=True, error=0.0, consistency=1.0)

        score = tracker.get_quality_score()
        self.assertGreater(score, 0.9)

    def test_quality_score_mixed(self):
        """测试混合质量的分数"""
        tracker = CornerQualityTracker()

        tracker.update(success=True, error=10.0, consistency=0.8)
        tracker.update(success=False)
        tracker.update(success=True, error=5.0, consistency=0.9)

        score = tracker.get_quality_score()
        self.assertGreater(score, 0.0)
        self.assertLess(score, 1.0)

    def test_quality_score_components(self):
        """测试质量分数各组成部分"""
        tracker = CornerQualityTracker()

        # 高成功率
        for _ in range(10):
            tracker.update(success=True, error=5.0, consistency=0.8)

        score = tracker.get_quality_score()
        self.assertIsInstance(score, float)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)


if __name__ == '__main__':
    unittest.main()
