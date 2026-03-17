"""单元测试 - 角点空间分布管理器"""
import unittest
import numpy as np

from aerator_cv.corner_distribution import CornerDistributionManager


class TestCornerDistributionManager(unittest.TestCase):
    """角点空间分布管理器测试"""

    def test_init(self):
        """测试初始化"""
        manager = CornerDistributionManager(grid_size=3, max_corners_per_grid=2)
        self.assertEqual(manager.grid_size, 3)
        self.assertEqual(manager.max_corners_per_grid, 2)

    def test_empty_points(self):
        """测试空角点数组"""
        manager = CornerDistributionManager()
        pts = np.zeros((0, 1, 2), dtype=np.float32)
        result = manager.apply_spatial_distribution(pts, (0, 0, 100, 100), 10)
        self.assertEqual(len(result), 0)

    def test_spatial_distribution(self):
        """测试空间分布约束"""
        manager = CornerDistributionManager(grid_size=2, max_corners_per_grid=1)

        # 创建聚集在左上角的角点
        pts = np.array([
            [[10.0, 10.0]],
            [[15.0, 15.0]],
            [[20.0, 20.0]],
            [[110.0, 110.0]],
            [[115.0, 115.0]]
        ], dtype=np.float32)

        bbox = (0, 0, 200, 200)
        result = manager.apply_spatial_distribution(pts, bbox, max_corners=10)

        # 应该从每个网格最多选择 1 个角点
        self.assertLessEqual(len(result), len(pts))

    def test_max_corners_limit(self):
        """测试最大角点数量限制"""
        manager = CornerDistributionManager(grid_size=3, max_corners_per_grid=5)

        # 创建大量角点
        pts = np.array([[[float(i*10), float(i*10)]] for i in range(20)], dtype=np.float32)

        bbox = (0, 0, 200, 200)
        max_corners = 10
        result = manager.apply_spatial_distribution(pts, bbox, max_corners)

        self.assertLessEqual(len(result), max_corners)

    def test_grid_assignment(self):
        """测试网格分配逻辑"""
        manager = CornerDistributionManager(grid_size=2, max_corners_per_grid=2)

        # 创建分布在不同网格的角点
        pts = np.array([
            [[25.0, 25.0]],   # 网格 (0,0)
            [[75.0, 25.0]],   # 网格 (1,0)
            [[25.0, 75.0]],   # 网格 (0,1)
            [[75.0, 75.0]]    # 网格 (1,1)
        ], dtype=np.float32)

        bbox = (0, 0, 100, 100)
        result = manager.apply_spatial_distribution(pts, bbox, max_corners=10)

        # 每个网格一个点，应该保留所有点
        self.assertEqual(len(result), 4)

    def test_boundary_handling(self):
        """测试边界处理"""
        manager = CornerDistributionManager(grid_size=3, max_corners_per_grid=1)

        # 创建边界上的角点
        pts = np.array([
            [[0.0, 0.0]],
            [[100.0, 100.0]],
            [[50.0, 50.0]]
        ], dtype=np.float32)

        bbox = (0, 0, 100, 100)
        result = manager.apply_spatial_distribution(pts, bbox, max_corners=10)

        self.assertGreater(len(result), 0)
        self.assertLessEqual(len(result), len(pts))


if __name__ == '__main__':
    unittest.main()
