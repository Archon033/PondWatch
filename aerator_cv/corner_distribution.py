"""角点空间分布管理器"""
from __future__ import annotations

from typing import Tuple

import numpy as np


class CornerDistributionManager:
    """角点空间分布管理器

    通过网格化选择确保角点在 ROI 中均匀分布，避免角点聚集。
    """

    def __init__(self, grid_size: int = 3, max_corners_per_grid: int = 2):
        """初始化空间分布管理器

        Args:
            grid_size: 网格划分大小 (N x N)
            max_corners_per_grid: 每个网格最多保留的角点数量
        """
        self.grid_size = grid_size
        self.max_corners_per_grid = max_corners_per_grid

    def apply_spatial_distribution(
        self,
        pts: np.ndarray,
        bbox_xywh: Tuple[int, int, int, int],
        max_corners: int
    ) -> np.ndarray:
        """应用空间分布约束，避免角点聚集

        Args:
            pts: 候选角点数组 (N, 1, 2)
            bbox_xywh: ROI 边界框 (x, y, w, h)
            max_corners: 最大角点数量

        Returns:
            经过空间分布筛选后的角点数组
        """
        if len(pts) == 0:
            return pts

        x, y, w, h = bbox_xywh
        grid_w = w / self.grid_size
        grid_h = h / self.grid_size
        grids = {}

        # 将角点分配到网格
        for pt in pts:
            px, py = pt[0, 0], pt[0, 1]
            gx = int((px - x) / grid_w)
            gy = int((py - y) / grid_h)
            gx = max(0, min(self.grid_size - 1, gx))
            gy = max(0, min(self.grid_size - 1, gy))

            key = (gx, gy)
            if key not in grids:
                grids[key] = []
            grids[key].append(pt)

        # 从每个网格选择最优角点
        selected = []
        for grid_pts in grids.values():
            selected.extend(grid_pts[:self.max_corners_per_grid])

        # 限制总数
        if len(selected) > max_corners:
            selected = selected[:max_corners]

        return np.array(selected, dtype=np.float32) if selected else pts
