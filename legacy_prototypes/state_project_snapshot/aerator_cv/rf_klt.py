from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import RFKLTConfig


@dataclass
class RFKLTResult:
    dist: float
    ref_pts: np.ndarray          # (N,1,2)
    cur_pts: Optional[np.ndarray]  # (N,1,2) or None
    status: Optional[np.ndarray]   # (N,1) or None


class RFKLTExtractor:
    """论文 RF-KLT 的工程化实现：
    - 在固定 reference frame 上检测 Shi-Tomasi 角点（最多 5 个）
    - 对每一帧：用 LK 光流在“当前帧”中找对应点（reference -> current）
    - 输出 Dist：角点匹配的 Manhattan 距离均值（论文公式 3-11）
    """

    def __init__(self, cfg: RFKLTConfig):
        self.cfg = cfg

    def detect_corners(self, reference_gray: np.ndarray, bbox_xywh: Tuple[int, int, int, int]) -> np.ndarray:
        x, y, w, h = bbox_xywh
        mask = np.zeros_like(reference_gray, dtype=np.uint8)
        x2, y2 = x + w, y + h
        cv2.rectangle(mask, (x, y), (x2, y2), 255, thickness=-1)

        pts = cv2.goodFeaturesToTrack(
            reference_gray,
            maxCorners=self.cfg.max_corners,
            qualityLevel=self.cfg.quality_level,
            minDistance=self.cfg.min_distance,
            mask=mask,
            blockSize=self.cfg.block_size,
            useHarrisDetector=False,
        )
        if pts is None:
            return np.zeros((0, 1, 2), dtype=np.float32)

        # 论文说“最明显 5 个角点（最大特征值）”，goodFeaturesToTrack 已按强度排序
        return pts.astype(np.float32)

    def _lk(self,
            reference_gray: np.ndarray,
            current_gray: np.ndarray,
            ref_pts: np.ndarray,
            max_level: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if ref_pts is None or len(ref_pts) == 0:
            return None, None

        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                    int(self.cfg.criteria_count),
                    float(self.cfg.criteria_eps))

        cur_pts, status, _err = cv2.calcOpticalFlowPyrLK(
            reference_gray,
            current_gray,
            ref_pts,
            None,
            winSize=self.cfg.win_size,
            maxLevel=int(max_level),
            criteria=criteria,
            flags=0,
            minEigThreshold=1e-4,
        )
        return cur_pts, status

    def dist_feature(self,
                     reference_gray: np.ndarray,
                     current_gray: np.ndarray,
                     bbox_xywh: Tuple[int, int, int, int],
                     ref_pts: Optional[np.ndarray],
                     max_level: Optional[int] = None) -> RFKLTResult:
        """计算单帧 Dist。"""
        if max_level is None:
            max_level = self.cfg.max_level

        if ref_pts is None or len(ref_pts) == 0:
            ref_pts = self.detect_corners(reference_gray, bbox_xywh)

        cur_pts, status = self._lk(reference_gray, current_gray, ref_pts, max_level=max_level)

        # 如果 LK 失败
        if cur_pts is None or status is None:
            return RFKLTResult(dist=0.0, ref_pts=ref_pts, cur_pts=cur_pts, status=status)

        x, y, w, h = bbox_xywh
        diag = float(np.hypot(w, h)) * float(self.cfg.max_jump_diag_ratio) + 1e-6

        dists: List[float] = []
        for (p0, p1, st) in zip(ref_pts.reshape(-1, 2), cur_pts.reshape(-1, 2), status.reshape(-1)):
            if int(st) != 1:
                continue
            # 过滤过大漂移（与论文对搜索半径/对角线约束一致）
            if float(np.hypot(*(p1 - p0))) > diag:
                continue
            manhattan = float(abs(p1[0] - p0[0]) + abs(p1[1] - p0[1]))
            dists.append(manhattan)

        dist = float(np.mean(dists)) if len(dists) > 0 else 0.0
        return RFKLTResult(dist=dist, ref_pts=ref_pts, cur_pts=cur_pts, status=status)

    def dist_series(self,
                    reference_gray: np.ndarray,
                    frames_gray: List[np.ndarray],
                    bbox_xywh: Tuple[int, int, int, int],
                    max_level: Optional[int] = None) -> Tuple[List[float], np.ndarray]:
        """对一段视频帧序列计算 Dist 时间序列。返回 (dist_list, ref_pts)。"""
        ref_pts = self.detect_corners(reference_gray, bbox_xywh)
        dist_list: List[float] = []
        for g in frames_gray:
            res = self.dist_feature(reference_gray, g, bbox_xywh, ref_pts, max_level=max_level)
            dist_list.append(res.dist)
        return dist_list, ref_pts
