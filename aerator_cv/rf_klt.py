from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import RFKLTConfig
from .logger import get_logger
from .background_suppression import BackgroundSuppressor
from .splash_pattern import SplashPatternAnalyzer
from .corner_quality import CornerQualityTracker
from .corner_distribution import CornerDistributionManager
from .adaptive_threshold import AdaptiveThresholdManager
from .gpu_acceleration import get_gpu_accelerator

logger = get_logger("aerator_cv.rf_klt")


# RF-KLT 常量
ADAPTIVE_ROI_MARGIN_RATIO = 0.1  # 自适应 ROI 收缩时的边距比例
ADAPTIVE_ROI_MIN_SIZE_RATIO = 0.5  # 自适应 ROI 收缩后的最小尺寸比例
MULTISCALE_CORE_WEIGHT = 0.7  # 多尺度特征中核心区域的权重
MULTISCALE_OUTER_WEIGHT = 0.3  # 多尺度特征中外围区域的权重


@dataclass
class RFKLTResult:
    dist: float
    ref_pts: np.ndarray          # (N,1,2)
    cur_pts: Optional[np.ndarray]  # (N,1,2) or None
    status: Optional[np.ndarray]   # (N,1) or None


@dataclass
class MultiScaleRFKLTResult:
    """多尺度 RF-KLT 结果"""
    core_dist: float              # 核心区域 Dist
    outer_dist: float             # 外围区域 Dist
    combined_dist: float          # 组合 Dist（加权平均）
    core_result: RFKLTResult      # 核心区域详细结果
    outer_result: RFKLTResult     # 外围区域详细结果


class RFKLTExtractor:
    """RF-KLT (Reference Frame - Kanade-Lucas-Tomasi) 特征提取器

    算法原理:
    1. 角点检测: 在参考帧上使用 Shi-Tomasi 算法检测稳定的角点特征
       - 基于图像梯度的特征值分析,选择纹理变化明显的点
       - 通过 qualityLevel 和 minDistance 参数控制角点质量和分布

    2. 光流跟踪: 使用 Lucas-Kanade 金字塔光流算法跟踪角点
       - 金字塔多尺度搜索,从粗到细逐层优化
       - 假设局部区域内像素运动一致(光流约束)
       - 通过迭代最小化光度误差来估计运动向量

    3. 运动特征计算: 计算角点位移的 Manhattan 距离均值
       - Dist = mean(|Δx| + |Δy|) for all tracked points
       - 反映增氧机工作时的整体运动幅度
       - 配合 EWMA 平滑可有效区分工作/停止状态

    质量控制:
    - 角点质量过滤: 基于特征值阈值剔除不稳定角点
    - 运动一致性检查: 剔除运动异常的离群点
    - 动态角点补充: 角点数量不足时自动重新检测
    """

    def __init__(self, cfg: RFKLTConfig):
        self.cfg = cfg
        self._low_quality_count = 0  # 连续低质量帧计数
        self.last_result: Optional[RFKLTResult] = None  # 上一帧结果

        # GPU 加速器
        self.gpu = get_gpu_accelerator()
        self.use_gpu = self.gpu.is_available() and cfg.enable_gpu_acceleration

        # 质量评分跟踪器
        if cfg.enable_quality_scoring:
            self.quality_tracker = CornerQualityTracker(cfg.quality_history_length)
        else:
            self.quality_tracker = None

        # 背景抑制器
        if cfg.enable_background_suppression:
            self.background_suppressor = BackgroundSuppressor(
                motion_threshold=cfg.motion_threshold,
                direction_consistency_threshold=cfg.direction_consistency_threshold
            )
        else:
            self.background_suppressor = None

        # 水花运动模式分析器
        if cfg.enable_splash_pattern_modeling:
            self.splash_analyzer = SplashPatternAnalyzer(
                cfg.frequency_threshold,
                cfg.texture_complexity_threshold
            )
        else:
            self.splash_analyzer = None

        # 空间分布管理器
        if cfg.enable_spatial_distribution:
            self.distribution_manager = CornerDistributionManager(
                grid_size=cfg.grid_size,
                max_corners_per_grid=cfg.max_corners_per_grid
            )
        else:
            self.distribution_manager = None

        # 自适应阈值管理器
        if cfg.enable_adaptive_threshold:
            self.threshold_manager = AdaptiveThresholdManager(
                base_threshold=cfg.base_tracking_error_threshold,
                history_length=cfg.error_history_length
            )
        else:
            self.threshold_manager = None

    def _detect_tracking_failure(self, result: RFKLTResult) -> Tuple[bool, Optional[str]]:
        """检测跟踪失败"""
        if not self.cfg.enable_failure_detection:
            return False, None

        # 检测1: 有效角点数量骤降
        if result.status is not None:
            valid_count = np.sum(result.status == 1)
            total_count = len(result.ref_pts)
            if total_count > 0 and valid_count < total_count * self.cfg.min_valid_ratio:
                return True, "valid_points_drop"

        # 检测2: 平均跟踪误差激增
        if self.threshold_manager is not None and result.dist > 0:
            error_history = self.threshold_manager.error_history
            if len(error_history) > 10:
                mean_error = np.mean(error_history[-10:])
                if result.dist > mean_error * self.cfg.error_spike_threshold:
                    return True, "error_spike"

        # 检测3: 连续多帧低质量
        if result.dist < 0.1:  # 低质量阈值
            self._low_quality_count += 1
            if self._low_quality_count >= self.cfg.low_quality_frames:
                return True, "low_quality"
        else:
            self._low_quality_count = 0

        return False, None

    def _fast_recovery(self, reference_gray: np.ndarray, bbox_xywh: Tuple[int, int, int, int], reason: str) -> np.ndarray:
        """快速恢复策略"""
        if reason == "valid_points_drop":
            # 增加角点数量,降低质量阈值
            old_max = self.cfg.max_corners
            old_quality = self.cfg.quality_level
            self.cfg.max_corners = int(old_max * 1.5)
            self.cfg.quality_level = old_quality * 0.5
            logger.info(f"恢复策略: 增加角点数 {old_max}->{self.cfg.max_corners}, 降低质量阈值 {old_quality:.3f}->{self.cfg.quality_level:.3f}")
            ref_pts = self.detect_corners(reference_gray, bbox_xywh)
            self.cfg.max_corners = old_max
            self.cfg.quality_level = old_quality
            return ref_pts
        elif reason == "error_spike":
            # 重新检测角点
            logger.info("恢复策略: 重新检测角点")
            return self.detect_corners(reference_gray, bbox_xywh)
        elif reason == "low_quality":
            # 扩大搜索区域
            x, y, w, h = bbox_xywh
            margin = int(min(w, h) * 0.1)
            expanded_bbox = (max(0, x - margin), max(0, y - margin), w + 2 * margin, h + 2 * margin)
            logger.info(f"恢复策略: 扩大搜索区域 {bbox_xywh}->{expanded_bbox}")
            return self.detect_corners(reference_gray, expanded_bbox)
        return self.detect_corners(reference_gray, bbox_xywh)

    def detect_corners(self, reference_gray: np.ndarray, bbox_xywh: Tuple[int, int, int, int]) -> np.ndarray:
        """检测角点，带质量控制和空间分布约束。"""
        x, y, w, h = bbox_xywh
        mask = np.zeros_like(reference_gray, dtype=np.uint8)
        x2, y2 = x + w, y + h
        cv2.rectangle(mask, (x, y), (x2, y2), 255, thickness=-1)

        # 检测更多候选角点用于后续筛选
        max_candidates = self.cfg.max_corners * 3 if self.cfg.enable_spatial_distribution else self.cfg.max_corners

        # GPU 加速角点检测
        if self.use_gpu:
            pts = self.gpu.good_features_to_track(
                reference_gray,
                max_candidates,
                self.cfg.quality_level,
                self.cfg.min_distance,
                mask
            )
        else:
            pts = cv2.goodFeaturesToTrack(
                reference_gray,
                maxCorners=max_candidates,
                qualityLevel=self.cfg.quality_level,
                minDistance=self.cfg.min_distance,
                mask=mask,
                blockSize=self.cfg.block_size,
                useHarrisDetector=False,
            )
        if pts is None:
            logger.warning(f"未检测到角点 (bbox: {bbox_xywh})")
            return np.zeros((0, 1, 2), dtype=np.float32)

        # 角点质量过滤
        if self.cfg.min_corner_quality > 0:
            filtered_pts = []
            for pt in pts:
                px, py = int(pt[0, 0]), int(pt[0, 1])
                if 0 <= px < reference_gray.shape[1] and 0 <= py < reference_gray.shape[0]:
                    x1 = max(0, px - self.cfg.block_size // 2)
                    y1 = max(0, py - self.cfg.block_size // 2)
                    x2 = min(reference_gray.shape[1], px + self.cfg.block_size // 2 + 1)
                    y2 = min(reference_gray.shape[0], py + self.cfg.block_size // 2 + 1)

                    if x2 > x1 and y2 > y1:
                        patch = reference_gray[y1:y2, x1:x2]
                        eigen_val = cv2.cornerMinEigenVal(patch, self.cfg.block_size)
                        quality = float(np.max(eigen_val))
                        if quality >= self.cfg.min_corner_quality:
                            filtered_pts.append(pt)

            pts = np.array(filtered_pts, dtype=np.float32) if filtered_pts else pts

        # 空间分布约束：网格化选择
        if self.distribution_manager is not None and len(pts) > 0:
            pts = self.distribution_manager.apply_spatial_distribution(
                pts, bbox_xywh, self.cfg.max_corners
            )

        logger.debug(f"检测到 {len(pts)} 个角点")
        return pts.astype(np.float32)

    def prune_corners(self, reference_gray: np.ndarray, corners: np.ndarray) -> np.ndarray:
        """基于质量评��淘汰低质量角点"""
        if not self.cfg.enable_corner_pruning or corners is None or len(corners) == 0:
            return corners

        # 只在角点数量充足时执行淘汰
        if len(corners) <= int(self.cfg.max_corners * 0.7):
            return corners

        # 计算质量评分
        quality_scores = []
        for pt in corners:
            px, py = int(pt[0, 0]), int(pt[0, 1])
            if 0 <= px < reference_gray.shape[1] and 0 <= py < reference_gray.shape[0]:
                x1 = max(0, px - self.cfg.block_size // 2)
                y1 = max(0, py - self.cfg.block_size // 2)
                x2 = min(reference_gray.shape[1], px + self.cfg.block_size // 2 + 1)
                y2 = min(reference_gray.shape[0], py + self.cfg.block_size // 2 + 1)
                if x2 > x1 and y2 > y1:
                    patch = reference_gray[y1:y2, x1:x2]
                    quality_scores.append(float(np.max(cv2.cornerMinEigenVal(patch, self.cfg.block_size))))
                else:
                    quality_scores.append(0.0)
            else:
                quality_scores.append(0.0)

        # 淘汰最差20%
        prune_count = int(len(corners) * self.cfg.prune_ratio)
        keep_indices = np.argsort(quality_scores)[prune_count:]
        pruned = corners[keep_indices]
        logger.debug(f"角点淘汰: {len(corners)} -> {len(pruned)}")
        return pruned

    def adaptive_roi_shrink(self, bbox_xywh: Tuple[int, int, int, int], ref_pts: np.ndarray) -> Tuple[int, int, int, int]:
        """根据角点分布自适应收缩 ROI。"""
        if not self.cfg.enable_adaptive_roi or ref_pts is None or len(ref_pts) < 3:
            return bbox_xywh

        x, y, w, h = bbox_xywh
        pts = ref_pts.reshape(-1, 2)

        # 计算角点分散度
        pts_std = np.std(pts, axis=0)
        spread = float(np.mean(pts_std) / max(w, h))

        # 如果角点过于集中，收缩 ROI
        if spread < self.cfg.min_corner_spread:
            pts_min = np.min(pts, axis=0)
            pts_max = np.max(pts, axis=0)

            # 添加边距
            margin = int(min(w, h) * ADAPTIVE_ROI_MARGIN_RATIO)
            new_x = max(x, int(pts_min[0]) - margin)
            new_y = max(y, int(pts_min[1]) - margin)
            new_x2 = min(x + w, int(pts_max[0]) + margin)
            new_y2 = min(y + h, int(pts_max[1]) + margin)

            new_w = new_x2 - new_x
            new_h = new_y2 - new_y

            # 确保最小尺寸
            if (new_w >= w * ADAPTIVE_ROI_MIN_SIZE_RATIO and
                    new_h >= h * ADAPTIVE_ROI_MIN_SIZE_RATIO):
                logger.debug(f"ROI 收缩: {bbox_xywh} -> ({new_x}, {new_y}, {new_w}, {new_h})")
                return (new_x, new_y, new_w, new_h)

        return bbox_xywh

    def _lk(self,
            reference_gray: np.ndarray,
            current_gray: np.ndarray,
            ref_pts: np.ndarray,
            max_level: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if ref_pts is None or len(ref_pts) == 0:
            return None, None

        # 快速模式：使用更少的迭代和更小的窗口
        if self.cfg.use_fast_mode:
            win_size = (11, 11)  # 从 15x15 降到 11x11
            criteria_count = 10   # 从 20 降到 10
        else:
            win_size = self.cfg.win_size
            criteria_count = self.cfg.criteria_count

        # GPU 加速光流计算
        if self.use_gpu:
            cur_pts, status = self.gpu.calc_optical_flow_pyr_lk(
                reference_gray,
                current_gray,
                ref_pts,
                win_size,
                int(max_level)
            )
        else:
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                        int(criteria_count),
                        float(self.cfg.criteria_eps))

            cur_pts, status, _err = cv2.calcOpticalFlowPyrLK(
                reference_gray,
                current_gray,
                ref_pts,
                None,
                winSize=win_size,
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
        """计算单帧 Dist，带角点动态补充、运动一致性检查和自适应 ROI"""
        if max_level is None:
            max_level = self.cfg.max_level

        # 快速恢复检测（在开始处检测上一帧状态）
        if self.cfg.enable_failure_detection and self.last_result is not None:
            failed, reason = self._detect_tracking_failure(self.last_result)
            if failed:
                logger.warning(f"检测到跟踪失败: {reason}, 启动快速恢复")
                ref_pts = self._fast_recovery(reference_gray, bbox_xywh, reason)

        # 角点动态补充：如果角点数量不足，重新检测
        if ref_pts is None or len(ref_pts) == 0:
            ref_pts = self.detect_corners(reference_gray, bbox_xywh)
        elif self.cfg.enable_corner_refresh and len(ref_pts) < self.cfg.corner_refresh_threshold:
            logger.debug(f"角点数量不足 ({len(ref_pts)} < {self.cfg.corner_refresh_threshold})，重新检测")
            ref_pts = self.detect_corners(reference_gray, bbox_xywh)

        # 自适应 ROI 收缩
        if self.cfg.enable_adaptive_roi and ref_pts is not None and len(ref_pts) > 0:
            bbox_xywh = self.adaptive_roi_shrink(bbox_xywh, ref_pts)

        cur_pts, status = self._lk(reference_gray, current_gray, ref_pts, max_level=max_level)

        # 如果 LK 失败
        if cur_pts is None or status is None:
            return RFKLTResult(dist=0.0, ref_pts=ref_pts, cur_pts=cur_pts, status=status)

        x, y, w, h = bbox_xywh
        max_displacement = self.cfg.win_size[0] * (2 ** max_level)

        dists: List[float] = []
        valid_indices: List[int] = []

        for idx, (p0, p1, st) in enumerate(zip(ref_pts.reshape(-1, 2), cur_pts.reshape(-1, 2), status.reshape(-1))):
            if int(st) != 1:
                continue
            # 过滤过大漂移（与论文对搜索半径/对角线约束一致）
            displacement = float(np.hypot(*(p1 - p0)))
            if displacement > max_displacement:
                continue
            manhattan = float(abs(p1[0] - p0[0]) + abs(p1[1] - p0[1]))
            dists.append(manhattan)
            valid_indices.append(idx)

        # 背景水面抑制：分离前景和背景运动
        if self.background_suppressor is not None and len(dists) > 0:
            foreground_mask, _ = self.background_suppressor.separate_foreground_background(
                ref_pts, cur_pts, status
            )
            # 只保留前景点的距离
            foreground_dists = []
            for i, idx in enumerate(valid_indices):
                if idx < len(foreground_mask) and foreground_mask[idx]:
                    foreground_dists.append(dists[i])

            if len(foreground_dists) > 0:
                dists = foreground_dists

        # 运动一致性检查：剔除运动异常的点
        if self.cfg.enable_motion_consistency and len(dists) > 3:
            dists_array = np.array(dists)
            mean_dist = np.mean(dists_array)
            std_dist = np.std(dists_array)

            if std_dist > 1e-6:
                # 剔除偏离均值超过 threshold * std 的点
                threshold = self.cfg.motion_consistency_threshold
                consistent_dists = []
                for d in dists:
                    if abs(d - mean_dist) <= threshold * std_dist:
                        consistent_dists.append(d)

                if len(consistent_dists) >= 2:
                    logger.debug(f"运动一致性过滤: {len(dists)} -> {len(consistent_dists)} 个点")
                    dists = consistent_dists

        dist = float(np.mean(dists)) if len(dists) > 0 else 0.0

        # 水花运动模式检测
        if self.splash_analyzer is not None and dist > 0:
            x, y, w, h = bbox_xywh
            roi_current = current_gray[y:y+h, x:x+w]
            if roi_current.size > 0 and self.splash_analyzer.is_splash_pattern(roi_current):
                logger.debug(f"检测到水花运动模式，Dist 增强: {dist:.2f} -> {dist * 1.2:.2f}")
                dist *= 1.2  # 水花模式下增强 Dist 特征

        # 更新误差历史并应用自适应阈值
        if self.threshold_manager is not None and dist > 0:
            self.threshold_manager.update(dist)
            adaptive_threshold = self.threshold_manager.get_threshold()
            logger.debug(f"自适应阈值: {adaptive_threshold:.2f} (当前误差: {dist:.2f})")

        result = RFKLTResult(dist=dist, ref_pts=ref_pts, cur_pts=cur_pts, status=status)

        # 保存当前结果供下一帧失败检测使用
        self.last_result = result

        return result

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

    def batch_dist_feature(self,
                          reference_gray: np.ndarray,
                          current_gray: np.ndarray,
                          bboxes_xywh: List[Tuple[int, int, int, int]],
                          ref_pts_list: Optional[List[np.ndarray]] = None,
                          max_level: Optional[int] = None) -> List[RFKLTResult]:
        """批处理多个 ROI 区域的 Dist 计算（优化 2：批处理多 ROI）

        Args:
            reference_gray: 参考帧灰度图
            current_gray: 当前帧灰度图
            bboxes_xywh: ROI 边界框列表
            ref_pts_list: 参考角点列表（可选）
            max_level: 金字塔层数

        Returns:
            每个 ROI 的 RFKLTResult 列表
        """
        if ref_pts_list is None:
            ref_pts_list = [None] * len(bboxes_xywh)

        results = []
        for bbox, ref_pts in zip(bboxes_xywh, ref_pts_list):
            result = self.dist_feature(reference_gray, current_gray, bbox, ref_pts, max_level)
            results.append(result)

        return results

    def multiscale_dist_feature(self,
                                reference_gray: np.ndarray,
                                current_gray: np.ndarray,
                                core_bbox: Tuple[int, int, int, int],
                                outer_bbox: Tuple[int, int, int, int],
                                core_pts: Optional[np.ndarray],
                                outer_pts: Optional[np.ndarray],
                                max_level: Optional[int] = None) -> MultiScaleRFKLTResult:
        """多尺度 RF-KLT 特征提取：核心区域 + 外围区域"""
        # 核心区域特征
        core_result = self.dist_feature(reference_gray, current_gray, core_bbox, core_pts, max_level)

        # 外围区域特征
        outer_result = self.dist_feature(reference_gray, current_gray, outer_bbox, outer_pts, max_level)

        # 组合特征（加权平均：核心区域权重更高）
        combined_dist = (core_result.dist * MULTISCALE_CORE_WEIGHT +
                        outer_result.dist * MULTISCALE_OUTER_WEIGHT)

        return MultiScaleRFKLTResult(
            core_dist=core_result.dist,
            outer_dist=outer_result.dist,
            combined_dist=combined_dist,
            core_result=core_result,
            outer_result=outer_result
        )
