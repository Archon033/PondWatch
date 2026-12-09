from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import PreprocessConfig, RFKLTConfig, EWMAConfig
from .cli_utils import resize_keep_aspect
from .ewma import build_2d_features
from .rf_klt import RFKLTExtractor
from sklearn.cluster import KMeans


@dataclass
class MaxContourRegion:
    frame_idx: int
    bbox_xywh: Tuple[int, int, int, int]
    contour_area: float
    centroid_xy: Tuple[float, float]


def _contour_centroid(cnt: np.ndarray) -> Tuple[float, float]:
    m = cv2.moments(cnt)
    if abs(m.get("m00", 0.0)) < 1e-6:
        x, y, w, h = cv2.boundingRect(cnt)
        return float(x + w / 2), float(y + h / 2)
    cx = float(m["m10"] / m["m00"])
    cy = float(m["m01"] / m["m00"])
    return cx, cy


def detect_max_contour_regions(frames_bgr: List[np.ndarray],
                               pp: PreprocessConfig) -> List[MaxContourRegion]:
    """论文 3.2.1：AGMB(近似) -> 阈值 -> 开运算 -> 每帧最大轮廓区域。"""
    bg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)

    regions: List[MaxContourRegion] = []
    for idx, frame in enumerate(frames_bgr):
        blur = cv2.GaussianBlur(frame, pp.gaussian_ksize, 0)

        fg = bg.apply(blur)  # 0,127(shadow),255
        _, th = cv2.threshold(fg, pp.fg_thresh, 255, cv2.THRESH_BINARY)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, pp.morph_ksize)
        opened = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=pp.morph_iter)

        contours, _hier = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(cnt))
        if area < 10:  # 太小的忽略
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        cx, cy = _contour_centroid(cnt)
        regions.append(MaxContourRegion(frame_idx=idx, bbox_xywh=(x, y, w, h),
                                        contour_area=area, centroid_xy=(cx, cy)))
    return regions


def select_candidate_regions(regions: List[MaxContourRegion],
                             frames_gray: List[np.ndarray],
                             reference_gray: np.ndarray,
                             dist_thresh: float) -> List[MaxContourRegion]:
    """论文 3.2.2：面积前 1/4 + 质心距离过滤 + F 特征筛选。"""
    if not regions:
        return []

    # 面积排序，取前 1/4
    regions_sorted = sorted(regions, key=lambda r: r.contour_area, reverse=True)
    top_n = max(1, len(regions_sorted) // 4)
    top_regions = regions_sorted[:top_n]

    # 质心距离过滤（避免相邻重复）
    selected: List[MaxContourRegion] = []
    for r in top_regions:
        ok = True
        for s in selected:
            dx = r.centroid_xy[0] - s.centroid_xy[0]
            dy = r.centroid_xy[1] - s.centroid_xy[1]
            if float(np.hypot(dx, dy)) < dist_thresh:
                ok = False
                break
        if ok:
            selected.append(r)

    if not selected:
        return []

    # 计算论文公式(3-3)的 F 特征（这里用灰度差的正向部分，避免正负抵消）
    f_vals: List[float] = []
    for r in selected:
        x, y, w, h = r.bbox_xywh
        key = frames_gray[r.frame_idx][y:y+h, x:x+w].astype(np.float32)
        ref = reference_gray[y:y+h, x:x+w].astype(np.float32)
        diff = key - ref
        diff_pos = np.maximum(diff, 0.0)
        f = float(np.sum(diff_pos) / (r.contour_area + 1e-6))
        f_vals.append(f)

    mean_f = float(np.mean(f_vals))
    cand = [r for r, f in zip(selected, f_vals) if f > mean_f]
    # 如果全被过滤，至少保留 1 个（避免空）
    return cand if cand else selected[:1]


def cent_feature_for_region(frames_gray: List[np.ndarray],
                            reference_gray: np.ndarray,
                            bbox_xywh: Tuple[int, int, int, int],
                            fps: float,
                            rf_cfg: RFKLTConfig,
                            max_level: int) -> float:
    """论文公式(3-13)的 CentFeature：多层金字塔下，两类质心在 x 轴(Dist)差值加权和。"""
    rf = RFKLTExtractor(rf_cfg)
    ew_cfg = EWMAConfig(fps=float(fps))
    dist_list, _ref_pts = rf.dist_series(reference_gray, frames_gray, bbox_xywh, max_level=max_level)
    feats = build_2d_features(dist_list, ew_cfg)

    # KMeans 聚类获取两类质心（论文 K=2）
    km = KMeans(n_clusters=2, random_state=0, n_init="auto")
    labels = km.fit_predict(feats)
    c0, c1 = km.cluster_centers_
    diff_x = float(abs(c0[0] - c1[0]))  # abscissa difference
    return diff_x


def detect_object_region(frames_bgr: List[np.ndarray],
                         pp: PreprocessConfig,
                         rf_cfg: RFKLTConfig,
                         fps: float,
                         reference_idx: int = 0,
                         manual_roi: bool = False) -> Tuple[Tuple[int, int, int, int], np.ndarray]:
    """完整的对象区域检测（论文 Fig.3 流程）。

    返回：
      - bbox_xywh：最终目标区域
      - reference_gray：参考帧灰度图（后续工作状态检测要用）
    """
    if not frames_bgr:
        raise ValueError("Empty frames")

    # 统一缩放
    resized_bgr: List[np.ndarray] = []
    for f in frames_bgr:
        r, _ = resize_keep_aspect(f, pp.target_width)
        resized_bgr.append(r)
    frames_bgr = resized_bgr

    frames_gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames_bgr]
    reference_gray = frames_gray[reference_idx]

    if manual_roi:
        # 手动 ROI：直接返回 bbox
        # 为了避免 GUI 依赖在训练脚本外，这里不直接调用 selectROI
        # 训练脚本会在 manual_roi=True 时处理
        raise RuntimeError("manual_roi should be handled in scripts/train.py")

    # 1) 最大轮廓区域集合
    max_regions = detect_max_contour_regions(frames_bgr, pp)

    # 2) 候选区域筛选
    h, w = reference_gray.shape[:2]
    dist_thresh = float(min(h, w) / 10.0)  # 论文：min(resolution)/10
    cand = select_candidate_regions(max_regions, frames_gray, reference_gray, dist_thresh=dist_thresh)

    # 3) 对每个候选区域计算 CentFeature，选最大
    best_bbox = cand[0].bbox_xywh
    best_score = -1.0

    # 论文：i=0..4
    for r in cand:
        score = 0.0
        for level in range(0, rf_cfg.max_level_for_region + 1):
            diff_x = cent_feature_for_region(frames_gray, reference_gray, r.bbox_xywh,
                                             fps=fps, rf_cfg=rf_cfg, max_level=level)
            score += float(diff_x) / float(2 ** level)
        if score > best_score:
            best_score = score
            best_bbox = r.bbox_xywh

    return best_bbox, reference_gray
