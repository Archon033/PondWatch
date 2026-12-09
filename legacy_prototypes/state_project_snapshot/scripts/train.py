from __future__ import annotations

import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))  # ensure project root on PYTHONPATH

import argparse
import os
from pathlib import Path
from typing import List

import cv2
import numpy as np
from sklearn.svm import SVC

from aerator_cv.cli_utils import VideoSource, resize_keep_aspect, select_roi_rect
from aerator_cv.config import EWMAConfig, ModelMeta, PreprocessConfig, RFKLTConfig
from aerator_cv.dataset import enforce_balance, kmeans_label_2class, remove_outliers_by_centroid
from aerator_cv.ewma import build_2d_features
from aerator_cv.model_io import save_model
from aerator_cv.object_region import detect_object_region
from aerator_cv.rf_klt import RFKLTExtractor


def parse_args():
    p = argparse.ArgumentParser(description="Train aerator working state classifier (paper-like RF-KLT pipeline)")
    p.add_argument("--source", required=True, help="training video path or stream url")
    p.add_argument("--out_model", required=True, help="output model path (.joblib)")
    p.add_argument("--target_width", type=int, default=960, help="resize width for processing")
    p.add_argument("--max_frames", type=int, default=600, help="max frames to read for training")
    p.add_argument("--fps", type=float, default=25.0, help="fps hint when video fps not available")
    p.add_argument("--reference_idx", type=int, default=0, help="reference frame index (should be CLOSED state)")
    p.add_argument("--manual_roi", action="store_true", help="use manual ROI instead of auto object region detection")
    p.add_argument("--show_preview", action="store_true", help="show preview during training")
    return p.parse_args()


def main():
    args = parse_args()
    pp = PreprocessConfig(target_width=args.target_width)
    rf_cfg = RFKLTConfig()
    fps_hint = args.fps

    vs = VideoSource(args.source, fps_hint=fps_hint, reconnect=False)
    frames_bgr: List[np.ndarray] = []
    fps = fps_hint

    print(f"[Train] Reading frames from {args.source} ...")
    for frame, fps_read in vs.frames(max_frames=args.max_frames):
        fps = fps_read
        frame_r, _ = resize_keep_aspect(frame, pp.target_width)
        frames_bgr.append(frame_r)
        if args.show_preview:
            cv2.imshow("Preview", frame_r)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    if args.show_preview:
        cv2.destroyWindow("Preview")

    if len(frames_bgr) < 10:
        raise RuntimeError("Too few frames for training")

    # 选择参考帧（论文：关闭状态任意帧）
    reference_idx = min(max(args.reference_idx, 0), len(frames_bgr)-1)

    frames_gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames_bgr]
    reference_gray = frames_gray[reference_idx]

    # 目标区域检测
    if args.manual_roi:
        print("[Train] Manual ROI mode: please select ROI rectangle on reference frame.")
        ref_bgr = frames_bgr[reference_idx]
        x, y, w, h = select_roi_rect(ref_bgr, win_name="Select ROI (manual)")
        bbox = (x, y, w, h)
    else:
        print("[Train] Auto object region detection (paper Fig.3 flow) ...")
        bbox, reference_gray = detect_object_region(frames_bgr, pp=pp, rf_cfg=rf_cfg,
                                                    fps=fps, reference_idx=reference_idx,
                                                    manual_roi=False)

    print(f"[Train] Detected object region bbox(x,y,w,h) = {bbox}")

    # 工作状态检测训练：RF-KLT Dist (maxLevel=4) -> EWMA -> 2D -> KMeans label -> SVM
    extractor = RFKLTExtractor(rf_cfg)
    dist_list, ref_pts = extractor.dist_series(reference_gray, frames_gray, bbox_xywh=bbox, max_level=rf_cfg.max_level)
    ew_cfg = EWMAConfig(fps=fps)
    feats_2d = build_2d_features(dist_list, ew_cfg)

    ds = kmeans_label_2class(feats_2d)
    ds = remove_outliers_by_centroid(ds, z_thresh=3.0)
    ds = enforce_balance(ds, max_ratio=5.0)

    print(f"[Train] Dataset size after clean: {len(ds.X)} | closed={int((ds.y==0).sum())} open={int((ds.y==1).sum())}")

    svm = SVC(C=1.0, kernel='linear', probability=True)
    svm.fit(ds.X, ds.y)

    train_acc = float((svm.predict(ds.X) == ds.y).mean())
    print(f"[Train] Training accuracy (quick check): {train_acc:.4f}")

    out_path = Path(args.out_model)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta = ModelMeta(
        target_width=pp.target_width,
        fps=float(fps),
        bbox_xywh=bbox,
        reference_gray=reference_gray,
        ref_corners=ref_pts,
        rfklt=rf_cfg,
        ewma=ew_cfg,
    )

    save_model(str(out_path), svm, meta)
    print(f"[Train] Model saved to: {out_path}")


if __name__ == "__main__":
    main()
