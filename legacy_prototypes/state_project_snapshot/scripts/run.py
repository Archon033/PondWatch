from __future__ import annotations

import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))  # ensure project root on PYTHONPATH

import argparse
import time
from collections import deque
from typing import Deque, Optional, Tuple

import cv2
import numpy as np

from aerator_cv.cli_utils import VideoSource, resize_keep_aspect
from aerator_cv.config import RuntimeConfig
from aerator_cv.ewma import SlidingEWMA
from aerator_cv.model_io import load_model
from aerator_cv.rf_klt import RFKLTExtractor
from aerator_cv.visualize import draw_bbox, draw_matches, draw_state_panel


def parse_args():
    p = argparse.ArgumentParser(description="Run aerator working state detection")
    p.add_argument("--source", required=True, help="video path or stream url")
    p.add_argument("--model", required=True, help="trained model path (.joblib)")
    p.add_argument("--fps", type=float, default=25.0, help="fps hint when source fps not available")
    p.add_argument("--no_reconnect", action="store_true", help="disable reconnect for streams")
    p.add_argument("--vote", type=int, default=7, help="majority vote window (frames)")
    p.add_argument("--no_debug", action="store_true", help="hide debug overlays")
    return p.parse_args()


def majority_vote(votes: Deque[int]) -> int:
    if not votes:
        return 0
    s = sum(votes)
    return 1 if s >= (len(votes) / 2) else 0


def main():
    args = parse_args()
    svm, meta = load_model(args.model)

    rt_cfg = RuntimeConfig(vote_window=args.vote, show_debug=(not args.no_debug),
                           reconnect=(not args.no_reconnect))

    vs = VideoSource(args.source, fps_hint=args.fps, reconnect=rt_cfg.reconnect, reconnect_wait_sec=rt_cfg.reconnect_wait_sec)

    extractor = RFKLTExtractor(meta.rfklt)
    ew = SlidingEWMA(meta.ewma)
    vote_buf: Deque[int] = deque(maxlen=rt_cfg.vote_window)

    ref_gray = meta.reference_gray.copy()
    ref_pts = meta.ref_corners.copy() if meta.ref_corners is not None else None
    bbox = meta.bbox_xywh

    t0 = time.time()
    frame_count = 0
    show_debug = rt_cfg.show_debug

    for frame_bgr, fps_read in vs.frames(max_frames=None):
        frame_count += 1
        fps = fps_read

        frame_r, _ = resize_keep_aspect(frame_bgr, meta.target_width)
        gray = cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY)

        # RF-KLT Dist feature
        res = extractor.dist_feature(ref_gray, gray, bbox_xywh=bbox, ref_pts=ref_pts, max_level=meta.rfklt.max_level)
        ref_pts = res.ref_pts  # 保持一致（一般不变）
        dist = res.dist
        ewma_val = ew.update(dist)
        feat = np.array([[dist, ewma_val]], dtype=np.float32)

        pred = int(svm.predict(feat)[0])
        vote_buf.append(pred)
        pred_smooth = majority_vote(vote_buf)

        # probability score
        try:
            score = float(svm.predict_proba(feat)[0, 1])
        except Exception:
            score = float(pred)

        state = "WORKING" if pred_smooth == 1 else "STOPPED"

        # overlay
        vis = frame_r.copy()
        draw_bbox(vis, bbox, color=(0, 255, 0) if pred_smooth == 1 else (0, 0, 255))
        draw_state_panel(vis, state=state, score=score)

        if show_debug:
            draw_matches(vis, res.ref_pts, res.cur_pts, res.status)

        # FPS display
        if frame_count % 10 == 0:
            t1 = time.time()
            dt = t1 - t0
            disp_fps = frame_count / dt if dt > 1e-6 else 0.0
        else:
            disp_fps = None

        cv2.imshow("Aerator Monitor (paper-like RF-KLT)", vis)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('d'):
            show_debug = not show_debug
        elif key == ord('r'):
            # 论文：参考帧可取任意关闭状态帧；运行中可重置参考帧以适应光照变化
            ref_gray = gray.copy()
            ref_pts = extractor.detect_corners(ref_gray, bbox)
            ew.reset()
            vote_buf.clear()
            print("[Run] Reference frame reset (please ensure aerator is CLOSED when pressing 'r').")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
