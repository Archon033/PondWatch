from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


def draw_bbox(img: np.ndarray, bbox_xywh: Tuple[int, int, int, int], color=(0, 255, 0), thickness: int = 2) -> None:
    x, y, w, h = bbox_xywh
    cv2.rectangle(img, (x, y), (x+w, y+h), color, thickness)


def draw_state_panel(img: np.ndarray, state: str, score: float, fps: Optional[float] = None) -> None:
    cv2.rectangle(img, (0, 0), (420, 70), (0, 0, 0), -1)
    cv2.putText(img, f"State: {state}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (0, 255, 0) if state == "WORKING" else (0, 0, 255), 2)
    cv2.putText(img, f"SVM score: {score:.3f}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1)
    if fps is not None:
        cv2.putText(img, f"FPS: {fps:.1f}", (260, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1)


def draw_matches(img: np.ndarray, ref_pts: np.ndarray, cur_pts: Optional[np.ndarray], status: Optional[np.ndarray]) -> None:
    if cur_pts is None or status is None or ref_pts is None:
        return
    for (p0, p1, st) in zip(ref_pts.reshape(-1, 2), cur_pts.reshape(-1, 2), status.reshape(-1)):
        if int(st) != 1:
            continue
        p0t = tuple(map(int, p0))
        p1t = tuple(map(int, p1))
        cv2.circle(img, p0t, 3, (255, 0, 0), -1)
        cv2.circle(img, p1t, 3, (0, 255, 255), -1)
        cv2.line(img, p0t, p1t, (200, 200, 0), 1)
