from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator, Optional, Tuple, Union

import cv2
import numpy as np


def resize_keep_aspect(frame: np.ndarray, target_width: int) -> Tuple[np.ndarray, float]:
    """等比例缩放到目标宽度，返回缩放后的 frame 与 scale (new/old)。"""
    if target_width <= 0:
        return frame, 1.0
    h, w = frame.shape[:2]
    if w == 0:
        return frame, 1.0
    if w == target_width:
        return frame, 1.0
    scale = target_width / float(w)
    new_h = int(round(h * scale))
    resized = cv2.resize(frame, (target_width, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


@dataclass
class VideoSource:
    source: Union[str, int]
    fps_hint: float = 25.0
    reconnect: bool = False
    reconnect_wait_sec: float = 1.0
    max_fail: int = 100

    def open(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.source)
        return cap

    def frames(self, max_frames: Optional[int] = None) -> Iterator[Tuple[np.ndarray, float]]:
        """迭代读取帧，yield (frame_bgr, fps)"""
        cap = self.open()
        fail = 0
        read_frames = 0

        def get_fps() -> float:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps is None or fps <= 1e-3:
                return float(self.fps_hint)
            return float(fps)

        try:
            while True:
                if max_frames is not None and read_frames >= max_frames:
                    break
                if not cap.isOpened():
                    if not self.reconnect:
                        break
                    time.sleep(self.reconnect_wait_sec)
                    cap.release()
                    cap = self.open()
                    continue

                ok, frame = cap.read()
                if not ok or frame is None:
                    fail += 1
                    if not self.reconnect or fail > self.max_fail:
                        break
                    time.sleep(self.reconnect_wait_sec)
                    cap.release()
                    cap = self.open()
                    continue

                fail = 0
                read_frames += 1
                yield frame, get_fps()
        finally:
            cap.release()


def select_roi_rect(frame_bgr: np.ndarray, win_name: str = "Select ROI") -> Tuple[int, int, int, int]:
    """手动框选矩形 ROI（用于自动检测失败的兜底）。"""
    r = cv2.selectROI(win_name, frame_bgr, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(win_name)
    x, y, w, h = map(int, r)
    return x, y, w, h
