from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, List, Optional, Tuple

import cv2
import numpy as np

from aerator_cv.cli_utils import VideoSource, resize_keep_aspect
from aerator_cv.ewma import SlidingEWMA
from aerator_cv.logger import setup_logger
from aerator_cv.model_io import load_model
from aerator_cv.rf_klt import RFKLTExtractor

logger = setup_logger("aerator_cv.detection_execution_service")


@dataclass(frozen=True)
class DetectionExecutionResult:
    state: str
    confidence: float
    fps: float
    process_time_ms: float
    dist: float
    ewma: float
    frames_processed: int


@dataclass(frozen=True)
class FrameProcessingResult:
    state: str
    confidence: float
    fps: float
    process_time_ms: float
    dist: float
    ewma: float
    frame: np.ndarray


@dataclass
class DetectionRuntime:
    svm: Any
    extractor: RFKLTExtractor
    video_source: VideoSource
    target_width: int
    reference_gray: np.ndarray
    bboxes: List[Tuple[int, int, int, int]]
    ref_pts_list: List[Optional[np.ndarray]]
    ewmas: List[SlidingEWMA]
    vote_buffers: List[Deque[int]]
    max_level: int


class DetectionExecutionError(Exception):
    """检测执行异常。"""


class DetectionExecutionService:
    """统一封装同步检测执行链。"""

    def run_detection(self, source_path: str, model_path: str, fps_hint: float = 25.0) -> DetectionExecutionResult:
        runtime = self._build_runtime(source_path=source_path, model_path=model_path, fps_hint=fps_hint, reconnect=False)
        frames_processed = 0
        last_result: Optional[FrameProcessingResult] = None

        for frame_bgr, _ in runtime.video_source.frames(max_frames=None):
            last_result = self._process_frame(runtime, frame_bgr)
            frames_processed += 1

        if last_result is None:
            raise DetectionExecutionError("未从输入视频中读取到有效帧")

        return DetectionExecutionResult(
            state=last_result.state,
            confidence=last_result.confidence,
            fps=last_result.fps,
            process_time_ms=last_result.process_time_ms,
            dist=last_result.dist,
            ewma=last_result.ewma,
            frames_processed=frames_processed,
        )

    def _build_runtime(
        self,
        source_path: str,
        model_path: str,
        fps_hint: float,
        reconnect: bool,
    ) -> DetectionRuntime:
        try:
            svm, meta = load_model(model_path)
        except Exception as exc:
            raise DetectionExecutionError(str(exc)) from exc

        required_attrs = ("rfklt", "reference_gray", "bboxes_xywh", "ewma", "target_width")
        missing_attrs = [name for name in required_attrs if not hasattr(meta, name)]
        if missing_attrs:
            raise DetectionExecutionError(f"模型元数据缺少必要字段: {', '.join(missing_attrs)}")

        extractor = RFKLTExtractor(meta.rfklt)
        video_source = VideoSource(source_path, fps_hint=fps_hint, reconnect=reconnect)
        reference_gray = meta.reference_gray.copy()
        bboxes = [tuple(map(int, bbox)) for bbox in meta.bboxes_xywh]
        meta_ref_corners_list = getattr(meta, "ref_corners_list", None)

        ref_pts_list: List[Optional[np.ndarray]] = []
        ewmas: List[SlidingEWMA] = []
        vote_buffers: List[Deque[int]] = []

        for index, bbox in enumerate(bboxes):
            points = None
            if meta_ref_corners_list is not None and index < len(meta_ref_corners_list):
                ref_points = meta_ref_corners_list[index]
                points = ref_points.copy() if ref_points is not None else None
            if points is None:
                points = extractor.detect_corners(reference_gray, bbox)
            ref_pts_list.append(points)
            ewmas.append(SlidingEWMA(meta.ewma))
            vote_buffers.append(deque(maxlen=7))

        return DetectionRuntime(
            svm=svm,
            extractor=extractor,
            video_source=video_source,
            target_width=int(meta.target_width),
            reference_gray=reference_gray,
            bboxes=bboxes,
            ref_pts_list=ref_pts_list,
            ewmas=ewmas,
            vote_buffers=vote_buffers,
            max_level=meta.rfklt.max_level,
        )

    def _process_frame(self, runtime: DetectionRuntime, frame_bgr: np.ndarray) -> FrameProcessingResult:
        frame_start = time.time()
        resized_frame, _ = resize_keep_aspect(frame_bgr, runtime.target_width)
        gray = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2GRAY)

        predictions: List[int] = []
        confidences: List[float] = []
        dists: List[float] = []
        ewma_values: List[float] = []

        for index, bbox in enumerate(runtime.bboxes):
            result = runtime.extractor.dist_feature(
                runtime.reference_gray,
                gray,
                bbox_xywh=bbox,
                ref_pts=runtime.ref_pts_list[index],
                max_level=runtime.max_level,
            )
            runtime.ref_pts_list[index] = result.ref_pts
            dist = result.dist
            ewma_value = runtime.ewmas[index].update(dist)
            feature = np.array([[dist, ewma_value]], dtype=np.float32)
            prediction = int(runtime.svm.predict(feature)[0])
            runtime.vote_buffers[index].append(prediction)
            smooth_prediction = self._majority_vote(runtime.vote_buffers[index])

            predictions.append(smooth_prediction)
            dists.append(float(dist))
            ewma_values.append(float(ewma_value))

            predict_proba = getattr(runtime.svm, "predict_proba", None)
            if callable(predict_proba):
                probabilities = predict_proba(feature)[0]
                confidences.append(float(np.max(probabilities)))
            else:
                confidences.append(float(smooth_prediction))

        state_prediction = 1 if any(prediction == 1 for prediction in predictions) else 0
        elapsed = time.time() - frame_start
        process_time_ms = elapsed * 1000.0
        fps = 1.0 / elapsed if elapsed > 1e-6 else 0.0

        return FrameProcessingResult(
            state=self._normalize_state(state_prediction),
            confidence=max(confidences) if confidences else 0.0,
            fps=fps,
            process_time_ms=process_time_ms,
            dist=max(dists) if dists else 0.0,
            ewma=max(ewma_values) if ewma_values else 0.0,
            frame=resized_frame,
        )

    @staticmethod
    def _majority_vote(buffer: Deque[int]) -> int:
        if not buffer:
            return 0
        return 1 if sum(buffer) > len(buffer) / 2 else 0

    @staticmethod
    def _normalize_state(prediction: int) -> str:
        return "ON" if prediction == 1 else "OFF"
