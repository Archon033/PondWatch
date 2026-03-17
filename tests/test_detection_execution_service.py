from types import SimpleNamespace

import pytest

from src.services.detection_execution_service import DetectionExecutionError, DetectionExecutionService


class DummyVideoSource:
    def __init__(self, frames):
        self._frames = frames

    def frames(self, max_frames=None):
        for frame in self._frames:
            yield frame, None


def test_run_detection_returns_last_frame_result(monkeypatch):
    """测试 run_detection 汇总最后一帧结果与处理帧数"""
    service = DetectionExecutionService()
    runtime = SimpleNamespace(video_source=DummyVideoSource(["f1", "f2", "f3"]))
    results = [
        SimpleNamespace(state="OFF", confidence=0.6, fps=20.0, process_time_ms=50.0, dist=0.1, ewma=0.1),
        SimpleNamespace(state="OFF", confidence=0.7, fps=21.0, process_time_ms=48.0, dist=0.2, ewma=0.2),
        SimpleNamespace(state="ON", confidence=0.9, fps=22.0, process_time_ms=45.0, dist=0.3, ewma=0.25),
    ]

    monkeypatch.setattr(service, "_build_runtime", lambda **kwargs: runtime)
    monkeypatch.setattr(service, "_process_frame", lambda runtime_obj, frame: results.pop(0))

    result = service.run_detection("video.mp4", "model.joblib", fps_hint=15.0)

    assert result.state == "ON"
    assert result.confidence == 0.9
    assert result.fps == 22.0
    assert result.process_time_ms == 45.0
    assert result.dist == 0.3
    assert result.ewma == 0.25
    assert result.frames_processed == 3


def test_run_detection_raises_when_no_frames(monkeypatch):
    """测试 run_detection 在无有效帧时抛出异常"""
    service = DetectionExecutionService()
    runtime = SimpleNamespace(video_source=DummyVideoSource([]))

    monkeypatch.setattr(service, "_build_runtime", lambda **kwargs: runtime)

    with pytest.raises(DetectionExecutionError, match="未从输入视频中读取到有效帧"):
        service.run_detection("video.mp4", "model.joblib")


def test_build_runtime_raises_when_model_meta_missing_required_attrs(monkeypatch):
    """测试模型元数据缺少必要字段时抛出异常"""
    service = DetectionExecutionService()
    broken_meta = SimpleNamespace(
        reference_gray=None,
        bboxes_xywh=[],
        ewma=None,
        target_width=960,
    )

    monkeypatch.setattr(
        "src.services.detection_execution_service.load_model",
        lambda path: (object(), broken_meta),
    )

    with pytest.raises(DetectionExecutionError, match="模型元数据缺少必要字段"):
        service._build_runtime("video.mp4", "model.joblib", fps_hint=25.0, reconnect=False)
