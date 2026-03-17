import pytest
from src.services.detection_execution_service import DetectionExecutionError

pytest.importorskip("fastapi")


def test_404_not_found(client):
    """测试未知路由返回 404"""
    response = client.get("/api/nonexistent")
    assert response.status_code == 404


def test_removed_status_endpoint_returns_404(client):
    """测试 /api/status 已移除"""
    response = client.get("/api/status")
    assert response.status_code == 404


def test_removed_config_endpoints_return_404(client):
    """测试 /api/config 读写端点已移除"""
    assert client.get("/api/config").status_code == 404
    assert client.put("/api/config", json={"alert_threshold": 1}).status_code == 404


def test_removed_history_endpoint_returns_404(client):
    """测试 /api/history 已移除"""
    response = client.get("/api/history")
    assert response.status_code == 404


def test_removed_alerts_endpoint_returns_404(client):
    """测试 /api/alerts 已移除"""
    response = client.get("/api/alerts")
    assert response.status_code == 404


def test_removed_metrics_endpoint_returns_404(client):
    """测试 /metrics 已移除"""
    response = client.get("/metrics")
    assert response.status_code == 404


def test_switch_model_rejects_path_outside_models_dir(client, tmp_path, monkeypatch):
    """测试切换模型拒绝模型目录外路径"""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    external_model = tmp_path / "external.joblib"
    external_model.write_text("dummy")
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))

    response = client.post("/api/models/switch", json={"path": str(external_model)})
    assert response.status_code == 403
    assert response.json()["detail"] == "model_path 超出允许目录范围"


def test_switch_model_not_found(client, tmp_path, monkeypatch):
    """测试切换不存在的模型"""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    missing_model = models_dir / "missing.joblib"
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))

    response = client.post("/api/models/switch", json={"path": str(missing_model)})
    assert response.status_code == 404
    data = response.json()
    assert "detail" in data
    assert "不存在" in data["detail"]


def test_switch_model_missing_path(client):
    """测试切换模型缺少 path 参数"""
    response = client.post("/api/models/switch", json={})
    assert response.status_code == 422


def test_switch_model_blank_path(client, tmp_path, monkeypatch):
    """测试切换模型拒绝空白 path"""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))

    response = client.post("/api/models/switch", json={"path": "   "})
    assert response.status_code == 422
    assert response.json()["detail"] == "model_path 不能为空"


def test_run_detection_requires_exactly_one_input(client, tmp_path, monkeypatch):
    """测试 file 与 source_path 必须二选一"""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model_file = models_dir / "test_model.joblib"
    model_file.write_text("dummy")
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))

    response = client.post(
        "/api/detections",
        data={"model_path": str(model_file)},
    )
    assert response.status_code == 422
    assert response.json()["detail"] == "file 与 source_path 必须且只能提供一个"

    response = client.post(
        "/api/detections",
        data={
            "source_path": "/tmp/video.mp4",
            "model_path": str(model_file),
        },
        files={"file": ("video.mp4", b"content", "video/mp4")},
    )
    assert response.status_code == 422
    assert response.json()["detail"] == "file 与 source_path 必须且只能提供一个"


def test_run_detection_rejects_invalid_upload_extension(client, tmp_path, monkeypatch):
    """测试上传非法扩展名文件"""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model_file = models_dir / "test_model.joblib"
    model_file.write_text("dummy")
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))

    response = client.post(
        "/api/detections",
        data={"model_path": str(model_file)},
        files={"file": ("video.txt", b"not-video", "text/plain")},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "上传文件类型不受支持"


def test_run_detection_rejects_empty_upload(client, tmp_path, monkeypatch):
    """测试上传空文件"""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model_file = models_dir / "test_model.joblib"
    model_file.write_text("dummy")
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))
    uploads_dir = tmp_path / "uploads"
    monkeypatch.setattr("src.services.detection_input_service.DEFAULT_UPLOADS_DIR", uploads_dir)

    response = client.post(
        "/api/detections",
        data={"model_path": str(model_file)},
        files={"file": ("empty.mp4", b"", "video/mp4")},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "上传文件不能为空"


def test_run_detection_rejects_source_path_outside_allowed_directories(client, tmp_path, monkeypatch):
    """测试 source_path 越界路径"""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model_file = models_dir / "test_model.joblib"
    model_file.write_text("dummy")
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))
    allowed_dir = tmp_path / "videos"
    allowed_dir.mkdir()
    outside_dir = tmp_path / "external"
    outside_dir.mkdir()
    outside_file = outside_dir / "sample.mp4"
    outside_file.write_bytes(b"video")
    monkeypatch.setattr("src.services.detection_input_service.ALLOWED_SOURCE_DIRECTORIES", (allowed_dir,))

    response = client.post(
        "/api/detections",
        data={
            "source_path": str(outside_file),
            "model_path": str(model_file),
        },
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "source_path 超出允许目录范围"


def test_run_detection_rejects_source_path_invalid_extension(client, tmp_path, monkeypatch):
    """测试 source_path 非法扩展名"""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model_file = models_dir / "test_model.joblib"
    model_file.write_text("dummy")
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))
    allowed_dir = tmp_path / "videos"
    allowed_dir.mkdir()
    invalid_file = allowed_dir / "sample.txt"
    invalid_file.write_text("not-video")
    monkeypatch.setattr("src.services.detection_input_service.ALLOWED_SOURCE_DIRECTORIES", (allowed_dir,))

    response = client.post(
        "/api/detections",
        data={
            "source_path": str(invalid_file),
            "model_path": str(model_file),
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "source_path 文件类型不受支持"


def test_run_detection_returns_not_found_when_model_missing(client, tmp_path, monkeypatch):
    """测试 models 目录内模型不存在"""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    allowed_dir = tmp_path / "videos"
    allowed_dir.mkdir()
    video_file = allowed_dir / "sample.mp4"
    video_file.write_bytes(b"video")
    missing_model = models_dir / "missing.joblib"
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))
    monkeypatch.setattr("src.services.detection_input_service.ALLOWED_SOURCE_DIRECTORIES", (allowed_dir,))

    response = client.post(
        "/api/detections",
        data={
            "source_path": str(video_file),
            "model_path": str(missing_model),
        },
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "模型文件不存在"


def test_run_detection_rejects_missing_model_outside_models_dir(client, tmp_path, monkeypatch):
    """测试 models 目录外不存在的模型路径也会被拒绝"""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    allowed_dir = tmp_path / "videos"
    allowed_dir.mkdir()
    video_file = allowed_dir / "sample.mp4"
    video_file.write_bytes(b"video")
    outside_missing_model = tmp_path / "external" / "missing.joblib"
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))
    monkeypatch.setattr("src.services.detection_input_service.ALLOWED_SOURCE_DIRECTORIES", (allowed_dir,))

    response = client.post(
        "/api/detections",
        data={
            "source_path": str(video_file),
            "model_path": str(outside_missing_model),
        },
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "model_path 超出允许目录范围"


def test_run_detection_maps_execution_error_to_422(client, mock_container, tmp_path, monkeypatch):
    """测试检测执行服务异常映射为 422"""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model_file = models_dir / "test_model.joblib"
    model_file.write_text("dummy")
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))
    allowed_dir = tmp_path / "videos"
    allowed_dir.mkdir()
    video_file = allowed_dir / "sample.mp4"
    video_file.write_bytes(b"video")
    monkeypatch.setattr("src.services.detection_input_service.ALLOWED_SOURCE_DIRECTORIES", (allowed_dir,))
    mock_container.detection_execution_service.side_effect = DetectionExecutionError("bad video")

    response = client.post(
        "/api/detections",
        data={
            "source_path": str(video_file),
            "model_path": str(model_file),
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "视频检测执行失败"


def test_run_detection_maps_unexpected_execution_error_to_500(client, mock_container, tmp_path, monkeypatch):
    """测试检测执行服务未预期异常会返回脱敏后的 500"""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model_file = models_dir / "test_model.joblib"
    model_file.write_text("dummy")
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))
    allowed_dir = tmp_path / "videos"
    allowed_dir.mkdir()
    video_file = allowed_dir / "sample.mp4"
    video_file.write_bytes(b"video")
    monkeypatch.setattr("src.services.detection_input_service.ALLOWED_SOURCE_DIRECTORIES", (allowed_dir,))
    mock_container.detection_execution_service.side_effect = RuntimeError("boom")

    response = client.post(
        "/api/detections",
        data={
            "source_path": str(video_file),
            "model_path": str(model_file),
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "视频检测执行失败"


def test_run_detection_cleans_uploaded_file_when_execution_fails(client, mock_container, tmp_path, monkeypatch):
    """测试上传文件在检测执行失败后也会被清理"""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model_file = models_dir / "test_model.joblib"
    model_file.write_text("dummy")
    uploads_dir = tmp_path / "uploads"
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))
    monkeypatch.setattr("src.services.detection_input_service.DEFAULT_UPLOADS_DIR", uploads_dir)
    mock_container.detection_execution_service.side_effect = DetectionExecutionError("bad video")

    response = client.post(
        "/api/detections",
        data={"model_path": str(model_file)},
        files={"file": ("uploaded.mp4", b"fake-video-content", "video/mp4")},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "视频检测执行失败"
    assert uploads_dir.exists()
    assert list(uploads_dir.iterdir()) == []
