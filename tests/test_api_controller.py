import pytest

pytest.importorskip("fastapi")


def test_list_models(client, tmp_path, monkeypatch):
    """测试 GET /api/models"""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model_file = models_dir / "test_model.joblib"
    model_file.write_text("dummy")
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))

    response = client.get("/api/models")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert any(item["name"] == "test_model.joblib" for item in data)


def test_switch_model_success(client, tmp_path, monkeypatch):
    """测试 POST /api/models/switch 成功场景"""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model_file = models_dir / "test_model.joblib"
    model_file.write_text("dummy")
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))

    response = client.post("/api/models/switch", json={"path": str(model_file)})
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True


def test_run_detection_with_source_path_success(client, mock_container, tmp_path, monkeypatch):
    """测试 POST /api/detections 使用 source_path 成功场景"""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model_file = models_dir / "test_model.joblib"
    model_file.write_text("dummy")
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir()
    video_file = videos_dir / "sample.mp4"
    video_file.write_bytes(b"video-bytes")
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))
    monkeypatch.setattr("src.services.detection_input_service.ALLOWED_SOURCE_DIRECTORIES", (videos_dir,))

    response = client.post(
        "/api/detections",
        data={
            "source_path": str(video_file),
            "model_path": str(model_file),
            "fps_hint": "18.5",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["input"] == {"type": "path", "filename": "sample.mp4"}
    assert data["model"]["path"] == str(model_file.resolve())
    assert data["result"]["state"] == "ON"
    assert data["result"]["confidence"] == 0.97
    assert data["result"]["frames_processed"] == 12
    assert mock_container.detection_execution_service.calls == [
        {
            "source_path": str(video_file.resolve()),
            "model_path": str(model_file.resolve()),
            "fps_hint": 18.5,
        }
    ]


def test_run_detection_with_upload_success(client, mock_container, tmp_path, monkeypatch):
    """测试 POST /api/detections 上传文件成功场景"""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model_file = models_dir / "test_model.joblib"
    model_file.write_text("dummy")
    uploads_dir = tmp_path / "uploads"
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))
    monkeypatch.setattr("src.services.detection_input_service.DEFAULT_UPLOADS_DIR", uploads_dir)

    response = client.post(
        "/api/detections",
        data={
            "model_path": str(model_file),
            "fps_hint": "30",
        },
        files={"file": ("uploaded.mp4", b"fake-video-content", "video/mp4")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["input"] == {"type": "upload", "filename": "uploaded.mp4"}
    assert data["model"]["path"] == str(model_file.resolve())
    assert data["result"]["fps"] == 24.5
    assert data["result"]["process_time_ms"] == 40.8
    assert uploads_dir.exists()
    assert list(uploads_dir.iterdir()) == []
    assert len(mock_container.detection_execution_service.calls) == 1
    assert mock_container.detection_execution_service.calls[0]["model_path"] == str(model_file.resolve())
    assert mock_container.detection_execution_service.calls[0]["fps_hint"] == 30.0


@pytest.mark.anyio
async def test_run_detection_offloads_sync_execution_to_threadpool(mock_container, tmp_path, monkeypatch):
    """测试 POST /api/detections 会通过线程池执行同步检测"""
    from httpx import ASGITransport, AsyncClient
    from src.controllers.api_controller import create_app

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model_file = models_dir / "test_model.joblib"
    model_file.write_text("dummy")
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir()
    video_file = videos_dir / "sample.mp4"
    video_file.write_bytes(b"video-bytes")
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))
    monkeypatch.setattr("src.services.detection_input_service.ALLOWED_SOURCE_DIRECTORIES", (videos_dir,))

    threadpool_calls = []

    async def fake_run_in_threadpool(func, *args, **kwargs):
        threadpool_calls.append({"func": func, "args": args, "kwargs": kwargs})
        return func(*args, **kwargs)

    monkeypatch.setattr("src.controllers.api_controller.run_in_threadpool", fake_run_in_threadpool)

    app = create_app(mock_container)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as async_client:
        response = await async_client.post(
            "/api/detections",
            data={
                "source_path": str(video_file),
                "model_path": str(model_file),
                "fps_hint": "18.5",
            },
        )

    assert response.status_code == 200
    assert len(threadpool_calls) == 1
    assert threadpool_calls[0]["func"].__func__ == mock_container.detection_execution_service.run_detection.__func__
    assert threadpool_calls[0]["func"].__self__ is mock_container.detection_execution_service
    assert threadpool_calls[0]["args"] == ()
    assert threadpool_calls[0]["kwargs"] == {
        "source_path": str(video_file.resolve()),
        "model_path": str(model_file.resolve()),
        "fps_hint": 18.5,
    }
    assert mock_container.detection_execution_service.calls == [
        {
            "source_path": str(video_file.resolve()),
            "model_path": str(model_file.resolve()),
            "fps_hint": 18.5,
        }
    ]


@pytest.mark.anyio
async def test_run_detection_offloads_upload_save_to_threadpool(mock_container, tmp_path, monkeypatch):
    """测试上传保存与检测执行都会通过线程池处理"""
    from httpx import ASGITransport, AsyncClient
    from src.controllers.api_controller import create_app

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model_file = models_dir / "test_model.joblib"
    model_file.write_text("dummy")
    uploads_dir = tmp_path / "uploads"
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))
    monkeypatch.setattr("src.services.detection_input_service.DEFAULT_UPLOADS_DIR", uploads_dir)

    threadpool_calls = []

    async def fake_run_in_threadpool(func, *args, **kwargs):
        threadpool_calls.append({"func": func, "args": args, "kwargs": kwargs})
        return func(*args, **kwargs)

    monkeypatch.setattr("src.controllers.api_controller.run_in_threadpool", fake_run_in_threadpool)

    app = create_app(mock_container)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as async_client:
        response = await async_client.post(
            "/api/detections",
            data={"model_path": str(model_file), "fps_hint": "30"},
            files={"file": ("uploaded.mp4", b"fake-video-content", "video/mp4")},
        )

    assert response.status_code == 200
    assert len(threadpool_calls) == 2
    assert threadpool_calls[0]["func"].__func__ == mock_container.detection_input_service.prepare_upload_input.__func__
    assert threadpool_calls[0]["func"].__self__ is mock_container.detection_input_service
    assert threadpool_calls[0]["args"][0].filename == "uploaded.mp4"
    assert threadpool_calls[0]["kwargs"] == {}
    assert threadpool_calls[1]["func"].__func__ == mock_container.detection_execution_service.run_detection.__func__
    assert threadpool_calls[1]["func"].__self__ is mock_container.detection_execution_service
    assert threadpool_calls[1]["args"] == ()
    assert threadpool_calls[1]["kwargs"] == {
        "source_path": mock_container.detection_execution_service.calls[0]["source_path"],
        "model_path": str(model_file.resolve()),
        "fps_hint": 30.0,
    }
    assert list(uploads_dir.iterdir()) == []


def test_run_detection_with_upload_returns_normalized_filename(client, tmp_path, monkeypatch):
    """测试上传响应中的文件名会规范化为 basename"""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model_file = models_dir / "test_model.joblib"
    model_file.write_text("dummy")
    uploads_dir = tmp_path / "uploads"
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))
    monkeypatch.setattr("src.services.detection_input_service.DEFAULT_UPLOADS_DIR", uploads_dir)

    response = client.post(
        "/api/detections",
        data={"model_path": str(model_file)},
        files={"file": ("nested/uploaded.mp4", b"fake-video-content", "video/mp4")},
    )

    assert response.status_code == 200
    assert response.json()["input"] == {"type": "upload", "filename": "uploaded.mp4"}


def test_run_detection_rejects_model_outside_models_dir(client, tmp_path, monkeypatch):
    """测试 POST /api/detections 拒绝 models 目录外的模型路径"""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    allowed_video_dir = tmp_path / "videos"
    allowed_video_dir.mkdir()
    video_file = allowed_video_dir / "sample.mp4"
    video_file.write_bytes(b"video-bytes")
    external_model = tmp_path / "external.joblib"
    external_model.write_text("dummy")
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))
    monkeypatch.setattr("src.services.detection_input_service.ALLOWED_SOURCE_DIRECTORIES", (allowed_video_dir,))

    response = client.post(
        "/api/detections",
        data={
            "source_path": str(video_file),
            "model_path": str(external_model),
        },
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "model_path 超出允许目录范围"


def test_run_detection_masks_execution_error(client, mock_container, tmp_path, monkeypatch):
    """测试 POST /api/detections 对执行异常做脱敏"""
    from src.services.detection_execution_service import DetectionExecutionError

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model_file = models_dir / "test_model.joblib"
    model_file.write_text("dummy")
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir()
    video_file = videos_dir / "sample.mp4"
    video_file.write_bytes(b"video-bytes")
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))
    monkeypatch.setattr("src.services.detection_input_service.ALLOWED_SOURCE_DIRECTORIES", (videos_dir,))
    mock_container.detection_execution_service.side_effect = DetectionExecutionError("C:/secret/model.joblib load failed")

    response = client.post(
        "/api/detections",
        data={
            "source_path": str(video_file),
            "model_path": str(model_file),
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "视频检测执行失败"


def test_removed_video_stream_endpoint_returns_404(client):
    """测试 GET /api/video/stream 已移除"""
    response = client.get("/api/video/stream")
    assert response.status_code == 404


def test_root_path_returns_404_after_static_mount_removed(client):
    """测试根路径不再挂载静态页面"""
    response = client.get("/")
    assert response.status_code == 404
