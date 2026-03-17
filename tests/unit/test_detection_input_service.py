from io import BytesIO
from pathlib import Path

import pytest
from fastapi import HTTPException, UploadFile

from src.services import detection_input_service as detection_input_module
from src.services.detection_input_service import DetectionInputService


@pytest.fixture
def detection_input_service():
    return DetectionInputService()


def test_module_constants_resolve_project_root():
    project_root = Path(__file__).resolve().parents[2]

    assert detection_input_module.PROJECT_ROOT == project_root
    assert detection_input_module.DEFAULT_UPLOADS_DIR == project_root / "uploads"
    assert detection_input_module.ALLOWED_SOURCE_DIRECTORIES == (
        project_root / "videos",
        project_root / "uploads",
    )


def create_upload(filename: str, content: bytes, _content_type: str = "video/mp4") -> UploadFile:
    return UploadFile(filename=filename, file=BytesIO(content))


def test_prepare_source_path_input_returns_normalized_payload(detection_input_service, tmp_path, monkeypatch):
    allowed_dir = tmp_path / "videos"
    allowed_dir.mkdir()
    source_file = allowed_dir / "sample.mp4"
    source_file.write_bytes(b"video")
    monkeypatch.setattr(
        "src.services.detection_input_service.ALLOWED_SOURCE_DIRECTORIES",
        (allowed_dir,),
    )

    result = detection_input_service.prepare_source_path_input(str(source_file))

    assert result.input_type == "path"
    assert result.filename == "sample.mp4"
    assert result.source_path == source_file.resolve()
    assert result.is_temporary is False


@pytest.mark.parametrize(
    ("filename", "allowed", "expected_status", "expected_detail"),
    [
        ("sample.mp4", False, 403, "source_path 超出允许目录范围"),
        ("missing.mp4", True, 404, "source_path 对应文件不存在"),
        ("sample.txt", True, 422, "source_path 文件类型不受支持"),
    ],
)
def test_prepare_source_path_input_rejects_invalid_paths(
    detection_input_service,
    tmp_path,
    monkeypatch,
    filename,
    allowed,
    expected_status,
    expected_detail,
):
    allowed_dir = tmp_path / "videos"
    allowed_dir.mkdir()
    outside_dir = tmp_path / "external"
    outside_dir.mkdir()
    base_dir = allowed_dir if allowed else outside_dir
    source_file = base_dir / filename
    if filename != "missing.mp4":
        source_file.write_bytes(b"video")
    monkeypatch.setattr(
        "src.services.detection_input_service.ALLOWED_SOURCE_DIRECTORIES",
        (allowed_dir,),
    )

    with pytest.raises(HTTPException) as exc_info:
        detection_input_service.prepare_source_path_input(str(source_file))

    assert exc_info.value.status_code == expected_status
    assert exc_info.value.detail == expected_detail


def test_prepare_upload_input_saves_file_and_normalizes_filename(detection_input_service, tmp_path, monkeypatch):
    uploads_dir = tmp_path / "uploads"
    monkeypatch.setattr("src.services.detection_input_service.DEFAULT_UPLOADS_DIR", uploads_dir)
    upload = create_upload("nested/uploaded.mp4", b"video-bytes")

    result = detection_input_service.prepare_upload_input(upload)

    assert result.input_type == "upload"
    assert result.filename == "uploaded.mp4"
    assert result.source_path.exists()
    assert result.source_path.parent == uploads_dir.resolve()
    assert result.is_temporary is True
    result.source_path.unlink(missing_ok=True)


@pytest.mark.parametrize(
    ("upload", "expected_status", "expected_detail"),
    [
        (lambda: create_upload("bad.txt", b"video", "text/plain"), 422, "上传文件类型不受支持"),
        (lambda: create_upload("empty.mp4", b""), 422, "上传文件不能为空"),
    ],
)
def test_prepare_upload_input_rejects_invalid_uploads(
    detection_input_service,
    tmp_path,
    monkeypatch,
    upload,
    expected_status,
    expected_detail,
):
    monkeypatch.setattr("src.services.detection_input_service.DEFAULT_UPLOADS_DIR", tmp_path / "uploads")

    with pytest.raises(HTTPException) as exc_info:
        detection_input_service.prepare_upload_input(upload())

    assert exc_info.value.status_code == expected_status
    assert exc_info.value.detail == expected_detail


def test_prepare_upload_input_cleans_partial_file_when_size_exceeds_limit(detection_input_service, tmp_path, monkeypatch):
    uploads_dir = tmp_path / "uploads"
    monkeypatch.setattr("src.services.detection_input_service.DEFAULT_UPLOADS_DIR", uploads_dir)
    monkeypatch.setattr("src.services.detection_input_service.MAX_UPLOAD_SIZE_BYTES", 4)
    upload = create_upload("large.mp4", b"12345")

    with pytest.raises(HTTPException) as exc_info:
        detection_input_service.prepare_upload_input(upload)

    assert exc_info.value.status_code == 413
    assert exc_info.value.detail == "上传文件过大"
    assert uploads_dir.exists()
    assert list(uploads_dir.iterdir()) == []
