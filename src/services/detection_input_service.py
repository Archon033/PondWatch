from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from fastapi import HTTPException, UploadFile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UPLOADS_DIR = PROJECT_ROOT / "uploads"
ALLOWED_SOURCE_DIRECTORIES = (
    PROJECT_ROOT / "videos",
    PROJECT_ROOT / "uploads",
)
SUPPORTED_VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv"}
MAX_UPLOAD_SIZE_BYTES = 100 * 1024 * 1024


@dataclass(frozen=True)
class PreparedDetectionInput:
    input_type: str
    filename: str
    source_path: Path
    is_temporary: bool


class DetectionInputService:
    """负责检测输入准备、路径校验与上传保存。"""

    def prepare_source_path_input(self, source_path: str) -> PreparedDetectionInput:
        resolved_path = self.validate_source_path(source_path)
        return PreparedDetectionInput(
            input_type="path",
            filename=resolved_path.name,
            source_path=resolved_path,
            is_temporary=False,
        )

    def prepare_upload_input(self, upload: UploadFile) -> PreparedDetectionInput:
        saved_path = self.save_upload_file(upload)
        normalized_name = Path(upload.filename or "").name or saved_path.name
        return PreparedDetectionInput(
            input_type="upload",
            filename=normalized_name,
            source_path=saved_path,
            is_temporary=True,
        )

    def validate_source_path(self, source_path: str) -> Path:
        if not source_path or not source_path.strip():
            raise HTTPException(status_code=422, detail="source_path 不能为空")

        candidate = Path(source_path).expanduser()
        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate
        candidate = candidate.resolve()

        allowed = any(candidate.is_relative_to(base.resolve()) for base in ALLOWED_SOURCE_DIRECTORIES)
        if not allowed:
            raise HTTPException(status_code=403, detail="source_path 超出允许目录范围")
        if not candidate.exists() or not candidate.is_file():
            raise HTTPException(status_code=404, detail="source_path 对应文件不存在")
        if candidate.suffix.lower() not in SUPPORTED_VIDEO_SUFFIXES:
            raise HTTPException(status_code=422, detail="source_path 文件类型不受支持")
        return candidate

    def save_upload_file(self, upload: UploadFile) -> Path:
        filename = Path(upload.filename or "").name
        if not filename:
            raise HTTPException(status_code=422, detail="上传文件名不能为空")
        if Path(filename).suffix.lower() not in SUPPORTED_VIDEO_SUFFIXES:
            raise HTTPException(status_code=422, detail="上传文件类型不受支持")

        DEFAULT_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        suffix = Path(filename).suffix.lower()
        bytes_written = 0
        chunk_size = 1024 * 1024
        saved_path: Optional[Path] = None

        try:
            with tempfile.NamedTemporaryFile(dir=DEFAULT_UPLOADS_DIR, suffix=suffix, prefix="upload-", delete=False) as tmp_file:
                saved_path = Path(tmp_file.name)
                while True:
                    chunk = upload.file.read(chunk_size)
                    if not chunk:
                        break
                    bytes_written += len(chunk)
                    if bytes_written > MAX_UPLOAD_SIZE_BYTES:
                        raise HTTPException(status_code=413, detail="上传文件过大")
                    tmp_file.write(chunk)

            if bytes_written == 0:
                raise HTTPException(status_code=422, detail="上传文件不能为空")

            return saved_path.resolve()
        except Exception:
            if saved_path is not None:
                saved_path.unlink(missing_ok=True)
            raise
