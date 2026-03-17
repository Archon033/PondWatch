from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import HTTPException

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATTERNS = ("*.joblib", "*.pkl")
SUPPORTED_MODEL_SUFFIXES = {".joblib", ".pkl"}
DEFAULT_DETECTION_MODEL_NAME = "trained_Paddle_wheel_model.joblib"


class ModelRegistryService:
    """负责模型目录解析、模型列表与模型路径校验。"""

    def resolve_models_dir(self) -> Path:
        configured_dir = os.environ.get("AERATOR_MODELS_DIR")
        if not configured_dir:
            return DEFAULT_MODELS_DIR.resolve()

        candidate = Path(configured_dir).expanduser()
        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate
        return candidate.resolve()

    def list_available_models(self) -> List[Dict[str, str]]:
        models_dir = self.resolve_models_dir()
        if not models_dir.exists() or not models_dir.is_dir():
            return []

        model_paths: List[Path] = []
        for pattern in MODEL_PATTERNS:
            model_paths.extend(path for path in models_dir.glob(pattern) if path.is_file())

        unique_paths = sorted({path.resolve(): path for path in model_paths}.values(), key=lambda path: path.name)
        return [{"name": path.name, "path": str(path.resolve())} for path in unique_paths]

    def resolve_detection_model_path(self, model_path: Optional[str]) -> Path:
        models_dir = self.resolve_models_dir()
        if model_path is None:
            candidate = (models_dir / DEFAULT_DETECTION_MODEL_NAME).resolve()
        else:
            normalized_model_path = model_path.strip()
            if not normalized_model_path:
                raise HTTPException(status_code=422, detail="model_path 不能为空")
            candidate = Path(normalized_model_path).expanduser()
            if not candidate.is_absolute():
                candidate = models_dir / candidate
            candidate = candidate.resolve()

        if not candidate.is_relative_to(models_dir):
            raise HTTPException(status_code=403, detail="model_path 超出允许目录范围")
        if not candidate.exists() or not candidate.is_file():
            raise HTTPException(status_code=404, detail="模型文件不存在")
        if candidate.suffix.lower() not in SUPPORTED_MODEL_SUFFIXES:
            raise HTTPException(status_code=422, detail="模型文件格式不受支持")
        return candidate
