from pathlib import Path

import pytest
from fastapi import HTTPException

from src.services import model_registry_service as model_registry_module
from src.services.model_registry_service import (
    DEFAULT_DETECTION_MODEL_NAME,
    ModelRegistryService,
)


@pytest.fixture
def model_registry_service():
    return ModelRegistryService()


def test_module_constants_resolve_project_root():
    project_root = Path(__file__).resolve().parents[2]

    assert model_registry_module.PROJECT_ROOT == project_root
    assert model_registry_module.DEFAULT_MODELS_DIR == project_root / "models"


def test_resolve_models_dir_supports_relative_environment_path(model_registry_service, monkeypatch):
    monkeypatch.setenv("AERATOR_MODELS_DIR", "models")

    assert model_registry_service.resolve_models_dir() == (model_registry_module.PROJECT_ROOT / "models").resolve()


def test_list_available_models_filters_and_sorts_supported_files(model_registry_service, tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "b_model.joblib").write_text("dummy")
    (models_dir / "a_model.pkl").write_text("dummy")
    (models_dir / "ignored.txt").write_text("dummy")
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))

    result = model_registry_service.list_available_models()

    assert result == [
        {"name": "a_model.pkl", "path": str((models_dir / 'a_model.pkl').resolve())},
        {"name": "b_model.joblib", "path": str((models_dir / 'b_model.joblib').resolve())},
    ]


def test_resolve_detection_model_path_supports_default_and_relative_paths(model_registry_service, tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    default_model = models_dir / DEFAULT_DETECTION_MODEL_NAME
    relative_model = models_dir / "custom.joblib"
    default_model.write_text("dummy")
    relative_model.write_text("dummy")
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))

    assert model_registry_service.resolve_detection_model_path(None) == default_model.resolve()
    assert model_registry_service.resolve_detection_model_path("custom.joblib") == relative_model.resolve()


def test_resolve_detection_model_path_rejects_blank_path(model_registry_service, tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))

    with pytest.raises(HTTPException) as exc_info:
        model_registry_service.resolve_detection_model_path("   ")

    assert exc_info.value.status_code == 422
    assert exc_info.value.detail == "model_path 不能为空"


@pytest.mark.parametrize(
    ("candidate", "status_code", "detail"),
    [
        (lambda tmp_path, models_dir: tmp_path / "external.joblib", 403, "model_path 超出允许目录范围"),
        (lambda _tmp_path, models_dir: models_dir / "missing.joblib", 404, "模型文件不存在"),
        (lambda _tmp_path, models_dir: models_dir / "bad.txt", 422, "模型文件格式不受支持"),
    ],
)
def test_resolve_detection_model_path_rejects_invalid_candidates(
    model_registry_service,
    tmp_path,
    monkeypatch,
    candidate,
    status_code,
    detail,
):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    target = candidate(tmp_path, models_dir)
    if target.parent == models_dir and target.suffix == ".txt":
        target.write_text("dummy")
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))

    with pytest.raises(HTTPException) as exc_info:
        model_registry_service.resolve_detection_model_path(str(target))

    assert exc_info.value.status_code == status_code
    assert exc_info.value.detail == detail
