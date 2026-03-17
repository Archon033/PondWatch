import pytest

from src.services.health_check_service import HealthCheckService
from src.services.model_registry_service import DEFAULT_DETECTION_MODEL_NAME, ModelRegistryService


@pytest.fixture
def health_check_service():
    return HealthCheckService(ModelRegistryService())


def test_build_health_status_reports_healthy_when_models_ready(health_check_service, tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / DEFAULT_DETECTION_MODEL_NAME).write_text("dummy")
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))

    result = health_check_service.build_health_status()

    assert result["status"] == "healthy"
    assert result["checks"]["api"]["status"] == "healthy"
    assert result["checks"]["models_dir"]["status"] == "healthy"
    assert result["checks"]["default_model"]["status"] == "healthy"


def test_build_health_status_reports_missing_models_dir_as_unhealthy(health_check_service, tmp_path, monkeypatch):
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(tmp_path / "missing-models"))

    result = health_check_service.build_health_status()

    assert result["status"] == "unhealthy"
    assert result["checks"]["models_dir"]["status"] == "unhealthy"
    assert result["checks"]["models_dir"]["error"] == "模型目录不存在"


def test_build_health_status_reports_missing_default_model_as_unhealthy(health_check_service, tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))

    result = health_check_service.build_health_status()

    assert result["status"] == "unhealthy"
    assert result["checks"]["models_dir"]["status"] == "healthy"
    assert result["checks"]["default_model"]["status"] == "unhealthy"
    assert result["checks"]["default_model"]["error"] == "默认模型不存在"
