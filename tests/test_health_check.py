import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from src.services.detection_input_service import DetectionInputService
from src.services.health_check_service import HealthCheckService
from src.services.model_registry_service import DEFAULT_DETECTION_MODEL_NAME, ModelRegistryService


class MockContainer:
    """Mock 依赖注入容器"""

    def __init__(self):
        self.model_registry_service = ModelRegistryService()
        self.health_check_service = HealthCheckService(self.model_registry_service)
        self.detection_input_service = DetectionInputService()

    def get_detection_execution_service(self):
        return None

    def get_model_registry_service(self):
        return self.model_registry_service

    def get_detection_input_service(self):
        return self.detection_input_service

    def get_health_check_service(self):
        return self.health_check_service


def test_health_endpoint_exists():
    """测试 /health 端点存在"""
    from src.controllers.api_controller import create_app

    app = create_app(MockContainer())
    response = TestClient(app).get("/health")
    assert response.status_code == 200


def test_health_check_response_format(tmp_path, monkeypatch):
    """测试健康检查响应格式"""
    from src.controllers.api_controller import create_app

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / DEFAULT_DETECTION_MODEL_NAME).write_text("dummy")
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))

    app = create_app(MockContainer())
    response = TestClient(app).get("/health")
    data = response.json()

    assert data["status"] == "healthy"
    assert isinstance(data["checks"], dict)
    assert data["checks"]["api"]["status"] == "healthy"
    assert data["checks"]["models_dir"]["status"] == "healthy"
    assert data["checks"]["default_model"]["status"] == "healthy"


def test_health_check_reports_missing_models_dir_as_unhealthy(tmp_path, monkeypatch):
    """测试模型目录缺失时 health 返回 unhealthy"""
    from src.controllers.api_controller import create_app

    missing_dir = tmp_path / "missing-models"
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(missing_dir))

    app = create_app(MockContainer())
    response = TestClient(app).get("/health")
    data = response.json()

    assert data["status"] == "unhealthy"
    assert data["checks"]["models_dir"]["status"] == "unhealthy"
    assert data["checks"]["models_dir"]["error"] == "模型目录不存在"


def test_health_check_reports_missing_default_model_as_unhealthy(tmp_path, monkeypatch):
    """测试默认模型缺失时 health 返回 unhealthy"""
    from src.controllers.api_controller import create_app

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    monkeypatch.setenv("AERATOR_MODELS_DIR", str(models_dir))

    app = create_app(MockContainer())
    response = TestClient(app).get("/health")
    data = response.json()

    assert data["status"] == "unhealthy"
    assert data["checks"]["models_dir"]["status"] == "healthy"
    assert data["checks"]["default_model"]["status"] == "unhealthy"
    assert data["checks"]["default_model"]["error"] == "默认模型不存在"
