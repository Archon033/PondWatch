import importlib.util
import os
import tempfile
from unittest.mock import MagicMock

import pytest

from pathlib import Path

from src.services.detection_execution_service import DetectionExecutionResult
from src.services.detection_input_service import DetectionInputService
from src.services.health_check_service import HealthCheckService
from src.services.model_registry_service import DEFAULT_DETECTION_MODEL_NAME, ModelRegistryService


@pytest.fixture
def anyio_backend():
    return "asyncio"


if importlib.util.find_spec("pytest_benchmark") is None:
    @pytest.fixture
    def benchmark():
        pytest.skip("pytest-benchmark 未安装")


@pytest.fixture
def temp_db():
    """内存 SQLite 数据库用于测试"""
    fd, path = tempfile.mkstemp(suffix=".db")
    yield path
    os.close(fd)
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def mock_pg_conn():
    """Mock PostgreSQL 连接"""
    conn = MagicMock()
    cursor = MagicMock()
    conn.cursor.return_value = cursor
    cursor.description = [("id",), ("timestamp",), ("state",), ("confidence",)]
    cursor.fetchall.return_value = []
    return conn


@pytest.fixture
def sample_detection_data():
    """测试用检测数据"""
    return {
        "state": "running",
        "confidence": 0.95,
        "dist": 0.12,
        "ewma": 0.85,
    }


@pytest.fixture
def sample_performance_data():
    """测试用性能数据"""
    return {
        "fps": 30.5,
        "process_time": 0.033,
    }


@pytest.fixture
def sample_alert_data():
    """测试用告警数据"""
    return {
        "alert_type": "state_change",
        "level": "warning",
        "message": "Aerator stopped",
    }


class MockDetectionExecutionService:
    """Mock DetectionExecutionService"""

    def __init__(self):
        self.result = DetectionExecutionResult(
            state="ON",
            confidence=0.97,
            fps=24.5,
            process_time_ms=40.8,
            dist=0.21,
            ewma=0.18,
            frames_processed=12,
        )
        self.side_effect = None
        self.calls = []

    def run_detection(self, source_path: str, model_path: str, fps_hint: float = 25.0):
        self.calls.append(
            {
                "source_path": source_path,
                "model_path": model_path,
                "fps_hint": fps_hint,
            }
        )
        if self.side_effect is not None:
            raise self.side_effect
        return self.result


class MockContainer:
    """Mock DI Container"""

    def __init__(self):
        self.detection_execution_service = MockDetectionExecutionService()
        self.model_registry_service = ModelRegistryService()
        self.detection_input_service = DetectionInputService()
        self.health_check_service = HealthCheckService(self.model_registry_service)

    def get_detection_execution_service(self):
        return self.detection_execution_service

    def get_model_registry_service(self):
        return self.model_registry_service

    def get_detection_input_service(self):
        return self.detection_input_service

    def get_health_check_service(self):
        return self.health_check_service


@pytest.fixture
def mock_container():
    """创建 Mock 容器"""
    return MockContainer()


@pytest.fixture
def client(mock_container):
    """FastAPI 测试客户端"""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from src.controllers.api_controller import create_app

    app = create_app(mock_container)
    return TestClient(app)
