from __future__ import annotations

from typing import Dict

from src.services.model_registry_service import DEFAULT_DETECTION_MODEL_NAME, ModelRegistryService


class HealthCheckService:
    """负责极简 API 健康检查构造。"""

    def __init__(self, model_registry_service: ModelRegistryService):
        self._model_registry_service = model_registry_service

    def build_health_status(self) -> Dict[str, Dict[str, Dict[str, str]]]:
        checks = self._build_health_checks()
        all_healthy = all(check.get("status") == "healthy" for check in checks.values())
        return {
            "status": "healthy" if all_healthy else "unhealthy",
            "checks": checks,
        }

    def _build_health_checks(self) -> Dict[str, Dict[str, str]]:
        models_dir = self._model_registry_service.resolve_models_dir()
        default_model_path = (models_dir / DEFAULT_DETECTION_MODEL_NAME).resolve()
        checks: Dict[str, Dict[str, str]] = {
            "api": {"status": "healthy"},
        }

        checks["models_dir"] = {
            "status": "healthy" if models_dir.exists() and models_dir.is_dir() else "unhealthy",
        }
        if checks["models_dir"]["status"] != "healthy":
            checks["models_dir"]["error"] = "模型目录不存在"

        checks["default_model"] = {
            "status": "healthy" if default_model_path.exists() and default_model_path.is_file() else "unhealthy",
        }
        if checks["default_model"]["status"] != "healthy":
            checks["default_model"]["error"] = "默认模型不存在"

        return checks
