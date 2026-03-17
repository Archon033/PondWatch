"""极简 API 依赖注入容器。"""

from typing import Optional

from src.services.detection_execution_service import DetectionExecutionService
from src.services.detection_input_service import DetectionInputService
from src.services.health_check_service import HealthCheckService
from src.services.model_registry_service import ModelRegistryService


class DIContainer:
    """仅提供极简 API 所需依赖。"""

    def __init__(self):
        self._detection_execution_service: Optional[DetectionExecutionService] = None
        self._model_registry_service: Optional[ModelRegistryService] = None
        self._detection_input_service: Optional[DetectionInputService] = None
        self._health_check_service: Optional[HealthCheckService] = None

    def get_detection_execution_service(self) -> DetectionExecutionService:
        """获取检测执行服务单例。"""

        if self._detection_execution_service is None:
            self._detection_execution_service = DetectionExecutionService()
        return self._detection_execution_service

    def get_model_registry_service(self) -> ModelRegistryService:
        """获取模型注册服务单例。"""

        if self._model_registry_service is None:
            self._model_registry_service = ModelRegistryService()
        return self._model_registry_service

    def get_detection_input_service(self) -> DetectionInputService:
        """获取检测输入服务单例。"""

        if self._detection_input_service is None:
            self._detection_input_service = DetectionInputService()
        return self._detection_input_service

    def get_health_check_service(self) -> HealthCheckService:
        """获取健康检查服务单例。"""

        if self._health_check_service is None:
            self._health_check_service = HealthCheckService(self.get_model_registry_service())
        return self._health_check_service
