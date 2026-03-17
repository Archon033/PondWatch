import unittest

from src.di_container import DIContainer
from src.services.detection_execution_service import DetectionExecutionService
from src.services.detection_input_service import DetectionInputService
from src.services.health_check_service import HealthCheckService
from src.services.model_registry_service import ModelRegistryService


class TestDIContainer(unittest.TestCase):
    """依赖注入容器测试"""

    def setUp(self):
        self.container = DIContainer()

    def test_get_detection_execution_service(self):
        """测试获取检测执行服务"""
        service = self.container.get_detection_execution_service()
        self.assertIsInstance(service, DetectionExecutionService)

    def test_singleton_detection_execution_service(self):
        """测试检测执行服务单例"""
        service1 = self.container.get_detection_execution_service()
        service2 = self.container.get_detection_execution_service()
        self.assertIs(service1, service2)

    def test_get_model_registry_service(self):
        """测试获取模型注册服务"""
        service = self.container.get_model_registry_service()
        self.assertIsInstance(service, ModelRegistryService)

    def test_singleton_model_registry_service(self):
        """测试模型注册服务单例"""
        service1 = self.container.get_model_registry_service()
        service2 = self.container.get_model_registry_service()
        self.assertIs(service1, service2)

    def test_get_detection_input_service(self):
        """测试获取检测输入服务"""
        service = self.container.get_detection_input_service()
        self.assertIsInstance(service, DetectionInputService)

    def test_singleton_detection_input_service(self):
        """测试检测输入服务单例"""
        service1 = self.container.get_detection_input_service()
        service2 = self.container.get_detection_input_service()
        self.assertIs(service1, service2)

    def test_get_health_check_service(self):
        """测试获取健康检查服务"""
        service = self.container.get_health_check_service()
        self.assertIsInstance(service, HealthCheckService)

    def test_singleton_health_check_service(self):
        """测试健康检查服务单例"""
        service1 = self.container.get_health_check_service()
        service2 = self.container.get_health_check_service()
        self.assertIs(service1, service2)


if __name__ == "__main__":
    unittest.main()
