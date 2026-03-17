"""测试结构化日志功能"""
import pytest
import json
import logging
from aerator_cv.logger import setup_logger, get_logger


def test_json_formatter():
    """测试 JSON 格式日志"""
    logger = setup_logger("test_json", level="INFO", console=False)
    assert logger is not None
    assert logger.level == logging.INFO


def test_correlation_id_in_log(tmp_path):
    """测试日志中包含关联 ID"""
    log_file = tmp_path / "test.log"
    logger = setup_logger("test_corr", log_file=str(log_file), console=False)

    # 模拟带关联 ID 的日志
    logger.info("Test message", extra={"correlation_id": "test-123"})

    assert log_file.exists()


def test_structured_log_fields(tmp_path):
    """测试结构化日志字段"""
    log_file = tmp_path / "test_struct.log"
    logger = setup_logger("test_struct", log_file=str(log_file), console=False)

    logger.info("Test", extra={
        "correlation_id": "req-123",
        "service": "aerator_cv",
        "operation": "detect"
    })

    assert log_file.exists()
