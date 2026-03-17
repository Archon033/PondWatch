"""统一的日志系统模块"""
from __future__ import annotations

import logging
import re
import sys
import json
from pathlib import Path
from typing import Optional
from datetime import datetime


class JSONFormatter(logging.Formatter):
    """JSON 格式日志输出"""

    def format(self, record):
        log_data = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno
        }

        # 添加额外字段
        if hasattr(record, 'correlation_id'):
            log_data['correlation_id'] = record.correlation_id
        if hasattr(record, 'service'):
            log_data['service'] = record.service
        if hasattr(record, 'operation'):
            log_data['operation'] = record.operation

        return json.dumps(log_data)


class SensitiveInfoFilter(logging.Filter):
    """过滤日志中的敏感信息"""

    def __init__(self):
        super().__init__()
        self.patterns = [
            (re.compile(r'[A-Za-z]:\\[^:\s]+'), '<PATH>'),
            (re.compile(r'/[^\s:]+/[^\s:]+'), '<PATH>'),
            (re.compile(r'password["\']?\s*[:=]\s*["\']?[^\s"\']+', re.I), 'password=<FILTERED>'),
            (re.compile(r'api[_-]?key["\']?\s*[:=]\s*["\']?[^\s"\']+', re.I), 'api_key=<FILTERED>'),
            (re.compile(r'token["\']?\s*[:=]\s*["\']?[^\s"\']+', re.I), 'token=<FILTERED>'),
        ]

    def filter(self, record):
        if isinstance(record.msg, str):
            for pattern, replacement in self.patterns:
                record.msg = pattern.sub(replacement, record.msg)
        return True


def setup_logger(
    name: str = "aerator_cv",
    level: str = "INFO",
    log_file: Optional[str] = None,
    console: bool = True,
    json_format: bool = False
) -> logging.Logger:
    """配置并返回日志记录器

    Args:
        name: 日志记录器名称
        level: 日志级别 (DEBUG/INFO/WARNING/ERROR/CRITICAL)
        log_file: 日志文件路径（可选）
        console: 是否输出到控制台

    Returns:
        配置好的 Logger 对象
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))

    # 避免重复添加 handler
    if logger.handlers:
        return logger

    # 添加敏感信息过滤器
    logger.addFilter(SensitiveInfoFilter())

    # 日志格式
    if json_format:
        formatter = JSONFormatter()
    else:
        formatter = logging.Formatter(
            fmt='[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

    # 线程锁保护 handler 添加
    import threading
    _handler_lock = threading.Lock()

    with _handler_lock:
        # 控制台输出
        if console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(logging.DEBUG)
            console_handler.setFormatter(formatter)
            logger.addHandler(console_handler)

        # 文件输出
        if log_file:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "aerator_cv") -> logging.Logger:
    """获取已配置的日志记录器"""
    return logging.getLogger(name)
