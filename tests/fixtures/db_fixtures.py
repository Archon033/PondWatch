import pytest
import sqlite3
import tempfile
import os
from unittest.mock import Mock, MagicMock
from datetime import datetime


@pytest.fixture
def temp_db():
    """内存 SQLite 数据库用于测试"""
    fd, path = tempfile.mkstemp(suffix='.db')
    yield path
    os.close(fd)
    os.unlink(path)


@pytest.fixture
def mock_pg_conn():
    """Mock PostgreSQL 连接"""
    conn = MagicMock()
    cursor = MagicMock()
    conn.cursor.return_value = cursor
    cursor.description = [('id',), ('timestamp',), ('state',), ('confidence',)]
    cursor.fetchall.return_value = []
    return conn


@pytest.fixture
def sample_detection_data():
    """测试用检测数据"""
    return {
        'state': 'running',
        'confidence': 0.95,
        'dist': 0.12,
        'ewma': 0.85
    }


@pytest.fixture
def sample_performance_data():
    """测试用性能数据"""
    return {
        'fps': 30.5,
        'process_time': 0.033
    }


@pytest.fixture
def sample_alert_data():
    """测试用告警数据"""
    return {
        'alert_type': 'state_change',
        'level': 'warning',
        'message': 'Aerator stopped'
    }
