#!/bin/bash
# 运行测试脚本

set -e

echo "=== 运行测试 ==="

# 运行所有测试
pytest tests/ -v --cov=src --cov=aerator_cv --cov-report=term-missing

echo "✓ 测试完成"
