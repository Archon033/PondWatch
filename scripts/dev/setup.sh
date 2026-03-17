#!/bin/bash
# 开发环境设置脚本

set -e

echo "=== 增氧机监控系统 - 开发环境设置 ==="

# 检查 Python 版本
python --version

# 安装依赖
echo "安装依赖..."
pip install -r requirements.txt

# 安装开发依赖
echo "安装开发依赖..."
pip install black isort mypy pylint pre-commit pytest pytest-cov

# 安装 pre-commit hooks
echo "安装 pre-commit hooks..."
pre-commit install

echo "✓ 开发环境设置完成"
