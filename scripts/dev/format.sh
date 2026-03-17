#!/bin/bash
# 代码格式化脚本

set -e

echo "=== 代码格式化 ==="

echo "运行 isort..."
isort src/ aerator_cv/ scripts/ tests/ --profile=black

echo "运行 black..."
black src/ aerator_cv/ scripts/ tests/ --line-length=88

echo "✓ 代码格式化完成"
