#!/bin/bash
# 代码检查脚本

set -e

echo "=== 代码检查 ==="

echo "运行 pylint..."
pylint src/ aerator_cv/ --disable=C0111,R0903,W0212 || true

echo "运行 mypy..."
mypy src/ aerator_cv/ --ignore-missing-imports --no-strict-optional || true

echo "✓ 代码检查完成"
