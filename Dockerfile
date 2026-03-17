# 多阶段构建 - Stage 1: 基础镜像
FROM python:3.10-slim as base

# 安装 OpenCV 系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 多阶段构建 - Stage 2: 依赖层
FROM base as dependencies

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 多阶段构建 - Stage 3: 最终镜像
FROM dependencies as final

# 复制应用代码
COPY aerator_cv/ ./aerator_cv/
COPY src/ ./src/
COPY scripts/ ./scripts/

# 创建必要的目录
RUN mkdir -p logs data uploads models

# 设置环境变量
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# 暴露端口
EXPOSE 8000

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health').read()" || exit 1

# 默认命令
CMD ["python", "scripts/run_web.py", "--host", "0.0.0.0", "--port", "8000"]
