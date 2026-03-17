# Web API 使用指南

本指南统一对应当前极简 HTTP API 主入口 `scripts/run_web.py`。

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 启动 API 服务

```bash
python scripts/run_web.py --host 127.0.0.1 --port 8000
```

### 3. 访问服务

- 健康检查：`http://localhost:8000/health`
- Swagger UI：`http://localhost:8000/docs`
- OpenAPI JSON：`http://localhost:8000/openapi.json`

## API 接口

### 执行一次同步检测

```text
POST /api/detections
```

请求格式为 `multipart/form-data`。

约束：

- `file` 与 `source_path` 必须且只能提供一个
- 上传文件会先保存到 `uploads/`，执行完成后自动清理
- `source_path` 仅允许引用 `videos/` 与 `uploads/` 下的现有文件
- 可选 `model_path`；默认模型路径为 `models/trained_Paddle_wheel_model.joblib`

示例：

```bash
curl -X POST http://localhost:8000/api/detections \
  -F "file=@videos/Paddle_wheel_aerators_52s.mp4"
```

或：

```bash
curl -X POST http://localhost:8000/api/detections \
  -F "source_path=videos/Paddle_wheel_aerators_52s.mp4"
```

### 列出模型

```text
GET /api/models
```

默认模型目录为 `models/`，也可通过环境变量 `AERATOR_MODELS_DIR` 覆盖。

### 切换模型

```text
POST /api/models/switch
```

### 健康检查

```text
GET /health
```

该端点用于检查 API 存活、模型目录状态以及默认模型状态，不返回服务器内部绝对路径。

## 输入与目录说明

- `models/`：模型文件
- `videos/`：本地测试视频
- `uploads/`：上传文件临时目录
- `logs/`：运行日志

## 已移除接口

以下接口不再属于当前极简 API：

- `GET /api/status`
- `GET /api/config`
- `PUT /api/config`
- `GET /api/history`
- `GET /api/alerts`
- `GET /api/video/stream`
- `GET /metrics`
- `GET /`

## 参考文档

- [REST API 文档](../api/rest_api.md)
- [快速开始](./QUICK_START.md)
- [README](../../README.md)

**最后更新**: 2026-03-16
