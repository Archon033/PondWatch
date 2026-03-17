# REST API 文档

本文档是当前项目的权威接口文档，统一对应极简 HTTP API 主入口 `scripts/run_web.py`。

## 概述

- Base URL：`http://localhost:8000`
- 启动入口：`python scripts/run_web.py --host 127.0.0.1 --port 8000`
- API 文档：`/docs`
- 健康检查：`/health`

---

## 端点列表

### 1. POST /api/detections

同步执行一次单视频检测。

**请求格式**：`multipart/form-data`

**表单字段**：

- `file`：上传的视频文件，可选
- `source_path`：服务器本地视频路径，可选，仅允许位于 `videos/` 或 `uploads/`
- `model_path`：可选模型路径；未提供时默认使用 `models/trained_Paddle_wheel_model.joblib`
- `fps_hint`：可选 FPS 提示值，默认 `25.0`

**约束**：

- `file` 与 `source_path` 必须且只能提供一个
- 上传文件会先保存到 `uploads/` 后再执行检测，执行完成后自动清理
- `source_path` 仅允许引用 `videos/` 与 `uploads/` 目录中的现有文件
- `model_path` 必须位于 `AERATOR_MODELS_DIR` 或默认 `models/` 目录内
- 当前支持的视频扩展名：`.mp4`、`.avi`、`.mov`、`.mkv`、`.m4v`、`.wmv`

**请求示例 1：上传文件**

```bash
curl -X POST http://localhost:8000/api/detections \
  -F "file=@videos/Paddle_wheel_aerators_52s.mp4"
```

**请求示例 2：使用 source_path**

```bash
curl -X POST http://localhost:8000/api/detections \
  -F "source_path=videos/Paddle_wheel_aerators_52s.mp4"
```

**成功响应示例**：

```json
{
  "success": true,
  "input": {
    "type": "path",
    "filename": "Paddle_wheel_aerators_52s.mp4"
  },
  "model": {
    "path": "E:/pyproject/aerator_state_project/models/trained_Paddle_wheel_model.joblib"
  },
  "result": {
    "state": "ON",
    "confidence": 0.94,
    "fps": 18.2,
    "process_time_ms": 320.5,
    "dist": 1.23,
    "ewma": 0.87,
    "frames_processed": 120
  }
}
```

**常见错误场景**：

- `422`：`file` 与 `source_path` 未按要求提供
- `403`：`source_path` 或 `model_path` 越界
- `404`：视频文件或模型文件不存在
- `422`：检测执行失败
- `500`：未预期异常，返回脱敏错误信息

---

### 2. GET /api/models

列出可用模型文件。

模型目录解析顺序：

1. 环境变量 `AERATOR_MODELS_DIR`
2. 默认目录 `models/`

**响应示例**：

```json
[
  {
    "name": "trained_Paddle_wheel_model.joblib",
    "path": "E:/pyproject/aerator_state_project/models/trained_Paddle_wheel_model.joblib"
  }
]
```

---

### 3. POST /api/models/switch

切换模型文件路径。

**请求体**：

```json
{
  "path": "models/trained_Paddle_wheel_model.joblib"
}
```

**响应示例**：

```json
{
  "success": true,
  "message": "需要重启服务以加载新模型"
}
```

**错误响应**：

```json
{
  "detail": "模型文件不存在"
}
```

---

### 4. GET /health

返回服务轻量健康状态。

**检查项**：

- `api`：应用存活
- `models_dir`：模型目录是否存在
- `default_model`：默认模型文件是否存在

**响应示例**：

```json
{
  "status": "healthy",
  "checks": {
    "api": {"status": "healthy"},
    "models_dir": {"status": "healthy"},
    "default_model": {"status": "healthy"}
  }
}
```

---

## 已移除端点

以下端点不再属于当前极简 API，对外应返回 `404`：

- `GET /api/status`
- `GET /api/config`
- `PUT /api/config`
- `GET /api/history`
- `GET /api/alerts`
- `GET /api/video/stream`
- `GET /metrics`
- `GET /`

---

## 错误码

| 状态码 | 说明 |
|--------|------|
| 200 | 成功 |
| 403 | 路径越界 |
| 404 | 资源不存在 |
| 422 | 请求参数验证失败或检测执行失败 |
| 500 | 服务器内部错误 |

---

## OpenAPI

- Swagger UI：`http://localhost:8000/docs`
- ReDoc：`http://localhost:8000/redoc`
- OpenAPI JSON：`http://localhost:8000/openapi.json`

**最后更新**: 2026-03-16
