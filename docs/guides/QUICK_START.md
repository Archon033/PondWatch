# 增氧机状态检测系统 - 快速开始

## 5 分钟快速上手

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备模型

默认模型建议放在 `models/` 目录，例如：

- `models/trained_Paddle_wheel_model.joblib`

也可通过环境变量覆盖模型目录：

```bash
export AERATOR_MODELS_DIR=models
```

### 3. 启动 HTTP API 服务

```bash
python scripts/run_web.py --host 127.0.0.1 --port 8000
```

### 4. 验证服务

```bash
curl http://localhost:8000/health
curl http://localhost:8000/api/models
```

### 5. 查看在线文档

打开浏览器访问：

- `http://localhost:8000/docs`
- `http://localhost:8000/openapi.json`

### 6. 调用单次检测接口

`POST /api/detections` 使用 `multipart/form-data` 提交：

- `file` 与 `source_path` 二选一
- 上传文件会先保存到 `uploads/`，执行完成后自动清理
- `source_path` 仅允许使用 `videos/` 与 `uploads/` 下的文件

示例：

```bash
curl -X POST http://localhost:8000/api/detections \
  -F "source_path=videos/Paddle_wheel_aerators_52s.mp4"
```

或上传文件：

```bash
curl -X POST http://localhost:8000/api/detections \
  -F "file=@videos/Paddle_wheel_aerators_52s.mp4"
```

---

## 当前保留端点

- `POST /api/detections`
- `GET /api/models`
- `POST /api/models/switch`
- `GET /health`

---

## 常见目录

- `models/`：模型文件目录
- `videos/`：本地测试视频目录
- `uploads/`：上传文件临时目录
- `logs/`：日志目录

---

## 快捷检查项

- 服务入口：`scripts/run_web.py`
- 健康检查：`/health`
- Swagger UI：`/docs`
- 默认模型路径：`models/trained_Paddle_wheel_model.joblib`

---

## 说明

当前仓库仅保留极简 API 主链；旧入口脚本、训练入口以及历史部署/优化扩展文档已物理删除。

- [Web API 使用指南](./WEB_API_GUIDE.md)
- [REST API 文档](../api/rest_api.md)
- [README](../../README.md)

**最后更新**: 2026-03-16
