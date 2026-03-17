# API 文档

本目录包含当前极简 HTTP API 的核心接口文档。

## 目录

- [REST API 文档](rest_api.md) - 当前权威接口文档

## 当前推荐入口

当前 HTTP API 主入口统一为：

```bash
python scripts/run_web.py --host 127.0.0.1 --port 8000
```

服务启动后可访问：

- 健康检查：`http://localhost:8000/health`
- Swagger UI：`http://localhost:8000/docs`
- OpenAPI JSON：`http://localhost:8000/openapi.json`

## 当前保留接口

- `POST /api/detections`
- `GET /api/models`
- `POST /api/models/switch`
- `GET /health`

其中 `POST /api/detections` 使用 `multipart/form-data` 提交，`file` 与 `source_path` 二选一；上传文件会先保存到 `uploads/`，执行完成后自动清理；`source_path` 仅允许引用 `videos/` 与 `uploads/`。

## 快速索引

### 主脚本

- `scripts/run_web.py` - 极简 HTTP API 主入口

### 已移除旧入口

以下旧入口已不再保留于仓库：

- 历史兼容运行脚本
- 历史训练入口
- YAML 兼容校验壳

**最后更新**: 2026-03-16
