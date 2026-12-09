# 增氧机状态检测 API

基于 **RF-KLT + EWMA + SVM** 的增氧机状态识别项目。

中文 | [English](README.md)

## 论文来源

本项目是该论文方法的工程实现（方法论来自原论文，代码为在本仓库下的独立实现与大幅改造）：

- **Real time expert system for anomaly detection of aerators based on computer vision technology and existing surveillance cameras**
- Yeqi Liu, Yingyi Chen, Huihui Yu, Xiaomin Fang, Chuanyang Gong (2018)
- arXiv:1810.04108 — <https://arxiv.org/abs/1810.04108>

论文方法与本仓库模块的对应关系：

| 论文中的模块 | 本仓库实现 |
| --- | --- |
| 目标区域检测（region proposal 思路） | `aerator_cv/corner_distribution.py`、`corner_quality.py` |
| RF-KLT 运动特征提取（固定参考帧 + KLT 光流） | `aerator_cv/rf_klt.py` |
| 时序特征构建 | `aerator_cv/ewma.py` → `build_2d_features()` |
| 判决与鲁棒性处理 | `aerator_cv/adaptive_threshold.py`、`background_suppression.py` |


当前仓库已经收口为 **核心算法 + 极简 HTTP API** 的最终交付形态，主入口为 `scripts/run_web.py`。

## 当前保留范围

- 极简 HTTP API
- 核心检测执行链
- 必要的算法模块
- 回归测试与 benchmark 测试骨架
- 当前有效文档

当前保留端点：

- `POST /api/detections`
- `GET /api/models`
- `POST /api/models/switch`
- `GET /health`

在线文档：

- Swagger UI：`/docs`
- OpenAPI：`/openapi.json`

## 项目结构

```text
aerator-anomaly-cv/
├─ README.md
├─ PROGRESS.md
├─ requirements.txt
├─ Dockerfile
├─ docker-compose.yml
├─ aerator_cv/                     # 当前保留的核心算法模块
├─ docs/
│  ├─ api/
│  ├─ guides/
│  ├─ reports/
│  └─ setup/
├─ models/                         # 本地模型目录（默认不提交仓库）
├─ videos/                         # 本地示例视频目录（默认不提交仓库）
├─ uploads/                        # 上传临时目录
├─ logs/                           # 日志目录
├─ scripts/
│  └─ run_web.py                   # API 启动入口
├─ src/
│  ├─ app.py
│  ├─ di_container.py
│  ├─ controllers/
│  └─ services/
└─ tests/
```

## 运行要求

- Python 3.9+
- 建议使用虚拟环境

安装依赖：

```bash
pip install -r requirements.txt
```

## 本地目录约定

运行前请自行准备本地运行数据：

- `models/`：模型文件目录
- `videos/`：本地示例或待检测视频目录
- `uploads/`：接口上传临时目录
- `logs/`：日志目录

默认模型目录为 `models/`。

如果需要自定义模型目录，可通过环境变量配置：

```bash
AERATOR_MODELS_DIR=models
```

## 启动方式

### 直接启动

```bash
python scripts/run_web.py --host 127.0.0.1 --port 8000
```

启动后可访问：

- 健康检查：`http://127.0.0.1:8000/health`
- Swagger UI：`http://127.0.0.1:8000/docs`
- OpenAPI JSON：`http://127.0.0.1:8000/openapi.json`

### Docker Compose

```bash
docker compose up --build
```

`docker-compose.yml` 当前只保留最小 API 运行所需服务，并挂载：

- `./logs:/app/logs`
- `./videos:/app/videos`
- `./models:/app/models`
- `./uploads:/app/uploads`

> 启动前请先在本地准备模型文件与测试视频。

## API 概览

### 1. 健康检查

```http
GET /health
```

返回 API 存活状态、模型目录状态、默认模型状态。

### 2. 查询可用模型

```http
GET /api/models
```

返回当前模型目录中的可用模型列表。

### 3. 切换模型

```http
POST /api/models/switch
Content-Type: application/json
```

请求体示例：

```json
{
  "path": "models/trained_Paddle_wheel_model.joblib"
}
```

当前接口只校验目标模型路径是否合法，并返回“需要重启服务以加载新模型”的提示。

### 4. 执行同步检测

```http
POST /api/detections
Content-Type: multipart/form-data
```

表单字段：

- `file`：上传视频文件
- `source_path`：本地视频路径
- `model_path`：可选模型路径
- `fps_hint`：可选 FPS 提示，默认 `25.0`

约束：

- `file` 与 `source_path` 必须且只能提供一个
- 上传文件会先保存到 `uploads/`，执行完成后自动清理
- `source_path` 仅允许引用 `videos/` 与 `uploads/` 下的文件
- `model_path` 限定在 `models/` 或 `AERATOR_MODELS_DIR` 指向目录内

#### 示例：使用本地视频路径

```bash
curl -X POST http://127.0.0.1:8000/api/detections \
  -F "source_path=videos/Paddle_wheel_aerators_52s.mp4"
```

#### 示例：上传文件检测

```bash
curl -X POST http://127.0.0.1:8000/api/detections \
  -F "file=@videos/Paddle_wheel_aerators_52s.mp4"
```

## 测试

### 主链回归

当前核心回归集合：

```bash
pytest \
  tests/test_api_controller.py \
  tests/test_api_errors.py \
  tests/test_detection_execution_service.py \
  tests/test_health_check.py \
  tests/unit/test_dependency_injection.py \
  tests/unit/test_detection_input_service.py \
  tests/unit/test_model_registry_service.py \
  tests/unit/test_health_check_service.py
```

当前结果：`66 passed`

### Benchmark 测试

benchmark 测试依赖可选插件 `pytest-benchmark`。

安装：

```bash
pip install pytest-benchmark
```

运行：

```bash
pytest tests/benchmarks/test_performance.py tests/benchmarks/test_load.py
```

如果未安装该插件，相关 benchmark 测试会被自动跳过，不影响主链回归。

## 当前保留的主链模块

### 入口层

- `scripts/run_web.py`
- `src/app.py`
- `src/di_container.py`
- `src/controllers/api_controller.py`

### 服务层

- `src/services/detection_execution_service.py`
- `src/services/detection_input_service.py`
- `src/services/model_registry_service.py`
- `src/services/health_check_service.py`

### 核心算法模块

当前保留的 `aerator_cv/` 主链模块主要包括：

- `cli_utils.py`
- `config.py`
- `ewma.py`
- `gpu_acceleration.py`
- `logger.py`
- `model_io.py`
- `rf_klt.py`
- `adaptive_threshold.py`
- `background_suppression.py`
- `corner_distribution.py`
- `corner_quality.py`
- `splash_pattern.py`

## 仓库交付说明

当前 GitHub 交付默认只保留：

- 源代码
- 测试代码
- 文档
- README / PROGRESS / Docker 相关配置

默认**不提交**以下运行产物或大文件目录内容：

- `models/`
- `videos/`
- `uploads/`
- `logs/`
- `backups/`

这意味着：

- 仓库可以直接作为最终代码归档与二次开发基础
- 但在本地运行检测前，仍需自行提供模型文件和测试视频

## 文档索引

- [快速开始](docs/guides/QUICK_START.md)
- [Web API 使用指南](docs/guides/WEB_API_GUIDE.md)
- [REST API 文档](docs/api/rest_api.md)
- [API 文档目录](docs/api/README.md)
- [安装与运行说明](docs/setup/README.md)
- [开发进度](PROGRESS.md)

## 说明

本仓库已删除历史训练链、旧监控链、旧配置壳、旧前端静态资源以及非主链实验模块。
当前推荐使用方式就是：

1. 准备本地 `models/` 与 `videos/`
2. 运行 `python scripts/run_web.py`
3. 通过 `/api/detections` 调用同步检测

**最后更新**：2026-03-17

## 附：legacy_prototypes（历史原型，不属于工程主线）

- 论文b.py（AeratorExpertSystem）、a.py（PaperExpertSystem）、bubble.py（AeratorMonitor）、bubble.spec
  —— 最早照论文 3.2.3 节（RF-KLT 参考帧 + EWMA 平滑）手写的三个原型，工程版才是 aerator_cv/ 与 src/。
- 样例帧_开启状态.png / 样例帧_另一帧.png —— 增氧机视频截图（2026-01-06 鱼塘，已加入 .gitignore，不进仓库）。
- state_project_snapshot/ —— 另一个并行版本（aerator_state_project）的源码快照，模块划分与主线不同（含 object_region.py / dataset.py / visualize.py），仅作对照留档。

## 许可

MIT，详见 [LICENSE](LICENSE)。
