# Aerator State Detection API

> Recognising whether a paddle-wheel aerator is running, from the surveillance footage a fish farm already has. Classic computer vision: **RF-KLT + EWMA + SVM** — no deep learning, no new hardware.

English | [中文](README.zh-CN.md)

## Paper

This repository is an engineering implementation of the method proposed in:

- **Real time expert system for anomaly detection of aerators based on computer vision technology and existing surveillance cameras**
- Yeqi Liu, Yingyi Chen, Huihui Yu, Xiaomin Fang, Chuanyang Gong (2018)
- arXiv:1810.04108 — <https://arxiv.org/abs/1810.04108>

The method comes from the paper; the code here is an independent implementation, substantially reworked for this repository.

| Module in the paper | Implementation in this repo |
| --- | --- |
| Target region proposal | `aerator_cv/corner_distribution.py`, `corner_quality.py` |
| RF-KLT motion features (fixed reference frame + KLT tracking) | `aerator_cv/rf_klt.py` |
| Temporal feature construction | `aerator_cv/ewma.py` → `build_2d_features()` |
| Decision and robustness handling | `aerator_cv/adaptive_threshold.py`, `background_suppression.py` |

## What this repo is

The repository has been reduced to its final delivery shape: **core algorithm + a minimal HTTP API**. The entry point is `scripts/run_web.py`.

Kept:

- the minimal HTTP API
- the core detection pipeline
- the algorithm modules that pipeline needs
- regression and benchmark test scaffolding
- current documentation

Endpoints:

- `POST /api/detections`
- `GET /api/models`
- `POST /api/models/switch`
- `GET /health`

Interactive docs: Swagger UI at `/docs`, OpenAPI JSON at `/openapi.json`.

## Repository layout

```text
aerator-anomaly-cv/
├─ README.md / README.zh-CN.md
├─ PROGRESS.md
├─ requirements.txt
├─ Dockerfile
├─ docker-compose.yml
├─ aerator_cv/                     # core algorithm modules
├─ legacy_prototypes/              # early paper-following prototypes (not on the main path)
├─ docs/
│  ├─ api/
│  ├─ guides/
│  ├─ reports/
│  └─ setup/
├─ models/                         # local model directory (not committed)
├─ videos/                         # local sample videos (not committed)
├─ uploads/                        # upload temp directory
├─ logs/                           # log directory
├─ scripts/
│  └─ run_web.py                   # API entry point
├─ src/
│  ├─ app.py
│  ├─ di_container.py
│  ├─ controllers/
│  └─ services/
└─ tests/
```

## Requirements

- Python 3.9+
- a virtual environment is recommended

```bash
pip install -r requirements.txt
```

## Local directories

Prepare your own runtime data before starting:

- `models/` — model files
- `videos/` — sample or pending videos
- `uploads/` — temp storage for uploads
- `logs/` — log output

The default model directory is `models/`. To override it:

```bash
AERATOR_MODELS_DIR=models
```

## Running

### Direct

```bash
python scripts/run_web.py --host 127.0.0.1 --port 8000
```

Then open:

- health check — `http://127.0.0.1:8000/health`
- Swagger UI — `http://127.0.0.1:8000/docs`
- OpenAPI JSON — `http://127.0.0.1:8000/openapi.json`

### Docker Compose

```bash
docker compose up --build
```

`docker-compose.yml` keeps only what the API needs and mounts `./logs`, `./videos`, `./models` and `./uploads` into the container.

> Provide model files and a test video locally before starting.

## API

### Health check

```http
GET /health
```

Returns liveness, model directory status and default model status.

### List models

```http
GET /api/models
```

Lists the models available in the model directory.

### Switch model

```http
POST /api/models/switch
Content-Type: application/json
```

```json
{
  "path": "models/trained_Paddle_wheel_model.joblib"
}
```

The endpoint validates the path and reports that the service must be restarted to load the new model.

### Run detection (synchronous)

```http
POST /api/detections
Content-Type: multipart/form-data
```

Form fields:

- `file` — uploaded video
- `source_path` — path to a local video
- `model_path` — optional model path
- `fps_hint` — optional FPS hint, default `25.0`

Constraints:

- exactly one of `file` and `source_path` must be given
- uploads are stored in `uploads/` and removed after the run
- `source_path` may only reference files under `videos/` or `uploads/`
- `model_path` is restricted to `models/` or the directory in `AERATOR_MODELS_DIR`

Examples:

```bash
curl -X POST http://127.0.0.1:8000/api/detections \
  -F "source_path=videos/Paddle_wheel_aerators_52s.mp4"

curl -X POST http://127.0.0.1:8000/api/detections \
  -F "file=@videos/Paddle_wheel_aerators_52s.mp4"
```

## Tests

Core regression set:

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

Current result: `66 passed`.

Benchmarks need the optional `pytest-benchmark` plugin:

```bash
pip install pytest-benchmark
pytest tests/benchmarks/test_performance.py tests/benchmarks/test_load.py
```

Without the plugin the benchmark tests are skipped and the main suite is unaffected.

## Main pipeline modules

Entry layer: `scripts/run_web.py`, `src/app.py`, `src/di_container.py`, `src/controllers/api_controller.py`.

Service layer: `detection_execution_service.py`, `detection_input_service.py`, `model_registry_service.py`, `health_check_service.py`.

Algorithm layer (`aerator_cv/`): `rf_klt.py`, `ewma.py`, `adaptive_threshold.py`, `background_suppression.py`, `corner_distribution.py`, `corner_quality.py`, `splash_pattern.py`, `gpu_acceleration.py`, `model_io.py`, `config.py`, `cli_utils.py`, `logger.py`.

## What ships in the repo

Committed: source, tests, docs, README / PROGRESS / Docker configuration.

Not committed: `models/`, `videos/`, `uploads/`, `logs/`, `backups/`, and the large sample frames under `legacy_prototypes/`.

So the repository can be archived and built upon as-is, but you must supply model files and a test video to actually run detection.

## Documentation

- [Quick start](docs/guides/QUICK_START.md)
- [Web API guide](docs/guides/WEB_API_GUIDE.md)
- [REST API reference](docs/api/rest_api.md)
- [API documentation index](docs/api/README.md)
- [Setup notes](docs/setup/README.md)
- [Development progress](PROGRESS.md)

## Legacy prototypes

`legacy_prototypes/` holds the earliest, hand-written attempts at the paper before the engineering version existed: `论文b.py` (`AeratorExpertSystem`, annotated with section 3.2.3 RF-KLT / EWMA parameters), `a.py` (`PaperExpertSystem`), `bubble.py` (`AeratorMonitor`), plus `state_project_snapshot/` — a parallel implementation with a different module split (`object_region.py`, `dataset.py`, `visualize.py`). None of it is on the main path; it is kept for reference only.

## License

MIT — see [LICENSE](LICENSE).
