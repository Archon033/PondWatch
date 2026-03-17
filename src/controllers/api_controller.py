from typing import List, Optional
import logging

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from src.services.detection_execution_service import DetectionExecutionError, DetectionExecutionService
from src.services.detection_input_service import DetectionInputService
from src.services.health_check_service import HealthCheckService
from src.services.model_registry_service import ModelRegistryService

logger = logging.getLogger(__name__)


class ModelInfo(BaseModel):
    """模型信息"""

    name: str
    path: str


class ModelSwitchRequest(BaseModel):
    """模型切换请求"""

    path: str = Field(..., min_length=1, description="模型文件路径")


class SuccessResponse(BaseModel):
    """通用成功响应"""

    success: bool
    message: Optional[str] = None


class DetectionInputPayload(BaseModel):
    """检测输入信息"""

    type: str
    filename: str


class DetectionModelPayload(BaseModel):
    """检测模型信息"""

    path: str


class DetectionResultPayload(BaseModel):
    """检测结果"""

    state: str
    confidence: float
    fps: float
    process_time_ms: float
    dist: float
    ewma: float
    frames_processed: int


class DetectionResponse(BaseModel):
    """同步检测响应"""

    success: bool
    input: DetectionInputPayload
    model: DetectionModelPayload
    result: DetectionResultPayload


def create_app(container):
    """创建极简 FastAPI 应用并注入依赖。"""

    app = FastAPI(
        title="增氧机状态检测 API",
        description="基于 RF-KLT 算法的增氧机状态同步检测接口",
        version="1.0.0",
    )

    def get_detection_execution_service() -> DetectionExecutionService:
        return container.get_detection_execution_service()

    def get_model_registry_service() -> ModelRegistryService:
        return container.get_model_registry_service()

    def get_detection_input_service() -> DetectionInputService:
        return container.get_detection_input_service()

    def get_health_check_service() -> HealthCheckService:
        return container.get_health_check_service()

    @app.get("/api/models", response_model=List[ModelInfo], tags=["模型"])
    def list_models(model_registry_service: ModelRegistryService = Depends(get_model_registry_service)):
        """列出所有可用模型。"""

        return model_registry_service.list_available_models()

    @app.post("/api/detections", response_model=DetectionResponse, tags=["检测"])
    async def run_detection(
        file: Optional[UploadFile] = File(None, description="上传的视频文件"),
        source_path: Optional[str] = Form(None, description="本地视频路径，仅允许 videos/ 与 uploads/"),
        model_path: Optional[str] = Form(None, description="可选模型路径"),
        fps_hint: float = Form(25.0, gt=0, description="FPS 提示值"),
        detection_service: DetectionExecutionService = Depends(get_detection_execution_service),
        model_registry_service: ModelRegistryService = Depends(get_model_registry_service),
        detection_input_service: DetectionInputService = Depends(get_detection_input_service),
    ):
        """同步执行一次视频检测。"""

        has_file = file is not None
        has_source_path = source_path is not None and source_path.strip() != ""
        if has_file == has_source_path:
            raise HTTPException(status_code=422, detail="file 与 source_path 必须且只能提供一个")

        resolved_model_path = model_registry_service.resolve_detection_model_path(model_path)
        prepared_input = None

        try:
            if has_file:
                assert file is not None
                prepared_input = await run_in_threadpool(detection_input_service.prepare_upload_input, file)
            else:
                prepared_input = detection_input_service.prepare_source_path_input(source_path or "")

            result = await run_in_threadpool(
                detection_service.run_detection,
                source_path=str(prepared_input.source_path),
                model_path=str(resolved_model_path),
                fps_hint=float(fps_hint),
            )
        except HTTPException:
            raise
        except DetectionExecutionError as exc:
            raise HTTPException(status_code=422, detail="视频检测执行失败") from exc
        except Exception as exc:
            logger.exception("视频检测执行出现未预期异常")
            raise HTTPException(status_code=500, detail="视频检测执行失败") from exc
        finally:
            if has_file and file is not None:
                await file.close()
            if prepared_input is not None and prepared_input.is_temporary:
                prepared_input.source_path.unlink(missing_ok=True)

        return {
            "success": True,
            "input": {
                "type": prepared_input.input_type,
                "filename": prepared_input.filename,
            },
            "model": {
                "path": str(resolved_model_path),
            },
            "result": {
                "state": result.state,
                "confidence": result.confidence,
                "fps": result.fps,
                "process_time_ms": result.process_time_ms,
                "dist": result.dist,
                "ewma": result.ewma,
                "frames_processed": result.frames_processed,
            },
        }

    @app.post("/api/models/switch", response_model=SuccessResponse, tags=["模型"])
    def switch_model(
        request: ModelSwitchRequest,
        model_registry_service: ModelRegistryService = Depends(get_model_registry_service),
    ):
        """切换模型。"""

        model_registry_service.resolve_detection_model_path(request.path)
        return {"success": True, "message": "需要重启服务以加载新模型"}

    @app.get("/health", tags=["监控"])
    def health_check(health_check_service: HealthCheckService = Depends(get_health_check_service)):
        """轻量健康检查，仅反映应用存活与核心路径就绪状态。"""

        return health_check_service.build_health_status()

    return app
