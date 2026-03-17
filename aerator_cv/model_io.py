from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Tuple, List

import joblib

from .config import EWMAConfig, ModelMeta, RFKLTConfig


def validate_path(path: str) -> str:
    """验证路径安全性，防止路径遍历攻击

    Args:
        path: 待验证的路径

    Returns:
        规范化后的绝对路径

    Raises:
        ValueError: 路径包含危险字符或超出允许范围
    """
    # 检查危险字符
    if '..' in path or path.startswith('/') and '../' in path:
        raise ValueError(f"路径包含危险字符: {path}")

    # 转换为绝对路径并规范化
    abs_path = os.path.abspath(path)
    real_path = os.path.realpath(abs_path)

    # 确保规范化后的路径与原路径指向同一位置（防止符号链接攻击）
    if abs_path != real_path and not os.path.samefile(abs_path, real_path):
        raise ValueError(f"路径解析异常: {path}")

    # 获取当前工作目录
    cwd = os.getcwd()

    # 确保路径在当前工作目录或其子目录下
    try:
        Path(real_path).relative_to(cwd)
    except ValueError:
        raise ValueError(f"路径超出允许范围: {path}")

    return real_path


def save_model(path: str, svm_model: Any, meta: ModelMeta) -> None:
    # 验证路径安全性
    safe_path = validate_path(path)

    payload: Dict[str, Any] = {
        "svm": svm_model,
        "meta": {
            "target_width": int(meta.target_width),
            "fps": float(meta.fps),

            # 新字段
            "bboxes_xywh": [tuple(map(int, b)) for b in meta.bboxes_xywh],
            "reference_gray": meta.reference_gray,
            "ref_corners_list": meta.ref_corners_list,

            "rfklt": asdict(meta.rfklt),
            "ewma": {
                "fps": float(meta.ewma.fps),
                "window_seconds": float(meta.ewma.window_seconds),
            },
            "format_version": 2,
        },
    }
    joblib.dump(payload, safe_path)


def load_model(path: str) -> Tuple[Any, ModelMeta]:
    # 验证路径安全性
    safe_path = validate_path(path)

    if not os.path.isfile(safe_path):
        raise ValueError(f"模型文件不存在: {path}")
    if not safe_path.endswith(('.pkl', '.joblib')):
        raise ValueError(f"不支持的文件格式: {path}")

    payload = joblib.load(safe_path)

    if not isinstance(payload, dict) or "svm" not in payload or "meta" not in payload:
        raise ValueError("模型文件格式无效")

    svm = payload["svm"]
    m = payload["meta"]

    rf_cfg = RFKLTConfig(**m["rfklt"])
    ew_cfg = EWMAConfig(
        fps=float(m["ewma"]["fps"]),
        window_seconds=float(m["ewma"]["window_seconds"]),
    )

    # 兼容旧模型（旧字段：bbox_xywh/ref_corners）
    if "bboxes_xywh" in m:
        bboxes = [tuple(map(int, b)) for b in m["bboxes_xywh"]]
        ref_list = m.get("ref_corners_list", [None] * len(bboxes))
    else:
        bboxes = [tuple(map(int, m["bbox_xywh"]))]
        ref_list = [m.get("ref_corners", None)]

    meta = ModelMeta(
        target_width=int(m["target_width"]),
        fps=float(m["fps"]),
        bboxes_xywh=bboxes,
        reference_gray=m["reference_gray"],
        ref_corners_list=ref_list,
        rfklt=rf_cfg,
        ewma=ew_cfg,
    )
    return svm, meta
