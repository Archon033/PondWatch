from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, Tuple

import joblib
import numpy as np

from .config import EWMAConfig, ModelMeta, PreprocessConfig, RFKLTConfig


def save_model(path: str,
               svm_model: Any,
               meta: ModelMeta) -> None:
    """保存模型与元信息。"""
    payload: Dict[str, Any] = {
        "svm": svm_model,
        "meta": {
            "target_width": int(meta.target_width),
            "fps": float(meta.fps),
            "bbox_xywh": tuple(map(int, meta.bbox_xywh)),
            "reference_gray": meta.reference_gray,
            "ref_corners": meta.ref_corners,
            "rfklt": asdict(meta.rfklt),
            "ewma": {
                "fps": float(meta.ewma.fps),
                "window_seconds": float(meta.ewma.window_seconds),
            },
        },
    }
    joblib.dump(payload, path)


def load_model(path: str) -> Tuple[Any, ModelMeta]:
    payload = joblib.load(path)
    svm = payload["svm"]
    m = payload["meta"]
    rf_cfg = RFKLTConfig(**m["rfklt"])
    ew_cfg = EWMAConfig(fps=float(m["ewma"]["fps" ]),
                        window_seconds=float(m["ewma"]["window_seconds"]))
    meta = ModelMeta(
        target_width=int(m["target_width"]),
        fps=float(m["fps"]),
        bbox_xywh=tuple(map(int, m["bbox_xywh"])),
        reference_gray=m["reference_gray"],
        ref_corners=m["ref_corners"],
        rfklt=rf_cfg,
        ewma=ew_cfg,
    )
    return svm, meta
