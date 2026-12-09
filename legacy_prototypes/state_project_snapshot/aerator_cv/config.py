from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Optional


@dataclass
class PreprocessConfig:
    """和论文一致的预处理参数（可按需调整）。"""
    target_width: int = 960
    gaussian_ksize: Tuple[int, int] = (5, 5)
    fg_thresh: int = 240               # 论文固定阈值 240 (Section 3.2.1)
    morph_ksize: Tuple[int, int] = (3, 3)
    morph_iter: int = 1


@dataclass
class RFKLTConfig:
    """RF-KLT 特征提取参数（论文 Section 3.2.3 / 3.3.1）。"""
    max_corners: int = 5               # 论文选最明显 5 个角点
    quality_level: float = 0.01
    min_distance: int = 7
    block_size: int = 7

    win_size: Tuple[int, int] = (15, 15)   # wx=wy=7 -> window = 15
    max_level: int = 4                      # 论文工作状态检测用 4-level pyramid
    max_level_for_region: int = 4           # 论文对象区域选择用 0..4
    criteria_count: int = 30
    criteria_eps: float = 0.01

    # 点匹配后允许的最大漂移（像素），默认用 bbox 对角线；这里提供倍数控制
    max_jump_diag_ratio: float = 1.0


@dataclass
class EWMAConfig:
    """EWMA 参数（论文公式 3-12）。"""
    fps: float = 25.0
    # 论文：alpha = 2/(s+1)，s 为帧率
    # 这里窗口长度也按帧率设置（约 1 秒窗口）
    window_seconds: float = 1.0

    @property
    def alpha(self) -> float:
        s = max(1.0, float(self.fps))
        return 2.0 / (s + 1.0)

    @property
    def window_len(self) -> int:
        return max(1, int(round(self.fps * self.window_seconds)))


@dataclass
class ModelMeta:
    """训练后需要保存的元信息。"""
    target_width: int
    fps: float
    bbox_xywh: Tuple[int, int, int, int]
    reference_gray: "object"   # numpy.ndarray, 用 object 避免类型依赖
    ref_corners: "object"      # numpy.ndarray (Nx1x2 float32)
    rfklt: RFKLTConfig
    ewma: EWMAConfig


@dataclass
class RuntimeConfig:
    """推理阶段的额外参数。"""
    vote_window: int = 7     # 结果投票窗口（帧数）
    show_debug: bool = True
    reconnect: bool = True
    reconnect_wait_sec: float = 1.0
