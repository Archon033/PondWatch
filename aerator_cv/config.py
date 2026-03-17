from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, List


@dataclass
class RFKLTConfig:
    """RF-KLT 特征提取参数（论文 Section 3.2.3 / 3.3.1）。"""
    max_corners: int = 15              # 增加到 15 个角点（原论文 5 个）
    quality_level: float = 0.01
    min_distance: int = 10             # 论文推荐值
    block_size: int = 7                # 论文推荐值为 3，当前值 7 为性能优化后的结果

    win_size: Tuple[int, int] = (13, 13)   # 优化后的窗口大小（性能测试最佳）
    max_level: int = 2                      # 优化到 2 层（性能提升 30-35%）
    max_level_for_region: int = 2           # 优化到 2 层
    criteria_count: int = 10                # 优化迭代次数（性能测试最佳）
    criteria_eps: float = 0.01

    # 点匹配后允许的最大漂移（像素），默认用 bbox 对角线；这里提供倍数控制
    max_jump_diag_ratio: float = 1.0

    # 角点质量控制
    min_corner_quality: float = 0.05       # 最小角点质量（特征值阈值）- 提高以过滤低质量角点
    enable_corner_refresh: bool = True     # 启用角点动态补充
    corner_refresh_threshold: int = 5      # 角点数量低于此值时重新检测（从3提高到5）
    enable_motion_consistency: bool = False # 启用运动一致性检查（论文未提及此机制，默认关闭以与论文一致）
    motion_consistency_threshold: float = 2.0  # 运动一致性阈值（标准差倍数）

    # 性能优化
    use_fast_mode: bool = True             # 快速模式（降低精度换取速度）

    # 增强特征
    use_enhanced_features: bool = False    # 使用增强特征（频域、纹理、运动方向等）

    # 角点空间分布约束
    enable_spatial_distribution: bool = True   # 启用空间分布约束
    grid_size: int = 3                         # 网格划分大小（3x3）
    max_corners_per_grid: int = 2              # 每个网格最多角点数

    # 自适应 ROI 收缩
    enable_adaptive_roi: bool = True           # 启用自适应 ROI 收缩
    roi_shrink_ratio: float = 0.8              # ROI 收缩比例
    min_corner_spread: float = 0.3             # 最小角点分散度（相对 ROI 尺寸）

    # 多尺度 ROI
    enable_multiscale_roi: bool = True         # 启用多尺度 ROI
    core_ratio: float = 0.7                    # 核心区域占比（相对整个 ROI）

    # 自适应阈值调整
    enable_adaptive_threshold: bool = True     # 启用自适应阈值调整
    base_tracking_error_threshold: float = 5.0 # 基础跟踪误差阈值
    error_history_length: int = 50             # 误差历史记录长度

    # 快速恢复机制
    enable_failure_detection: bool = True      # 启用跟踪失败检测
    min_valid_ratio: float = 0.3               # 最小有效角点比例
    error_spike_threshold: float = 3.0         # 误差激增阈值（倍数）
    low_quality_frames: int = 3                # 连续低质量帧数阈值

    # 质量评分系统
    enable_quality_scoring: bool = True        # 启用质量评分系统
    min_quality_score: float = 0.3             # 最小质量分数阈值
    quality_history_length: int = 30           # 质量历史记录长度

    # 智能角点淘汰
    enable_corner_pruning: bool = True         # 启用角点淘汰
    prune_ratio: float = 0.2                   # 淘汰比例（淘汰最差20%）

    # 背景水面抑制
    enable_background_suppression: bool = True  # 启用背景水面抑制
    motion_threshold: float = 2.0               # 运动幅度阈值(像素)
    direction_consistency_threshold: float = 0.7  # 方向一致性阈值(余弦相似度)

    # 水花运动模式建模
    enable_splash_pattern_modeling: bool = True  # 启用水花运动模式建模
    frequency_threshold: float = 0.5             # 频域特征阈值(高频能量占比)
    texture_complexity_threshold: float = 0.3    # 纹理复杂度阈值

    # GPU 加速
    enable_gpu_acceleration: bool = True         # 启用 GPU 加速（需要 CUDA）


@dataclass
class EWMAConfig:
    """EWMA 参数（论文公式 3-12）。"""
    fps: float = 25.0
    # 论文：alpha = 2/(s+1)，s 为帧率
    # 这里窗口长度也按帧率设置（约 1 秒窗口）
    window_seconds: float = 1.0

    # 自适应 EWMA
    use_adaptive: bool = False         # 是否使用自适应 EWMA
    min_window_ratio: float = 0.5      # 最小窗口长度比例
    max_window_ratio: float = 2.0      # 最大窗口长度比例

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
    # bbox_xywh: Tuple[int, int, int, int]
    bboxes_xywh: List[Tuple[int, int, int, int]]
    reference_gray: "object"   # numpy.ndarray, 用 object 避免类型依赖
    # ref_corners: "object"      # numpy.ndarray (Nx1x2 float32)
    ref_corners_list: List["object"]
    rfklt: RFKLTConfig
    ewma: EWMAConfig
