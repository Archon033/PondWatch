# 增氧机工作状态识别（贴近论文 RF-KLT + EWMA + KMeans + SVM 思路）

这个项目是基于你上传的：
- 现有启发式检测代码 `bubble.py`（用于视频读取/交互 ROI 思路参考）
- 论文《Real time expert system for anomaly detection of aerators based on computer vision technology and existing surveillance cameras》

实现的一个**尽可能贴近论文流程**的“增氧机工作状态（开/关）识别”项目。

> 论文核心思路：  
> 1）**目标区域检测**（Object Region Detection，论文 Fig.3 / Section 3.2）  
> 2）**工作状态检测**（Working State Detection，论文 Fig.6 / Section 3.3）  
> 其中工作状态检测基于论文提出的 **RF-KLT** 特征（相对固定参考帧的 LK 光流角点匹配距离 Dist），再做 **EWMA 时序平滑+二维特征重构**，用 **KMeans 自动标注**，再用 **线性 SVM** 训练分类器。

---

## 目录结构

```
aerator_state_project/
  README.md
  requirements.txt
  scripts/
    train.py        # 训练：自动目标区域检测 + 训练 SVM
    run.py          # 推理：实时/离线视频检测工作状态
  aerator_cv/
    __init__.py
    cli_utils.py
    config.py
    ewma.py
    rf_klt.py
    object_region.py
    dataset.py
    model_io.py
    visualize.py
```

---

## 安装

建议 Python 3.9+：

```bash
pip install -r requirements.txt
```

---

## 训练（自动检测目标区域 + 训练工作状态分类器）

论文建议：每个摄像头/机位都需要用一个**短训练视频**（10~20 秒左右）做一次训练，且**工作状态发生一次变化**（例如：先关→后开）。

```bash
python scripts/train.py   --source /path/to/train.mp4   --out_model models/aerator_svm.joblib   --target_width 960   --max_frames 600
```

参数说明（常用）：
- `--source`：训练视频路径/流地址
- `--out_model`：输出模型文件（joblib）
- `--target_width`：统一缩放到的宽度（论文也强调不同摄像头分辨率不同，需要统一处理；默认 960）
- `--max_frames`：最多读取多少帧用于训练（默认 600，约 20~25s@25fps）
- `--fps`：当视频流无法读取 FPS 时手动指定（默认 25）
- `--manual_roi`：如果自动目标区域检测失败，可启用手动 ROI（会弹出窗口框选矩形）

训练完成会打印：
- 自动检测到的目标区域 bbox
- KMeans 自动标注后的类别数量
- SVM 训练精度（训练集简单评估）
并保存到 `--out_model`。

---

## 运行（实时/离线识别工作状态）

```bash
python scripts/run.py   --source /path/to/test.mp4   --model models/aerator_svm.joblib
```

运行窗口热键：
- `q`：退出
- `r`：将**当前帧设为新的参考帧**（请在增氧机“关闭/静止”状态下按，等价于论文“参考帧可取任意关闭帧”）
- `d`：显示/隐藏调试信息（角点与匹配结果）

---

## 与论文的一一对应（你可对照论文实现）

### 1）最大轮廓区域（Maximum contour region detection）
- 论文：高斯平滑 5×5 → 自适应 GMM 前景检测（AGMB）→ 阈值 240 → 形态学开运算 → 取最大轮廓（Section 3.2.1）
- 本项目：OpenCV `createBackgroundSubtractorMOG2()`（近似 AGMB） + 同样阈值与形态学处理，然后取最大轮廓。

### 2）候选区域（Candidate region detection）
- 论文：按面积取前 1/4，质心距离阈值过滤相邻重复；再用灰度变化特征 F（公式 3-3）筛选（Section 3.2.2）
- 本项目：实现了相同流程，并用参考帧与关键帧差分计算 F，筛掉低于均值的区域。

### 3）目标区域确定（Object region detection）
- 论文：对每个候选区域提 RF-KLT Dist 时序 → EWMA → KMeans 得两类质心 → 计算多层金字塔 CentFeature（公式 3-13），取最大者（Section 3.2.3）
- 本项目：对 LK 金字塔层数 `maxLevel=0..4` 分别计算质心差，并按 `diff/2^i` 加权求和，选择最大 CentFeature 的候选区域作为最终 bbox。

### 4）工作状态检测（Working state detection）
- 论文：RF-KLT（Dist，公式 3-11）→ EWMA（公式 3-12）→ KMeans 自动标注 → 线性 SVM（Section 3.3）
- 本项目：一致实现，并用简单 outlier 过滤与类别均衡策略来逼近论文对稳定性的要求。

---

## 备注与建议

- 论文强调：参考帧可以是任意“关闭状态”的帧，且对结果影响不大；本项目也支持运行中按 `r` 重置参考帧。
- 若强光/亮度变化剧烈，建议按论文 4.4 节思路：  
  - 定期重新采集关闭状态参考帧（本项目 `r`），或  
  - 对输出结果做时间窗口投票（本项目默认做了短窗口 majority vote）。

---

如果你希望把你现在的 `bubble.py` 的“ROI 多边形交互 + 断流重连”也整合成一个更像“工程化监控系统”的界面（例如同时监控多个增氧机目标区域），我也可以在这个项目基础上进一步扩展。
