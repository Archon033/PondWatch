# 性能测试文档

## 概述

本目录包含当前保留核心算法的性能基准测试，以及与主链解耦的独立模拟负载测试。

## 测试文件

### test_performance.py - 性能基准测试

当前仅覆盖仍保留在主链中的核心算法能力：

1. **RF-KLT 特征提取**
   - `test_detect_corners_benchmark`: 角点检测性能
   - `test_dist_feature_benchmark`: 距离特征计算性能
   - `test_dist_series_benchmark`: 距离序列计算性能

2. **EWMA 平滑**
   - `test_sliding_ewma_update_benchmark`: 滑动窗口 EWMA 更新性能
   - `test_adaptive_ewma_update_benchmark`: 自适应 EWMA 更新性能

3. **端到端测试**
   - `test_full_pipeline_benchmark`: RF-KLT + EWMA 最小完整处理流程性能

> 已删除的历史运动补偿 / ROI 跟踪 benchmark 不再属于当前主链。

### test_load.py - 模拟负载测试

该文件主要用于独立模拟高负载场景，不直接调用当前极简 HTTP API 端点：

1. **API 并发测试**
   - `test_concurrent_requests_10`: 10 个并发请求
   - `test_concurrent_requests_50`: 50 个并发请求
   - `test_concurrent_requests_100`: 100 个并发请求

2. **视频流负载测试**
   - `test_single_stream_processing`: 单视频流处理
   - `test_multiple_streams_processing`: 多视频流并发处理
   - `test_high_resolution_stream`: 高分辨率视频流 (1920x1080)

3. **内存负载测试**
   - `test_large_frame_buffer`: 大帧缓冲区
   - `test_memory_intensive_operations`: 内存密集型操作

4. **吞吐量测量**
   - `test_frames_per_second`: 帧处理吞吐量 (FPS)
   - `test_requests_per_second`: API 请求吞吐量 (RPS)

## 运行测试

### 运行所有性能测试

```bash
pytest tests/benchmarks/ -v --benchmark-only
```

### 运行特定测试文件

```bash
# 性能基准测试
pytest tests/benchmarks/test_performance.py -v --benchmark-only

# 负载测试
pytest tests/benchmarks/test_load.py -v --benchmark-only
```

### 自定义基准测试参数

```bash
# 设置最小轮数
pytest tests/benchmarks/ --benchmark-min-rounds=5

# 保存基准测试结果
pytest tests/benchmarks/ --benchmark-save=baseline

# 对比基准测试结果
pytest tests/benchmarks/ --benchmark-compare=baseline
```

## 性能基准线

当前仓库已收口为“核心算法 + 极简 API”，建议在本地基于当前硬件与现存 benchmark 重新生成基准线，而不要继续沿用旧的运动补偿/ROI 跟踪历史数据。

## 注意事项

1. 性能测试结果会受硬件配置影响
2. 建议在相同环境下进行性能对比
3. 使用 `--benchmark-save` 保存基准线用于回归测试
4. 性能退化超过 20% 应引起关注

## 依赖

- pytest-benchmark: 性能基准测试框架
- numpy: 数值计算
- opencv-python: 图像处理

安装依赖：

```bash
pip install pytest-benchmark
```
