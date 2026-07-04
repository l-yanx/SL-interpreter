# S5 Video Inference (STEP1)

单视频 → S5 模型推理 → JSON 结果的端到端 CLI 工具。

## 依赖

Python 3.10+, MediaPipe, OpenCV, NumPy, PyTorch, YAML。使用 `SL_interuption` conda 环境：

```bash
conda activate SL_interuption
```

## 快速开始

```bash
python3 inference/infer_s5_video.py \
  --video path/to/sign_language.mp4 \
  --device cpu \
  --top-k 5
```

## 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--video` | (必需) | 输入视频路径 |
| `--checkpoint` | `isolated_word_recognition/checkpoints/S5_channel_attn_grl_best.pth` | S5 checkpoint 路径 |
| `--config` | `isolated_word_recognition/configs/s5_channel_attn_grl.yaml` | S5 配置文件 |
| `--work-dir` | `outputs/step1_inference` | 中间文件工作目录 |
| `--device` | `cpu` | 推理设备 (`cpu` 或 `cuda`) |
| `--top-k` | `5` | 返回前 k 个预测 |
| `--keep-intermediate` | (flag) | 保留原始 MediaPipe .npz 文件 |

## 处理流程

```
视频 → MediaPipe 124点提取 → S2a 时序预处理 (gap fill, motion trim, resample to 64帧)
    → S2b 肩部锚点空间归一化 → S5Model 推理 → JSON 输出
```

## 输出

标准输出打印 JSON。最小结构：

```json
{
  "video_path": "path/to/video.mp4",
  "model": "S5_channel_attn_grl",
  "checkpoint": "...",
  "predicted_class": "hello",
  "confidence": 0.8731,
  "top_k": [
    {"class": "hello", "confidence": 0.8731},
    {"class": "thanks", "confidence": 0.0524}
  ],
  "quality": {
    "num_frames_raw": 72,
    "num_frames_after_preprocess": 64,
    "pose_valid_ratio": 0.91,
    "left_hand_valid_ratio": 0.76,
    "right_hand_valid_ratio": 0.69,
    "low_quality": false
  },
  "intermediate": {
    "raw_npz": "...",
    "processed_npz": "..."
  }
}
```

## 测试

```bash
python3 -m pytest tests/test_s5_predictor.py -v --override-ini="addopts="
```

## 限制

- 仅支持 S5_channel_attn_grl checkpoint，类别数为 80
- 类别映射来自训练时的 `label_to_idx`，因此新视频的词汇必须在训练集范围内
- 只接受单视频输入，不支持批量处理
- MediaPipe 提取质量受视频分辨率、光照、遮挡等影响
- 中继帧文件保存在 `outputs/step1_inference/<video_name>/` 下
