# STEP1 新视频到 S5 推理任务计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` to implement this plan task-by-task. Also use `karpathy-guidelines`: make surgical changes, state assumptions, keep the implementation simple, and verify each step before moving on.

**Goal:** 输入一个新视频，经过 MediaPipe 骨架点提取、与训练一致的数据预处理、S5 模型推理，输出预测类别和置信度。

**Architecture:** STEP1 必须串起现有三段能力：`MediaPipe_Holistic` 负责从视频提取 raw landmarks，预处理模块负责把 raw landmarks 变成 S5 训练时使用的 `[64, 124, 3]` 归一化序列，`isolated_word_recognition/src/models.py` 中的 `S5Model` 负责加载 checkpoint 并推理。不要重新训练模型，不要改 S5 网络结构；V1 只要求 CLI 跑通，前端接入等 CLI 稳定后再迭代。

**Tech Stack:** Python, MediaPipe, OpenCV, NumPy, PyTorch, YAML, existing `S5_channel_attn_grl_best.pth`.

---

## 当前已知事实

- S5 配置文件：`isolated_word_recognition/configs/s5_channel_attn_grl.yaml`
- S5 checkpoint：`isolated_word_recognition/checkpoints/S5_channel_attn_grl_best.pth`
- S5 模型类：`isolated_word_recognition/src/models.py` 的 `S5Model`
- S5 训练输入维度：`input_dim: 372`
- 已验证的 S5 输入 `.npz` 结构：

```text
sequence                  [64, 124, 3] float32
valid_mask                [64, 124]
observed_support_mask     [64, 124]
gap_interpolated_mask     [64, 124]
shoulder_keep_mask        [64]
```

- 推理前必须把 `sequence` reshape 成 `[1, 64, 372]`，并由 `valid_mask.sum(axis=1) > 0` 得到 `frame_mask [1, 64]`。
- 类别映射优先从 checkpoint 的 `label_to_idx` 读取；如果 checkpoint 没有，则按训练代码逻辑从 `isolated_word_recognition/splits/train.csv` 构建。

## 非目标

- 不训练新模型。
- 不更换模型架构。
- 不把 STEP1 做成批量训练流水线。
- 不在 STEP1 里做低质量样本过滤策略的研究，只返回可解释的质量字段和推理结果。
- 不接入前端 UI，不实现上传接口，不新增 Web 后端 endpoint。前端交互等 CLI 端到端跑通后再做下一版任务。

## 交付物

实现后至少应新增或修改以下文件，具体命名可按现有风格微调，但职责必须保持清晰：

```text
inference/
  infer_s5_video.py          # CLI 入口：输入视频路径，输出 JSON
  s5_predictor.py            # 加载 S5 checkpoint，执行模型推理
  video_pipeline.py          # 串联 MediaPipe raw extraction + 预处理 + S5 predictor
  README.md                  # 运行方式、输入输出、限制说明

tests/
  test_s5_predictor.py       # 使用小型假数据验证 softmax、label mapping、输出结构
```

如果项目已有更合适的推理目录，优先复用现有目录，但不要把推理代码塞进训练脚本。

## 输入输出规格

### 输入

命令行输入一个本地视频路径：

```bash
python3 inference/infer_s5_video.py \
  --video path/to/new_video.mp4 \
  --device cpu
```

可选参数：

```text
--checkpoint isolated_word_recognition/checkpoints/S5_channel_attn_grl_best.pth
--config isolated_word_recognition/configs/s5_channel_attn_grl.yaml
--work-dir outputs/step1_inference
--keep-intermediate
--device cpu|cuda
--top-k 5
```

### 输出

标准输出打印 JSON，最少包含：

```json
{
  "video_path": "path/to/new_video.mp4",
  "model": "S5_channel_attn_grl",
  "checkpoint": "isolated_word_recognition/checkpoints/S5_channel_attn_grl_best.pth",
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
    "raw_npz": "outputs/step1_inference/.../raw.npz",
    "processed_npz": "outputs/step1_inference/.../processed.npz"
  }
}
```

`confidence` 必须是 `softmax(gloss_logits)` 的最大概率。`top_k` 必须按置信度降序排列。

---

## Task 1: 梳理并复用现有 MediaPipe 和预处理能力

**Files:**
- Inspect: `MediaPipe_Holistic/extract_wlasl300_mediapipe_raw.py`
- Inspect: `pre_processing/preprocess_wlasl300_landmarks.py`
- Inspect: `data/S2b_normalization/src/run_pipeline.py`
- Inspect: `data/S2b_normalization/src/normalize.py`
- Create or Modify: `inference/video_pipeline.py`

- [ ] **Step 1: 确认新视频可以生成 raw landmarks**

Run:

```bash
python3 MediaPipe_Holistic/extract_wlasl300_mediapipe_raw.py --help
```

Expected: 能看到输入目录、输出目录、覆盖/跳过等参数。如果脚本只支持目录输入，`video_pipeline.py` 中为单视频创建临时输入目录，并保持相对路径输出。

- [ ] **Step 2: 确认 raw landmarks 到 S5 输入的预处理路径**

Run:

```bash
python3 pre_processing/preprocess_wlasl300_landmarks.py --help
python3 data/S2b_normalization/src/run_pipeline.py --help
```

Expected: 找到能把 MediaPipe raw landmarks 转成训练同构 `[64, 124, 3]` 的路径。最终送入 S5 的 `.npz` 必须包含 `sequence` 和 `valid_mask`，且 `sequence.shape == (64, 124, 3)`。

- [ ] **Step 3: 在 `video_pipeline.py` 里写最薄的串联函数**

Required public interface:

```python
from dataclasses import dataclass
from pathlib import Path


@dataclass
class PipelineOutput:
    raw_npz: Path
    processed_npz: Path
    quality: dict


def process_video_for_s5(video_path: str | Path, work_dir: str | Path, keep_intermediate: bool = False) -> PipelineOutput:
    """Convert one video into one S5-compatible processed npz."""
    raise NotImplementedError
```

Implementation rule: call existing extraction/preprocessing functions if they are importable. If they are currently CLI-only, add small importable wrappers to those existing scripts instead of duplicating landmark or normalization logic.

- [ ] **Step 4: 验证处理后 shape**

Run on any small local video available in the repo or a user-provided sample:

```bash
python3 - <<'PY'
import numpy as np
from pathlib import Path
p = Path("outputs/step1_inference/processed.npz")
d = np.load(p)
print(d["sequence"].shape)
print(d["valid_mask"].shape)
PY
```

Expected:

```text
(64, 124, 3)
(64, 124)
```

---

## Task 2: 实现 S5 predictor

**Files:**
- Inspect: `isolated_word_recognition/src/evaluate.py`
- Inspect: `isolated_word_recognition/src/dataset.py`
- Inspect: `isolated_word_recognition/src/models.py`
- Create: `inference/s5_predictor.py`
- Test: `tests/test_s5_predictor.py`

- [ ] **Step 1: 添加 predictor 的最小接口**

`inference/s5_predictor.py` must expose:

```python
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Prediction:
    predicted_class: str
    confidence: float
    top_k: list[dict]
    logits_shape: tuple[int, ...]


class S5Predictor:
    def __init__(
        self,
        checkpoint_path: str | Path = "isolated_word_recognition/checkpoints/S5_channel_attn_grl_best.pth",
        config_path: str | Path = "isolated_word_recognition/configs/s5_channel_attn_grl.yaml",
        device: str = "cpu",
    ):
        ...

    def predict_npz(self, npz_path: str | Path, top_k: int = 5) -> Prediction:
        ...
```

- [ ] **Step 2: 复用 S5 checkpoint 加载逻辑**

Implementation requirements:

```text
1. torch.load(checkpoint_path, map_location=device)
2. label_to_idx = ckpt.get("label_to_idx")
3. signer_to_idx = ckpt.get("signer_to_idx")
4. 如果 label_to_idx 缺失，使用 S5Dataset.build_label_mapping(config["data"]["train_csv"])
5. 如果 signer_to_idx 缺失，使用 S5Dataset.build_signer_mapping(config["data"]["train_csv"])
6. idx_to_label = {idx: label for label, idx in label_to_idx.items()}
7. 用 ckpt["config"] 或 yaml model config 初始化 S5Model
8. model.load_state_dict(ckpt["model_state_dict"])
9. model.eval()
```

Do not hard-code class names from memory. The model output index must come from `idx_to_label`.

- [ ] **Step 3: 实现 `.npz` 到 tensor 的转换**

Exact conversion:

```python
data = np.load(npz_path)
sequence = data["sequence"].astype(np.float32)
valid_mask = data["valid_mask"].astype(np.float32)

if sequence.shape != (64, 124, 3):
    raise ValueError(f"Expected sequence shape (64, 124, 3), got {sequence.shape}")

x = torch.from_numpy(sequence.reshape(64, 372)).unsqueeze(0).to(device)
frame_mask = torch.from_numpy((valid_mask.sum(axis=1) > 0).astype(np.float32)).unsqueeze(0).to(device)
```

- [ ] **Step 4: 实现置信度输出**

Exact logic:

```python
with torch.no_grad():
    outputs = model(x, frame_mask=frame_mask, lambda_grl=0.0)
    probs = torch.softmax(outputs["gloss_logits"], dim=-1)[0]
    values, indices = torch.topk(probs, k=min(top_k, probs.numel()))
```

Return:

```text
predicted_class = idx_to_label[int(indices[0])]
confidence = float(values[0])
top_k = [{"class": idx_to_label[int(i)], "confidence": float(v)} for v, i in zip(values, indices)]
```

- [ ] **Step 5: 写 predictor 单元测试**

Test requirements:

```text
1. 构造一个临时 .npz，sequence shape 为 (64, 124, 3)，valid_mask shape 为 (64, 124)。
2. 用 monkeypatch 或小型 fake model 避免依赖真实 checkpoint。
3. 验证 top_k 按概率降序。
4. 验证 confidence 是 softmax 后概率，不是 raw logit。
5. 验证错误 shape 会抛 ValueError。
```

Run:

```bash
pytest tests/test_s5_predictor.py -v
```

Expected: all tests pass.

---

## Task 3: 实现单视频 CLI

**Files:**
- Create: `inference/infer_s5_video.py`
- Modify: `inference/README.md`

- [ ] **Step 1: CLI 参数**

`infer_s5_video.py` must accept:

```text
--video required
--checkpoint default isolated_word_recognition/checkpoints/S5_channel_attn_grl_best.pth
--config default isolated_word_recognition/configs/s5_channel_attn_grl.yaml
--work-dir default outputs/step1_inference
--device default cpu
--top-k default 5
--keep-intermediate flag
```

- [ ] **Step 2: CLI 执行顺序**

Required flow:

```text
1. validate video path exists
2. call process_video_for_s5(video, work_dir, keep_intermediate)
3. call S5Predictor(...).predict_npz(processed_npz, top_k)
4. merge prediction + quality + intermediate paths into one dict
5. print json.dumps(result, ensure_ascii=False, indent=2)
6. exit code 0 on success
```

On expected user errors, return non-zero exit code and print a concise message:

```text
missing video
MediaPipe failed to produce landmarks
processed sequence shape is not (64, 124, 3)
checkpoint file missing
```

- [ ] **Step 3: Manual verification command**

Run:

```bash
python3 inference/infer_s5_video.py \
  --video path/to/sample.mp4 \
  --device cpu \
  --top-k 5
```

Expected: valid JSON containing `predicted_class`, `confidence`, `top_k`, and `quality`.

---

## Deferred: 前端交互接入

前端接入不属于 `taskV1.md` 的执行范围。只有当 CLI 已经能稳定完成：

```text
new video -> MediaPipe -> preprocessing -> S5 inference -> JSON result
```

之后，再单独写 `taskV2.md` 规划上传接口和 UI 展示。V1 中不要修改 `ui/` 文件，不要新增 `/api/step1/infer`，不要把 checkpoint 或 PyTorch 推理逻辑放到前端。

---

## Acceptance Criteria

- [ ] A single command can run end-to-end from video to JSON prediction.
- [ ] The pipeline uses S5 checkpoint `isolated_word_recognition/checkpoints/S5_channel_attn_grl_best.pth`.
- [ ] The model input tensor shape is `[1, 64, 372]`.
- [ ] The processed `.npz` sequence shape is `[64, 124, 3]`.
- [ ] `confidence` is computed from `softmax(gloss_logits)`.
- [ ] Top-k labels come from checkpoint/train split mapping, not from hard-coded UI strings.
- [ ] Existing training/evaluation behavior remains unchanged.
- [ ] Predictor unit tests pass.
- [ ] Manual CLI verification returns valid JSON.

## Suggested Verification Commands

```bash
python3 -m compileall inference isolated_word_recognition/src
pytest tests/test_s5_predictor.py -v
python3 inference/infer_s5_video.py --video path/to/sample.mp4 --device cpu --top-k 5
```

## Implementation Notes

- If current MediaPipe or preprocessing scripts are CLI-only, extract importable functions with the smallest possible diff.
- If preprocessing currently outputs `[64, 75, 3]`, do not feed it to S5. Find and reuse the S2b normalization path that outputs `[64, 124, 3]`.
- Keep temporary files under `outputs/step1_inference/`.
- Use `--keep-intermediate` for debugging; default behavior may clean temporary raw files after a successful run.
- Prefer CPU as default for portability; CUDA can be enabled by `--device cuda`.
- Do not silently return predictions when all frames are invalid. Return an error or set `quality.low_quality=true` and include the reason.
