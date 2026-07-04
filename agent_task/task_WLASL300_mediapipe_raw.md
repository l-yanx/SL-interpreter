# task_WLASL300_mediapipe_raw.md

## 任务名称

对 WLASL300 裁剪后视频进行 MediaPipe Holistic 原始骨架点提取。

## 任务目标

本任务只负责对已经下载并裁剪完成的 WLASL300 孤立词视频进行逐帧 MediaPipe Holistic 识别，输出原始 landmark 数据。

**本任务不做完整数据预处理，不做训练。**

也就是说，本任务只完成：

```text
WLASL300 cropped videos
  -> MediaPipe Holistic
  -> raw landmarks
```

不要在本任务中执行：

```text
NaN 插值
空帧裁剪
motion energy 裁剪
T=64 重采样
shoulder normalization
训练模型
```

这些内容会在后续 S2a / S2b 预处理任务中单独完成。

---

## 输入数据

默认输入目录：

```text
data_WLASL300/videos/
```

该目录下应包含 WLASL300 已裁剪后的孤立词视频。

支持的视频格式至少包括：

```text
.mp4
.avi
.mov
.mkv
.webm
```

如果实际目录结构中视频按 gloss、split 或其他层级存放，需要保持原始相对路径结构输出。

---

## 输出数据

默认输出目录：

```text
data_WLASL300/landmarks_raw/
```

每个输入视频输出一个 `.npz` 文件。

输出文件需要保持与 `videos/` 相同的相对路径结构。例如：

```text
data_WLASL300/videos/train/book/001.mp4
```

对应输出：

```text
data_WLASL300/landmarks_raw/train/book/001.npz
```

---

## MediaPipe 调用要求

使用 Python 调用 MediaPipe Holistic。

建议依赖：

```bash
pip install mediapipe opencv-python numpy pandas tqdm
```

每个视频逐帧读取，逐帧调用 MediaPipe Holistic。

暂时只保存以下 landmark：

| Group | Points |
|---|---:|
| pose | 33 |
| left_hand | 21 |
| right_hand | 21 |
| total | 75 |

暂时不要保存 face landmarks。

---

## Landmark 顺序要求

每一帧统一保存为：

```text
[75, 3]
```

75 个点的顺序必须固定为：

```text
0-32    pose 0-32
33-53   left_hand 0-20
54-74   right_hand 0-20
```

每个点保存三个坐标：

```text
x, y, z
```

因此单个视频的原始序列 shape 为：

```text
[L, 75, 3]
```

其中 `L` 是视频实际读取到的帧数。

---

## 缺失点处理要求

MediaPipe 未检测到的 landmark 必须保留为 `NaN`。

不要在本阶段把 NaN 填 0。

不要在本阶段做插值。

不要删除低质量样本。

本阶段的目标是尽可能真实地保存 MediaPipe 原始检测结果，供后续预处理阶段分析。

---

## observed mask 生成要求

每个视频需要同步生成：

```text
observed_mask_raw: [L, 75]
```

判断规则：

```text
observed_mask_raw[t, v] = isfinite(x) and isfinite(y) and isfinite(z)
```

也就是说，某一帧某个点的 x/y/z 三个坐标全部为 finite 时，该点才算 observed。

---

## 每个 .npz 文件必须包含

每个输出 `.npz` 文件至少包含以下字段：

```text
sequence_raw          [L, 75, 3]
observed_mask_raw     [L, 75]
num_frames            int
video_path            str
```

建议额外保存：

```text
fps                   float
width                 int
height                int
pose_valid_ratio      float
left_hand_valid_ratio float
right_hand_valid_ratio float
either_hand_valid_ratio float
```

其中：

```text
pose_valid_ratio       = pose 33 点整体有效比例
left_hand_valid_ratio  = left_hand 21 点整体有效比例
right_hand_valid_ratio = right_hand 21 点整体有效比例
either_hand_valid_ratio = max(left_hand_valid_ratio, right_hand_valid_ratio)
```

---

## 断点续跑要求

脚本必须支持断点续跑。

如果某个视频对应的 `.npz` 输出文件已经存在，则默认跳过该视频。

可以提供参数控制是否覆盖已有结果，例如：

```bash
python MediaPipe_Holistic/extract_wlasl300_mediapipe_raw.py --overwrite
```

但默认行为应该是：

```text
skip existing outputs
```

---

## 失败处理要求

任何单个视频失败都不能中断整个批处理流程。

失败情况包括但不限于：

```text
视频无法打开
视频没有可读取帧
MediaPipe 调用异常
输出保存失败
```

失败样本需要记录到：

```text
data_WLASL300/tables/mediapipe_failed.csv
```

至少包含字段：

```text
video_path
error_type
error_message
```

---

## 质量统计表要求

完成处理后生成质量统计表：

```text
data_WLASL300/tables/mediapipe_quality_report.csv
```

至少包含字段：

```text
video_path
output_path
num_frames
fps
width
height
pose_valid_ratio
left_hand_valid_ratio
right_hand_valid_ratio
either_hand_valid_ratio
all_points_valid_ratio
success
error_message
```

如果可以从 metadata 中读取 gloss、split、video_id，也需要加入：

```text
video_id
gloss
split
```

---

## 脚本位置要求

本任务的识别程序和启动脚本必须统一放在项目根目录下的：

```text
MediaPipe_Holistic/
```

不要放到 `scripts/`、`data_WLASL300/` 或其他实验目录中。

建议文件结构：

```text
MediaPipe_Holistic/
  extract_wlasl300_mediapipe_raw.py   # 主识别程序
  run_extract_wlasl300.sh             # 启动脚本
  README.md                           # 可选，记录运行方式和依赖
```

推荐命令行形式：

```bash
python MediaPipe_Holistic/extract_wlasl300_mediapipe_raw.py \
  --video-root data_WLASL300/videos \
  --output-root data_WLASL300/landmarks_raw \
  --table-root data_WLASL300/tables
```

启动脚本 `MediaPipe_Holistic/run_extract_wlasl300.sh` 至少需要封装上述默认命令，方便直接运行：

```bash
bash MediaPipe_Holistic/run_extract_wlasl300.sh
```

可选参数：

```text
--overwrite          覆盖已有 .npz
--max-videos N       只处理前 N 个视频，用于 debug
--num-workers N      如实现多进程，可指定 worker 数
```

注意：如果使用多进程，需要确保 MediaPipe Holistic 的实例不会在进程间错误共享。

---

## MediaPipe Holistic 建议配置

建议使用：

```python
mp.solutions.holistic.Holistic(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=False,
    enable_segmentation=False,
    refine_face_landmarks=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)
```

说明：

- `smooth_landmarks=False`：先保存较原始结果，避免隐藏逐帧检测问题。
- `refine_face_landmarks=False`：本阶段不保存 face。
- `model_complexity=1`：作为速度和质量之间的折中。

---

## 本任务禁止内容

本任务不要执行以下操作：

```text
不要训练模型
不要生成 train_data.npy / val_data.npy / test_data.npy
不要做 T=64 重采样
不要做 NaN gap 插值
不要做首尾空帧裁剪
不要做 motion energy 裁剪
不要做 shoulder-anchor normalization
不要删除低质量视频
不要把 NaN 直接填成 0 后覆盖保存
不要改变原始 train/val/test split
```

---

## 验收标准

任务完成后应满足：

1. `data_WLASL300/landmarks_raw/` 中存在每个成功视频对应的 `.npz` 文件。
2. 每个 `.npz` 至少包含：
   - `sequence_raw`
   - `observed_mask_raw`
   - `num_frames`
   - `video_path`
3. `sequence_raw` shape 为：

```text
[L, 75, 3]
```

4. `observed_mask_raw` shape 为：

```text
[L, 75]
```

5. 未检测到的点在 `sequence_raw` 中保持为 `NaN`。
6. 已生成：

```text
data_WLASL300/tables/mediapipe_quality_report.csv
data_WLASL300/tables/mediapipe_failed.csv
```

7. 脚本支持断点续跑。
8. 单个视频失败不会导致整个任务中断。

---

## agent_report 要求

完成后在项目根目录下创建或更新：

```text
agent_report/WLASL300_mediapipe_raw_report.md
```

报告内容必须客观记录：

```text
执行了哪些步骤
新增或修改了哪些文件
成功处理视频数量
失败视频数量
输出目录结构
质量统计表路径
失败记录表路径
运行命令
```

不要在报告中加入主观评价，只记录客观执行情况和结果。

---

## 后续任务说明

本任务完成后，后续会单独进行：

```text
S2a duration preprocessing:
  raw landmarks
  -> valid mask / observed mask
  -> empty frame trim
  -> short NaN gap interpolation
  -> motion energy trim
  -> T=64 resample

S2b shoulder normalization:
  S2a output
  -> robust shoulder anchor estimation
  -> shoulder-center translation
  -> shoulder-width scaling
  -> train-ready skeleton tensor
```

因此，本任务只需要保证 MediaPipe 原始输出可靠、可复查、可断点续跑。
