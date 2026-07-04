# WLASL300 MediaPipe Raw Landmark Report

## 执行步骤

1. 读取任务说明 `agent_task/task_WLASL300_mediapipe_raw.md`。
2. 新增 MediaPipe Holistic 原始 landmark 提取脚本。
3. 新增默认启动脚本。
4. 新增运行说明文档。
5. 在 `SL_interuption` 环境中安装并调整 MediaPipe 依赖。
6. 执行 WLASL300 MediaPipe Holistic 原始 landmark 提取。
7. 生成 PCA / t-SNE 可视化图和降维坐标表。

## 新增或修改文件

- `MediaPipe_Holistic/extract_wlasl300_mediapipe_raw.py`
- `MediaPipe_Holistic/run_extract_wlasl300.sh`
- `MediaPipe_Holistic/README.md`
- `MediaPipe_Holistic/plot_wlasl300_landmark_embeddings.py`
- `agent_report/WLASL300_mediapipe_raw_report.md`

## 成功处理视频数量

1461

## 失败视频数量

325

## 输出目录结构

默认输入目录：

```text
data_WLASL300/videos/
```

默认 landmark 输出目录：

```text
data_WLASL300/landmarks_raw/
```

输出 `.npz` 会保持 `videos/` 下的相对路径结构。

本轮成功输出 `.npz` 文件数量：

```text
1461
```

## 质量统计表路径

```text
data_WLASL300/tables/mediapipe_quality_report.csv
```

本轮已生成该表。

## 失败记录表路径

```text
data_WLASL300/tables/mediapipe_failed.csv
```

本轮已生成该表。

## PCA / t-SNE 输出

输出目录：

```text
data_WLASL300/landmarks_raw/embedding_plots/
```

生成文件：

```text
embedding_coordinates.csv
embedding_summary.csv
gloss_label_map.csv
signer_label_map.csv
pca_by_gloss.png
pca_by_signer.png
tsne_by_gloss.png
tsne_by_signer.png
```

降维样本数量：

```text
1461
```

覆盖 gloss 数量：

```text
300
```

覆盖 signer 数量：

```text
46
```

## 运行命令

默认运行命令：

```bash
bash MediaPipe_Holistic/run_extract_wlasl300.sh
```

等价显式命令：

```bash
python MediaPipe_Holistic/extract_wlasl300_mediapipe_raw.py \
  --video-root data_WLASL300/videos \
  --output-root data_WLASL300/landmarks_raw \
  --table-root data_WLASL300/tables
```

可选参数：

```text
--overwrite
--max-videos N
--num-workers N
```

本轮实际使用的提取命令：

```bash
source /home/lyx/miniconda3/etc/profile.d/conda.sh
conda activate SL_interuption
MPLCONFIGDIR=/tmp python MediaPipe_Holistic/extract_wlasl300_mediapipe_raw.py \
  --video-root data_WLASL300/videos \
  --output-root data_WLASL300/landmarks_raw \
  --table-root data_WLASL300/tables \
  --num-workers 4
```

本轮实际使用的可视化命令：

```bash
source /home/lyx/miniconda3/etc/profile.d/conda.sh
conda activate SL_interuption
MPLCONFIGDIR=/tmp python MediaPipe_Holistic/plot_wlasl300_landmark_embeddings.py \
  --landmark-root data_WLASL300/landmarks_raw \
  --quality-csv data_WLASL300/tables/mediapipe_quality_report.csv \
  --metadata-json data_WLASL300/metadata/WLASL300_v0.3.json \
  --output-dir data_WLASL300/landmarks_raw/embedding_plots
```
