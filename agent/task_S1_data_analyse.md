# task_S1.md

# S1 - Selected Landmark Data Distribution & Signer Analysis

## Objective

分析当前手语数据集的真实分布特性，输入固定为刚提取的 124 点 landmark 子集：

```text
./data/selected-signs
```

分析工程目录和输出目录统一放到：

```text
./data/S1_data_analyse
```

本任务只做数据层分析和可视化。

重点分析：

- signer style bias
- intra-class variance
- gloss overlap in raw landmark feature space
- duration bias
- signer imbalance

核心目标：

> 判断 124 点 landmark 数据本身是否存在强 signer/domain 分布差异，以及这些差异是否可能影响后续识别任务。

---

# Input Data

## Dataset

使用：

```text
./data/selected-signs
```

目录结构应保持：

```text
selected-signs/
  train.csv
  train_landmark_files/
    <participant_id>/
      <sequence_id>.parquet
```

每个 parquet 包含字段：

```text
frame
row_id
type
landmark_index
x
y
z
```

每帧只包含 124 个 landmark：

- left_hand: 21
- right_hand: 21
- pose shoulder/elbow/wrist: 6
- face lips/eyes/nose: 76

---

# Output Directory

所有 S1 工程文件、统计表、图片、动画、日志和报告都放到：

```text
./data/S1_data_analyse
```

建议结构：

```text
S1_data_analyse/
  README.md
  src/
  configs/
  logs/
  figures/
    same_gloss_cross_signer/
    gloss_overlap/
    intra_class_variance/
    duration/
    signer_imbalance/
    signer_clustering/
    normalization_sensitivity/
  tables/
  reports/
```

要求：

- S1 相关脚本、配置、临时中间表、日志、最终图像和最终报告都必须写入 `./data/S1_data_analyse`。
- 任务说明文件本身仍保留在 `./agent`，不要移动。
- 不要把 S1 分析产物写回 `./agent` 或 `./data/selected-signs`。

---

# Part 1 - Same Gloss Across Different Signers

## Goal

观察同一个 gloss 在不同 signer 之间是否具有一致的 motion pattern。

重点验证：

- signer 风格差异是否明显大于 gloss 内语义一致性
- 同 gloss 是否被不同 signer 分裂成不同运动风格
- 124 点 landmark 是否保留足够稳定的手部、手臂、嘴眼鼻运动模式

---

## Tasks

### 1.1 抽取同 gloss 的多个 signer 样本

对于高频 gloss：

- 选择 5-10 个不同 signer
- 每个 signer 选择 1-3 个 sample
- 优先选择跨 signer 覆盖较好的 gloss

输出样本清单：

```text
./data/S1_data_analyse/tables/same_gloss_cross_signer_samples.csv
```

---

### 1.2 可视化内容

由于数据集中没有原始视频，只做 landmark 可视化：

- skeleton/landmark animation
- per-frame landmark sequence plot
- hand trajectory plot
- wrist/elbow/shoulder trajectory plot
- mouth/eye/nose trajectory plot
- motion energy curve

可视化时统一：

- 坐标归一化方式
- 帧序列采样方式
- 画布范围
- signer 和 gloss 的颜色/标记编码

---

## Observation Focus

### Spatial Style

- 手部位置偏移
- 左右手使用差异
- motion amplitude
- shoulder/elbow/wrist posture
- signer body scale
- face landmark 位置差异

---

### Temporal Style

- 动作速度
- duration
- pause/hold
- acceleration pattern
- motion energy peak timing

---

### Semantic Consistency

观察不同 signer 是否仍然保留：

- 相同 motion trend
- 相同关键 transition
- 相同 trajectory direction
- 相似 hand-to-face / hand-to-body relationship

---

## Expected Outcome

需要回答：

### Q1

同 gloss 在不同 signer 之间是否 visually consistent，还是 signer-dominant。

### Q2

哪些 gloss 的跨 signer 差异最大，哪些 gloss 的动作模式最稳定。

---

# Part 2 - Raw Feature Gloss Overlap Analysis

## Goal

直接从 124 点 landmark 序列中构建 raw feature，观察不同 gloss 在数据空间中是否天然重叠。

---

## Tasks

### 2.1 构建 raw sequence features

可使用以下数据特征：

- normalized landmark coordinates
- hand center trajectory
- wrist/elbow/shoulder trajectory
- face-relative hand position
- velocity
- acceleration
- motion energy
- duration

每个 sample 输出一个固定长度或统计型 feature vector。

---

### 2.2 寻找 raw feature hard pairs

基于 raw feature 距离寻找候选 overlap pairs：

- class centroid distance
- nearest-neighbor cross-gloss ratio
- intra-class distance vs inter-class distance
- cosine / euclidean / DTW-like sequence distance

输出：

```text
./data/S1_data_analyse/tables/raw_feature_overlap_pairs.csv
```

---

### 2.3 Raw-data Visualization

对于高 overlap gloss pair：

- 展示两个 gloss 的 trajectory overlay
- 展示 signer 分布
- 展示 temporal evolution
- 展示 frame-level landmark similarity

---

## Observation Focus

### Frame-level Similarity

单帧姿态是否接近。

### Sequence-level Similarity

motion trajectory 是否接近。

### Distinguishable Temporal Cue

是否存在可区分的：

- movement direction
- speed
- transition timing
- hold duration
- hand-to-face relationship

---

## Expected Outcome

需要回答：

### Q1

哪些 gloss pair 在 raw landmark feature space 中天然接近或重叠。

### Q2

这些 overlap 是由手型相似、轨迹相似、duration 相似，还是 signer 分布相似造成。

---

# Part 3 - Gloss Intra-class Variance

## Goal

分析同一个 gloss 内部 variance 是否过大，以及 variance 是否主要来自 signer 差异。

---

## Tasks

### 3.1 统计同 gloss 的 variance

统计：

- trajectory variance
- duration variance
- signer variance
- pose variance
- hand motion variance
- face-related landmark variance

输出：

```text
./data/S1_data_analyse/tables/intra_class_variance.csv
```

---

### 3.2 可视化 intra-class distribution

基于 raw feature vector 做降维可视化：

- PCA
- UMAP
- t-SNE

颜色：

- gloss

marker 或 subplot：

- signer

输出到：

```text
./data/S1_data_analyse/figures/intra_class_variance/
```

---

## Observation Focus

### 理想情况

同 gloss 样本在 raw feature space 中相对集中。

### 危险情况

同 gloss 被 signer 分裂成多个 cluster。

---

## Expected Outcome

需要回答：

### Q1

同 gloss 的类内距离是否经常大于相近 gloss 的类间距离。

### Q2

哪些 gloss 的类内 variance 最大，是否与 signer 数量、duration 或动作幅度相关。

---

# Part 4 - Duration Distribution Analysis

## Goal

分析 duration 是否与 gloss 或 signer 强相关。

---

## Tasks

### 4.1 统计每个 gloss 的 duration

统计：

- mean
- std
- min/max
- median
- percentile

输出：

```text
./data/S1_data_analyse/tables/gloss_duration_stats.csv
```

---

### 4.2 分 signer 统计 duration

例如：

| Gloss | Signer | Mean Duration | Std Duration | #Samples |
|---|---|---:|---:|---:|

输出：

```text
./data/S1_data_analyse/tables/gloss_signer_duration_stats.csv
```

---

## Visualization

输出：

- duration histogram by gloss
- duration boxplot by signer
- gloss-signer duration heatmap
- duration vs sample count scatter

---

## Observation Focus

### Signer-duration Coupling

观察是否存在某些 signer 系统性更快或更慢。

### Gloss-duration Bias

观察是否存在某些 gloss 的 duration 极稳定，或某些 gloss 的 duration 分布明显偏离其他 gloss。

---

## Expected Outcome

需要回答：

### Q1

duration 是否携带强 signer 信息。

### Q2

duration 是否携带强 gloss 信息。

---

# Part 5 - Signer Imbalance Analysis

## Goal

检查是否存在 gloss 与 signer 强绑定，以及 signer 覆盖是否不均衡。

---

## Tasks

### 5.1 统计 gloss coverage

每个 gloss 统计：

- signer 数量
- sample 数量
- per-signer sample count
- signer entropy

输出：

```text
./data/S1_data_analyse/tables/gloss_signer_coverage.csv
```

---

### 5.2 统计 signer coverage

每个 signer 统计：

- gloss 数量
- sample 数量
- mean duration
- top gloss list

输出：

```text
./data/S1_data_analyse/tables/signer_coverage.csv
```

---

## Visualization

输出：

- gloss x signer sample-count heatmap
- per-gloss signer count histogram
- per-signer sample count barplot
- low-coverage gloss list

---

## Observation Focus

### 危险 gloss

重点寻找：

- sample 很少
- signer 很少
- signer entropy 很低
- 几乎由单个 signer 提供

---

## Expected Outcome

需要回答：

### Q1

哪些 gloss 与 signer identity 强绑定。

### Q2

哪些 gloss 后续需要重点关注数据不均衡、增强或重采样。

---

# Part 6 - Signer Clustering Analysis

## Goal

分析 124 点 landmark 的 raw feature 是否自然按 signer 聚类。

该部分只使用数据特征，不使用任何训练结果。目标是判断 signer style 是否在坐标、运动幅度、节奏、手臂姿态或面部参考点中形成稳定可分的分布。

---

## Tasks

### 6.1 构建 signer-level features

从每个 sample 提取 raw feature，并聚合到 signer 级别：

- mean landmark position
- hand center statistics
- shoulder/elbow/wrist posture statistics
- hand-to-face distance statistics
- motion amplitude
- velocity / acceleration statistics
- duration statistics
- left/right hand usage statistics

输出：

```text
./data/S1_data_analyse/tables/signer_feature_summary.csv
```

---

### 6.2 Sample-level signer clustering

基于 sample-level raw feature 做降维和聚类：

- PCA
- UMAP
- t-SNE
- hierarchical clustering
- k-means / density-based clustering

颜色：

- signer

marker 或 subplot：

- gloss

输出到：

```text
./data/S1_data_analyse/figures/signer_clustering/
```

---

### 6.3 Quantitative Metrics

统计：

- silhouette score by signer
- intra-signer distance
- inter-signer distance
- nearest-neighbor same-signer ratio
- signer cluster purity
- per-gloss signer separability

输出：

```text
./data/S1_data_analyse/tables/signer_clustering_metrics.csv
```

---

## Observation Focus

### Strong Signer Clustering

如果样本在 raw feature space 中明显按 signer 聚类，需要进一步观察是由哪些因素驱动：

- body scale
- shoulder width
- signing speed
- hand motion amplitude
- face-relative hand position
- left/right hand preference

### Gloss vs Signer Structure

观察同一 gloss 是否被 signer 分开，或不同 gloss 是否因为同一 signer 的风格而靠近。

---

## Expected Outcome

需要回答：

### Q1

124 点 raw feature 是否携带强 signer identity。

### Q2

signer clustering 主要来自静态姿态差异、运动差异、duration 差异，还是归一化不足。

---

# Part 7 - Motion Normalization Sensitivity

## Goal

比较不同 motion normalization 策略对数据分布、signer clustering、gloss overlap 和 intra-class variance 的影响。

该部分用于判断前面分析结论是否依赖某一种归一化方式。

---

## Normalization Variants

至少比较以下变体：

### N0 - Raw Coordinates

直接使用原始 x/y/z 坐标，不做额外归一化。

### N1 - Shoulder-centered

以左右肩中心作为坐标原点。

### N2 - Shoulder-scale Normalized

以左右肩距离或肩肘尺度作为 scale，对坐标做尺度归一化。

### N3 - Wrist/Hand Relative

手部点转为相对于 wrist 或 hand center 的局部坐标，同时保留 wrist trajectory。

### N4 - Face-relative Motion

手部和手臂点转为相对于 nose/mouth/eye reference 的位置关系，用于观察 face-relative cue 是否稳定。

### N5 - Temporal Resampling

将不同 duration 的序列重采样到固定长度，比较 duration 保留与 duration 去除后的分布差异。

---

## Tasks

### 7.1 Feature Recompute Under Each Normalization

对每种 normalization 重新计算 sample-level raw feature：

- position statistics
- trajectory statistics
- velocity / acceleration
- motion energy
- hand-to-face distance
- duration or resampled temporal statistics

输出：

```text
./data/S1_data_analyse/tables/normalization_feature_summary.csv
```

---

### 7.2 Sensitivity Metrics

对每种 normalization 统计：

- intra-class distance
- inter-class distance
- intra/inter distance ratio
- nearest-neighbor same-gloss ratio
- nearest-neighbor same-signer ratio
- signer clustering score
- gloss overlap pair stability

输出：

```text
./data/S1_data_analyse/tables/normalization_sensitivity_metrics.csv
```

---

### 7.3 Visualization

每种 normalization 输出同一组可视化，便于对比：

- PCA / UMAP scatter by gloss
- PCA / UMAP scatter by signer
- selected gloss trajectory overlay
- selected signer trajectory overlay
- intra/inter distance distribution
- nearest-neighbor label distribution

输出到：

```text
./data/S1_data_analyse/figures/normalization_sensitivity/
```

---

## Observation Focus

### Stability

观察哪些结论在不同 normalization 下稳定存在：

- signer clustering 是否仍然明显
- hard overlap gloss pair 是否仍然接近
- duration 去除后 gloss 分布是否变化
- shoulder-scale normalization 是否减少 signer body-scale bias

### Failure Cases

观察哪些 normalization 会破坏有用信息：

- 过度去除 global motion
- 丢失 hand-to-face relationship
- 丢失 left/right hand interaction
- 使短动作和长动作不可比较

---

## Expected Outcome

需要回答：

### Q1

哪种 normalization 最能降低 signer bias，同时保留 gloss motion pattern。

### Q2

前面各部分的结论是否对 normalization 敏感。

### Q3

后续数据处理应默认采用哪种 normalization，以及哪些 feature 应保留原始尺度或相对尺度。

---

# Final Deliverables

最终输出到：

```text
./data/S1_data_analyse
```

---

## 1. Visualization Report

包括：

- same gloss cross-signer visualization
- raw feature gloss overlap visualization
- intra-class variance visualization
- duration visualization
- signer imbalance visualization
- signer clustering visualization
- normalization sensitivity visualization

---

## 2. Statistical Tables

包括：

- same_gloss_cross_signer_samples.csv
- raw_feature_overlap_pairs.csv
- intra_class_variance.csv
- gloss_duration_stats.csv
- gloss_signer_duration_stats.csv
- gloss_signer_coverage.csv
- signer_coverage.csv
- signer_feature_summary.csv
- signer_clustering_metrics.csv
- normalization_feature_summary.csv
- normalization_sensitivity_metrics.csv

---

## 3. Final Report

报告路径：

```text
./data/S1_data_analyse/reports/S1_data_distribution_report.md
```

最终需要明确回答：

- 124 点 selected landmark 是否足够稳定地表达 gloss 动作模式
- 数据中是否存在明显 signer style bias
- 哪些 gloss 跨 signer 最不稳定
- 哪些 gloss pair 在 raw feature space 中天然接近
- duration 是否与 gloss 或 signer 强相关
- signer imbalance 是否严重
- raw feature 是否存在明显 signer clustering
- 哪种 motion normalization 能降低 signer bias 且保留 gloss motion pattern
- 前述数据分布结论是否对 normalization 敏感
- 后续数据处理应重点关注哪些 gloss / signer / feature type

---

# Priority

优先级：

1. Same gloss cross-signer visualization
2. Signer clustering analysis
3. Motion normalization sensitivity
4. Signer imbalance analysis
5. Duration distribution analysis
6. Gloss intra-class variance
7. Raw feature gloss overlap analysis
