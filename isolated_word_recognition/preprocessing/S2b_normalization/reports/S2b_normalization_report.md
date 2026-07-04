# S2b Geometry Normalization Report

## 1. Input Data

本阶段输入来自 S2a processed `./data/S2a_duration/processed/selected_signs_T64`。

- 输入样本数：31724
- 每个 `.npz` 包含 `sequence` [64, 124, 3]、`valid_mask`、`observed_support_mask`、`gap_interpolated_mask`
- S2a 输入完整性检查：全部通过，无错误。
- 数据来自 21 个 participant（signer），每个样本已由 S2a 统一到固定 64 帧。

## 2. 方法

实现 Robust Shoulder Anchor Normalization：

1. 使用 left shoulder (index 42) 和 right shoulder (index 43) 计算每帧 shoulder center 和 shoulder width。
2. 肩点有效性由 S2a `valid_mask` 判定，而非 `np.isfinite`（S2a 已将无效点坐标填为 `[0, 0, 0]`）。
3. 使用 median + MAD 对 shoulder width、shoulder center x/y、shoulder center jump 进行离群检测（threshold=3.5）。
4. 使用可靠帧（非离群且双肩 valid）的 median shoulder center 和 median shoulder width 作为序列级 ref_center 与 ref_width。
5. 将同一组 ref_center / ref_width 应用于整段序列的所有帧和所有点。
6. 离群帧仅不参与参数估计，不删除、不单独归一化。
7. 仅对 `valid_mask == 1` 的点执行归一化；`valid_mask == 0` 的点保持 `[0, 0, 0]`。
8. Fallback 规则：若 keep_mask 帧数 < min_kept_frames(3)，使用所有 finite shoulder frames；若无任何有效肩帧，标记 anchor_valid=False。

归一化公式：
- `P_norm[t, v, x/y] = (P[t, v, x/y] - ref_center[x/y]) / ref_width`
- `P_norm[t, v, z] = P[t, v, z] / ref_width`

## 3. 输出文件

### Processed 数据
- `./data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/train.csv`
- `./data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/sequences/<participant_id>/<sequence_id>.npz` (31724 个)

### Quality Reports
- `./data/S2b_normalization/tables/normalization_quality_report.csv`
- `./data/S2b_normalization/tables/shoulder_anchor_stats.csv`
- `./data/S2b_normalization/tables/low_quality_anchor_samples.csv`

### Metrics
- `./data/S2b_normalization/tables/comparison_metrics.csv`
- `./data/S2b_normalization/tables/same_gloss_diff_signer_pairs_n1.csv`
- `./data/S2b_normalization/tables/diff_gloss_nearest_pairs_n1.csv`

### Figures
- `./data/S2b_normalization/figures/pca_gloss.png` — N0 vs N1 PCA by gloss
- `./data/S2b_normalization/figures/pca_signer.png` — N0 vs N1 PCA by signer
- `./data/S2b_normalization/figures/pca_shoulder_outlier_ratio.png` — PCA by shoulder_outlier_ratio
- `./data/S2b_normalization/figures/pca_ref_width.png` — PCA by ref_width
- `./data/S2b_normalization/figures/pca_by_gloss.png` — N1 PCA by gloss
- `./data/S2b_normalization/figures/pca_by_signer.png` — N1 PCA by signer
- `./data/S2b_normalization/figures/tsne_gloss.png` — N0 vs N1 t-SNE by gloss
- `./data/S2b_normalization/figures/tsne_signer.png` — N0 vs N1 t-SNE by signer
- `./data/S2b_normalization/figures/tsne_shoulder_outlier_ratio.png`
- `./data/S2b_normalization/figures/tsne_ref_width.png`
- `./data/S2b_normalization/figures/tsne_by_gloss.png` — N1 t-SNE by gloss
- `./data/S2b_normalization/figures/tsne_by_signer.png` — N1 t-SNE by signer
- `./data/S2b_normalization/figures/normalization_comparison_metrics.png`
- `./data/S2b_normalization/figures/embedding_results_n1.npz`
- `./data/S2b_normalization/figures/same_gloss_cross_signer_after_norm/<gloss>/<gloss>_wrist_trajectories.png` (7 个 gloss)

## 4. 质量统计

| 指标 | 值 |
|---|---|
| 总样本数 | 31724 |
| Anchor valid | 31724 (100.0%) |
| Normalization applied | 31724 (100.0%) |
| Fallback used | 0 (0.0%) |
| Low quality anchor | 0 (0.0%) |
| Median ref_width | 0.5634 |
| 处理错误 | 0 |

所有样本的肩点均有效，无需 fallback。ref_width 分布正常，未发现异常尺度样本。

## 5. 可视化结果

### PCA 对比

N0 (S2a only) 与 N1 (S2b normalized) 的 PCA 对比显示：

- **PCA by gloss**：N0 和 N1 的 gloss 类别均高度混杂，N1 后类别混杂程度相近，gloss 结构尚未自然形成。
- **PCA by signer**：N0 中可观察到局部 signer 聚集；N1 后 signer 聚集有所分散，但 signer 结构仍明显。
- **PCA by ref_width**：N1 的 PC1 与 ref_width 的相关系数为 0.22，说明归一化后 scale 差异仍对主成分有一定贡献，但相比 N0 已减弱。
- **PCA by shoulder_outlier_ratio**：与主成分相关性较低（PC1 corr=-0.046）。

### t-SNE 对比

t-SNE 显示 pattern 与 PCA 一致：N1 后 signer 聚集减弱但未消除，gloss 结构改善有限。

### Cross-signer Trajectories

对 awake、balloon、bee、blow、brother、brown、bye 7 个 gloss 绘制了归一化后不同 signer 的手腕 / 手中心 x/y 轨迹图。归一化后不同 signer 的绝对坐标范围趋于一致，手部轨迹保留了个体差异。

## 6. 定量结果

| 指标 | N0 (S2a only) | N1 (S2b normalized) | 变化 |
|---|---|---|---|
| gloss_silhouette | -0.0948 | -0.1015 | -0.0067 |
| signer_silhouette | 0.0102 | -0.0177 | -0.0279 |
| nn_same_gloss_ratio | 0.0824 | 0.1141 | +0.0317 |
| nn_same_signer_ratio | 0.6873 | 0.6257 | -0.0616 |
| intra_gloss_distance | 197.87 | 192.89 | -4.97 |
| inter_gloss_distance | 39.10 | 48.05 | +8.95 |
| intra_signer_distance | 138.69 | 154.82 | +16.13 |
| inter_signer_distance | 143.92 | 124.42 | -19.50 |
| pc1_corr_ref_width | -0.2361 | 0.2200 | +0.4561 |
| pc1_corr_shoulder_outlier_ratio | 0.0843 | -0.0463 | -0.1306 |

### 核心判断

1. **nn_same_signer_ratio 从 0.6873 降至 0.6257**：signer 结构被削弱。归一化前，近 69% 的最近邻来自同一 signer；归一化后降至 63%，说明 signer 相关的空间偏差被部分消除。

2. **nn_same_gloss_ratio 从 0.0824 升至 0.1141**：gloss 局部邻近结构改善，相对提升约 38%。

3. **signer_silhouette 从 0.0102 降至 -0.0177**：signer 可分性变为负值，说明 signer 的聚类结构被明显削弱。

4. **inter_signer_distance 下降（143.92→124.42）**：不同 signer 的样本在特征空间中更加接近，signer 间距离缩小。

5. **signer 结构仍明显**：nn_same_signer_ratio 仍高达 0.63，signer 仍是主导最近邻的因素。说明仅靠 shoulder anchor normalization 不足以完全消除 signer 信息，还存在其他 geometry / style / missingness 因素。

## 7. 阶段性结论

本阶段在 S2a duration 统一后的 fixed-length sequence 基础上，实现了 Robust Shoulder Anchor Normalization。该方法从每个样本中提取左右肩点，计算每帧 shoulder center 和 shoulder width，使用 median + MAD 进行离群检测，随后使用可靠肩点帧的 median 估计序列级 ref_center 与 ref_width，对整段序列执行统一平移与尺度归一化。

定量结果表明：geometry normalization 有效削弱了 signer 结构（nn_same_signer_ratio -6.2%，signer_silhouette 转负），同时改善了 gloss 局部邻近关系（nn_same_gloss_ratio +3.2%）。但 signer 信息仍然在特征空间中占主导地位（nn_same_signer_ratio 仍为 0.63），说明在平移和整体尺度之外，仍有其他 signer 相关因素（如身体比例、手部形状、missingness pattern 等）需要进一步建模或消除。

## 8. 后续任务

- S2c: missingness / mask pattern analysis — 分析不同 signer 的缺失模式差异及其对 embedding 的影响。
- 相对几何特征构造（如 hand-relative-to-shoulder、hand-relative-to-face），进一步削弱绝对位置信息。
- 在训练中引入 signer-invariant 学习目标（如 adversarial signer classifier、contrastive learning）。
