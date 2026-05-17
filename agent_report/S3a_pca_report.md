# S3a PCA 可视化诊断报告

## 1. 使用的 S3_base Checkpoint

| 项目 | 值 |
|------|-----|
| checkpoint 路径 | `S3_train/checkpoints/S3_base_best.pth` |
| checkpoint epoch | 28 |
| S3_base metrics 路径 | `S3_train/results/S3_base_metrics.json` |
| S3_base train accuracy | 0.9257 |
| S3_base val accuracy | 0.7431 |
| S3_base test accuracy | 0.7068 |
| S3_base train loss | 0.2529 |
| S3_base val loss | 1.1140 |
| S3_base test loss | 1.3894 |

## 2. 数据与 Split

| 项目 | Train | Val | Test |
|------|-------|-----|------|
| CSV 路径 | `S3_train/splits/train.csv` | `S3_train/splits/val.csv` | `S3_train/splits/test.csv` |
| 样本数 | 24,088 | 2,908 | 2,640 |
| Signer 数量 | 17 | 2 | 2 |
| Gloss 数量 | 80 | 80 | 80 |

**Signer 交集检查结果**：train ∩ val、train ∩ test、val ∩ test 均为空集。三个 split 之间无 signer 重叠。Split 完全复用 S3 阶段产出，未重新划分。

## 3. 提取的 Embedding

| Embedding 名称 | Shape | 样本数 | Masked Pooling | 跳过样本 |
|---------------|-------|--------|---------------|---------|
| cnn_output_pooled | (N, 256) | Train 24088 / Val 2908 / Test 2640 | 是（frame mask temporal mean pooling） | 0 |
| transformer_output_pooled | (N, 256) | 同上 | 是（frame mask temporal mean pooling） | 0 |
| final_embedding | (N, 256) | 同上 | 否（模型已做 masked pooling + dropout） | 0 |

所有样本 frame mask 均有效，无跳过样本。

## 4. PCA 统计

PCA 仅在 train split 上 fit，然后 transform train/val/test。

| Embedding | PC1 Var Ratio | PC2 Var Ratio | PC1+PC2 Sum |
|-----------|---------------|---------------|-------------|
| cnn_output_pooled | 0.1921 | 0.0908 | 0.2829 |
| transformer_output_pooled | 0.0574 | 0.0521 | 0.1095 |
| final_embedding | 0.0574 | 0.0521 | 0.1095 |

- CNN 层：前两个主成分解释了 28.3% 的方差，信息较集中。
- Transformer 层和 Final Embedding：前两个主成分仅解释 11.0% 的方差，说明 embedding 中的信号在 256 维空间中分布更广，2D PCA 只能捕捉一小部分结构。
- transformer_output_pooled 和 final_embedding 的 PCA 统计完全一致（final_embedding 仅多了一层 dropout，在 eval 模式下无影响）。

### PCA 聚类质量（gloss vs signer）

使用 `1 - within_class_variance / total_variance` 作为聚类质量指标（越高越好）：

| Embedding | Split | Gloss 聚类 | Signer 聚类 |
|-----------|-------|-----------|------------|
| cnn_output_pooled | train | 0.2569 | 0.0505 |
| cnn_output_pooled | val | 0.3902 | 0.0162 |
| cnn_output_pooled | test | 0.3986 | 0.0106 |
| transformer_output_pooled | train | **0.8007** | 0.0081 |
| transformer_output_pooled | val | **0.7854** | 0.0066 |
| transformer_output_pooled | test | **0.7823** | 0.0057 |
| final_embedding | train | **0.8007** | 0.0081 |
| final_embedding | val | **0.7854** | 0.0066 |
| final_embedding | test | **0.7823** | 0.0057 |

## 5. PCA 图像索引

所有图像保存在 `S3a_pca/figures/` 下。

### 单图（18 张）

- `cnn_output_pooled_train_pca_gloss.png`
- `cnn_output_pooled_train_pca_signer.png`
- `cnn_output_pooled_val_pca_gloss.png`
- `cnn_output_pooled_val_pca_signer.png`
- `cnn_output_pooled_test_pca_gloss.png`
- `cnn_output_pooled_test_pca_signer.png`
- `transformer_output_pooled_train_pca_gloss.png`
- `transformer_output_pooled_train_pca_signer.png`
- `transformer_output_pooled_val_pca_gloss.png`
- `transformer_output_pooled_val_pca_signer.png`
- `transformer_output_pooled_test_pca_gloss.png`
- `transformer_output_pooled_test_pca_signer.png`
- `final_embedding_train_pca_gloss.png`
- `final_embedding_train_pca_signer.png`
- `final_embedding_val_pca_gloss.png`
- `final_embedding_val_pca_signer.png`
- `final_embedding_test_pca_gloss.png`
- `final_embedding_test_pca_signer.png`

### Grid 图（3 张）

- `cnn_output_pooled_pca_grid.png`
- `transformer_output_pooled_pca_grid.png`
- `final_embedding_pca_grid.png`

注：gloss 共计 80 类，每张单图不显示完整 legend（避免遮挡）。颜色映射在全部图中保持一致（同一 gloss/signer 在所有图中使用相同颜色）。

## 6. 客观观察结论

### 6.1 核心问题回答

**S3_base 的特征空间主要由 gloss 结构主导，而非 signer 结构。**

在 PCA 2D 投影空间（前两个主成分）中：

1. **Gloss 结构**：Transformer 层和 Final Embedding 层的 gloss 聚类质量达到 0.80（train），val 和 test 上略降至 0.78，但仍保持强聚类。说明模型在 256 维 embedding 中学习了清晰的 gloss 语义结构，即使 PCA 只捕捉了 11% 的方差，gloss 聚类信号已经非常明显。

2. **Signer 结构**：所有层的 signer 聚类质量均接近 0（0.005–0.051），在 PCA 前两个主成分中几乎不可见。CNN 层有微弱的 signer 信号（0.05），经过 Transformer 后基本消失（0.008）。说明 signer 信息即使存在于 embedding 中，也不在最大方差方向上。

### 6.2 从 CNN 到 Transformer 的变化趋势

- CNN 层：gloss 聚类 0.26，signer 聚类 0.05。CNN 提取的特征以局部时序模式为主，gloss 和 signer 信号都较弱。
- Transformer 层：gloss 聚类跃升至 0.80，signer 聚类降至 0.008。Transformer 的自注意力机制有效聚合了时序信息，强化了 gloss 语义结构，同时抑制了 signer 相关的方差方向。
- 这一趋势在三层之间是单调的：CNN → Transformer → Final Embedding，gloss 结构持续增强。

### 6.3 Train / Val / Test 差异

- Train 的 gloss 聚类（0.80）略高于 val（0.79）和 test（0.78），与 S3_base 的 train-val gap（92.6% vs 74.3% accuracy）一致。
- Val 和 test 的 gloss 聚类程度相近（0.785 vs 0.782），说明模型在未见过的 signer 上仍能维持 gloss 结构，但略有退化。
- Val 和 test 各只有 2 个 signer，signer 聚类指标不可靠（仅 2 个 signer 之间的分离受 PCA 投影方向影响很大）。

### 6.4 PCA 解释限制（必须说明）

- **PCA 只展示最大线性方差方向上的二维投影。** 当前 PCA 仅解释 11% 的总方差（Transformer/Final），剩余 89% 的方差方向中可能包含额外的 gloss 或 signer 信息。
- **PCA 中不成簇不能证明模型没有学到有效模式。** 高维流形的局部结构在低维投影中可能丢失。
- **PCA 中 signer 不明显也不能证明 embedding 中不存在 signer 信息。** Signer 信息可能存在于低方差方向，或者以非线性方式编码在 embedding 中。定量验证 signer 信息需要 signer classifier probe。
- Signer 着色仅用于观察同一 split 内不同 signer 的分布结构。由于 train/val/test 的 signer 互不重叠，不能把 val/test 的某个颜色解释为 train 中同一个 signer。

## 7. 后续建议

基于 PCA 观察结果：

1. **Gloss 结构明显强于 signer 结构**（gloss 聚类 0.80 vs signer 聚类 0.008 in Transformer layer），建议**先保留 S3_base backbone 作为 baseline**。

2. 虽然 PCA 中 signer 信号微弱，但 train-val gap（92.6% → 74.3%）和 val-test gap（74.3% → 70.7%）仍然明显，说明 signer 偏移影响实际分类性能。建议下一步进行 **signer classifier probe** 定量测量 embedding 中残留的 signer 信息量。

3. 如果 signer probe 确认 signer 信息显著，可以进一步实验 **S3b: GRL/signer adversarial** 或 **ArcFace/contrastive loss** 来解耦 signer。

4. 如果 signer probe 结果显示 signer 信息已经很弱，train-val gap 可能主要来自训练数据量或 gloss 内部多样性不足（当前仅 17 训练 signers），建议考虑数据增强或收集更多 signer 数据。

## 8. 输出文件清单

| 类型 | 路径 |
|------|------|
| Embedding 文件 (9 个) | `S3a_pca/embeddings/*.npz` |
| PCA 统计 | `S3a_pca/results/pca_summary.json` |
| PCA 坐标 | `S3a_pca/results/pca_coordinates.csv` |
| PCA 单图 (18 张) | `S3a_pca/figures/*_pca_gloss.png`, `*_pca_signer.png` |
| PCA Grid 图 (3 张) | `S3a_pca/figures/*_pca_grid.png` |
| 报告 | `S3a_pca/reports/S3a_pca_report.md` |
| 代码 | `S3a_pca/src/extract_embeddings.py`, `run_pca.py`, `plot_pca.py`, `utils.py` |
