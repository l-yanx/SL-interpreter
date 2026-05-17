# S3b Signer Probe 诊断报告

## 1. 使用的数据和 Embedding

| 项目 | 值 |
|------|-----|
| 是否复用 S3a embedding | 是 |
| Embedding 来源 | `S3a_pca/embeddings/*.npz`（9 个文件） |
| npz_path 字段 | 未包含（S3b 不依赖原始 .npz 路径） |
| 每类 embedding shape | (N, 256) |
| 总样本数 | 29,636 |
| Signer 数量 | 21 |
| S3_base checkpoint | `S3_train/checkpoints/S3_base_best.pth` (epoch 28) |

## 2. Probe Split 信息

### 2.1 基本信息

| 项目 | Probe Train | Probe Val | Probe Test |
|------|------------|-----------|------------|
| 样本数 | 23,730 | 2,953 | 2,953 |
| Signer 数量 | 21 | 21 | 21 |
| 划分比例 | 80% | 10% | 10% |

- Seed: 42
- 划分方式：每个 signer 内部 8:1:1 随机划分
- 剔除 signer: 无（所有 21 个 signer 样本数均 >= 10）
- 所有 probe_val / probe_test 的 signer 均在 probe_train 中出现

### 2.2 Baseline 准确率

| 基线 | 值 |
|------|-----|
| Random baseline (1/21) | 0.0476 |
| Majority baseline | 0.0532 |

注：majority baseline 极低（5.3%），说明 signer 分布在 probe_test 中非常均衡。

### 2.3 Signer 和 Gloss 覆盖

每个 signer 的样本数和 gloss 覆盖数详见 `S3b_signer_probe/splits/probe_split_summary.json` 中的 `signer_split_stats` 和 `gloss_stats` 字段。

每个 probe split 的整体 gloss 分布见 `gloss_distribution` 字段，三个 split 的 gloss 分布高度一致（均来自同一全量数据集的 8:1:1 随机划分）。

## 3. Probe 模型与训练设置

| 参数 | Linear Probe | MLP Probe |
|------|-------------|-----------|
| 输入维度 | 256 | 256 |
| 输出维度 | 21 (num_signers) | 21 |
| Hidden dim | — | 256 |
| 参数量 | 5,397 | 71,189 |
| 激活函数 | — | GELU |
| Dropout | — | 0.2 |

统一训练设置：

| 参数 | 值 |
|------|-----|
| Optimizer | AdamW |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| Batch size | 256 |
| Max epochs | 100 |
| Early stopping | val_accuracy, max, patience=15 |
| Loss | CrossEntropyLoss |
| Class weight | None |
| Device | Auto (cuda if available else cpu) |
| Seed | 42 |

## 4. 结果对比

| Embedding | Probe | Train Acc | Val Acc | Test Acc | Best Epoch | Norm. Test Acc |
|-----------|-------|-----------|---------|----------|------------|---------------|
| cnn_output_pooled | linear | 0.8330 | 0.8222 | **0.8212** | 96 | 17.25× |
| cnn_output_pooled | mlp | 0.9910 | 0.9059 | **0.9055** | 99 | 19.02× |
| transformer_output_pooled | linear | 0.5538 | 0.5056 | **0.5052** | 98 | 10.61× |
| transformer_output_pooled | mlp | 0.9576 | 0.7619 | **0.7650** | 89 | 16.06× |
| final_embedding | linear | 0.5538 | 0.5056 | **0.5052** | 98 | 10.61× |
| final_embedding | mlp | 0.9576 | 0.7619 | **0.7650** | 89 | 16.06× |

注：transformer_output_pooled 和 final_embedding 的 probe 结果完全一致（final_embedding 仅在 eval 模式下多了一层 dropout，对特征无影响）。

## 5. 可视化文件索引

| 图像 | 路径 |
|------|------|
| CNN Linear CM | `figures/cnn_output_pooled_linear_probe_confusion_matrix.png` |
| CNN MLP CM | `figures/cnn_output_pooled_mlp_probe_confusion_matrix.png` |
| Transformer Linear CM | `figures/transformer_output_pooled_linear_probe_confusion_matrix.png` |
| Transformer MLP CM | `figures/transformer_output_pooled_mlp_probe_confusion_matrix.png` |
| Final Linear CM | `figures/final_embedding_linear_probe_confusion_matrix.png` |
| Final MLP CM | `figures/final_embedding_mlp_probe_confusion_matrix.png` |
| Accuracy Comparison | `figures/signer_probe_accuracy_comparison.png` |

## 6. 客观结论

### 6.1 核心发现

**S3_base 的不同层 embedding 中存在显著且可读出的 signer 信息。**

### 6.2 各层 signer 信息量

1. **CNN 层（最强）**：Linear probe test acc = **82.12%**（17.25× random baseline），MLP probe = **90.55%**（19.02×）。CNN 提取的局部时序特征中 signer 信息极为丰富，且高度线性可分。MLP 仅额外提升 8 个百分点，说明 CNN 层的 signer 信息主要由线性结构主导。

2. **Transformer 层（显著减弱但依然存在）**：Linear probe test acc = **50.52%**（10.61× baseline），MLP probe = **76.50%**（16.06×）。Transformer 后 signer 线性可读信息大幅下降（82%→50%），但非线性的 signer 信息（MLP 可读出 76.5%）仍然大量保留。

3. **Final Embedding（与 Transformer 一致）**：线性 50.52%，MLP 76.50%。Dropout 在 eval 模式下不改变特征，结果与 transformer_output_pooled 完全相同。

### 6.3 CNN → Transformer 的 signer 信息变化趋势

| 层 | Linear Acc | MLP Acc | Linear→MLP Gap |
|-----|-----------|---------|-----------------|
| CNN | 82.12% | 90.55% | 8.43% |
| Transformer | 50.52% | 76.50% | 25.98% |
| FFN (final) | 50.52% | 76.50% | 25.98% |

- CNN → Transformer：signer 线性信息大幅下降（-31.6pp），表明 Transformer 自注意力有效压缩了线性可分的 signer 结构。
- Linear→MLP gap 从 8.4%（CNN）扩大到 26.0%（Transformer），说明残存的 signer 信息变得更非线性。
- MLP gap 从 8.4%（CNN）扩大到 26.0%（Transformer），说明残存的 signer 信息经过 Transformer 后变得更非线性。

### 6.4 S3a PCA 与 S3b Probe 的关系

S3a PCA 在 Transformer/Final 层前两个 PC 中观测到 signer 聚类比接近 0（0.008），但 S3b probe 显示该层 MLP 仍能达 76.5% signer 准确率。这印证了 S3a 报告中声明的 PCA 解释限制：**signer 信息确实存在于 embedding 中，但不在最大方差方向——它存在于低方差维度或以非线性方式编码。** 这是 PCA 和 probe 互补诊断的典型场景。

### 6.5 解释边界（必须说明）

- **Probe 高准确率不能直接证明 S3_base 在 gloss 分类时一定依赖 signer 信息。** Probe 是高容量分类器对冻结 embedding 的读取能力测量，不等于模型在 forward 过程中实际采用了 signer 作为 gloss 预测的 shortcut。
- **Probe 低准确率不能证明完全没有 signer 影响。** Transformer 层 MLP probe 76.5% 说明 signer 信息仍大量存在，只是更非线性。
- S3b 的 probe split 与 S3 的 signer-independent gloss split 目的不同：probe split 要求所有 signer 同时在 train/val/test 出现，这是 signer 分类任务的要求，不等同于 S3 的 gloss 分类场景。
- 每个 signer 在 probe split 中的 gloss 覆盖可能不均匀（不同 signer 覆盖的 gloss 不完全相同），这可能导致 signer probe 学习到 gloss 泄露信息。但 probe_train/val/test 三者的 gloss 分布高度一致（来自同一数据集的随机划分），对 probe 相对比较影响有限。

## 7. 后续建议

基于 S3a + S3b 的联合诊断结果：

1. **CNN 层 signer 信息极强（linear 82%），建议 SRM/GRL/Adversarial 优先插在 CNN 后、Transformer 前。** 这样可以在 signer 信息最丰富的位置施加对抗约束，在 Transformer 聚合前抑制 signer 特征。

2. **Transformer 层 MLP signer probe 仍达 76.5%，说明 Transformer 后 signer 信息依然显著。** 如果仅在 CNN 后加 GRL 后，Transformer 仍可能从已被扰动的特征中重建 signer 信息。建议后续 S3c 同时对比：
   - GRL 插在 CNN 后（Transformer 前）
   - GRL 插在 final_embedding 前（分类头上）
   - 双 GRL

3. **保留 Linear Probe 作为 signer 信息量的代理指标**，用于后续 SRM 实验中定量衡量去 signer 效果。Probe accuracy 下降 = signer 信息被有效压制。

4. 由于 S3a PCA 显示 signer 不在主方差方向，且 S3b 显示 CNN 层 signer 高度线性可分（linear 82%），建议 S3c 优先从**线性对抗（linear GRL/domain classifier）** 而非复杂非线性方案开始。

## 8. 与 S3 Gloss 分类任务的区别说明

S3b 的 probe 任务是 **signer identity classification**（21 类，signer-dependent split），而 S3 的 backbone 任务是 **gloss classification**（80 类，signer-independent split）。两个任务的数据划分、目标标签和评价标准完全不同。Probe split 要求三个子集共享 signer label space，因此不能直接使用 S3 的 signer-independent split。S3b 的 probe 结果只能说明 embedding 中包含可读出的 signer 信息，不能直接等价于 "S3_base 在做 gloss 分类时一定利用了 signer shortcut"。

## 9. 输出文件清单

| 类型 | 路径 |
|------|------|
| Probe split | `splits/probe_train.csv`, `probe_val.csv`, `probe_test.csv`, `probe_split_summary.json` |
| Checkpoints (6) | `checkpoints/*_probe_best.pth` |
| Logs (6) | `logs/*_probe_log.csv` |
| Metrics (6) | `results/*_probe_metrics.json` |
| Comparison CSV | `results/signer_probe_comparison.csv` |
| Confusion matrices (6) | `figures/*_probe_confusion_matrix.png` |
| Accuracy comparison | `figures/signer_probe_accuracy_comparison.png` |
| 报告 | `reports/S3b_signer_probe_report.md` 和 `agent_report/S3b_signer_probe_report.md` |
| 代码 | `src/build_probe_split.py`, `train_probe.py`, `evaluate_probe.py`, `plot_probe_results.py`, `utils.py` |
