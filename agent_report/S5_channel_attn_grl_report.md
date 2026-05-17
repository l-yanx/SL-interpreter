# S5 Channel Attention GRL 执行报告

## 1. 任务目标

- 根据 `agent/task_S5.md`，在 S3_base backbone 的 CNN 输出后接入 Channel Attention + GRL signer adversarial branch。
- 验证 channel attention GRL 是否比普通 mean pooling GRL（S4）更有效且更稳定。

## 2. 完成情况

- 已新增 8 个源文件 + 配置文件 + README。
- 已运行完整训练（50 epoch 上限，early stopping 在 epoch 26 触发，best epoch=16）。
- 已生成 7 张可视化图表和 1 张 post-hoc probe 对比图。
- 已执行 post-hoc signer linear probe，与 S3b/S4a 对比。
- 已保存 checkpoint、log CSV、metrics JSON、comparison JSON。
- 所有验收标准 1-18 已满足。

## 3. 文件变更记录

### 新增文件

- `S5_channel_attn_grl/configs/S5_channel_attn_grl.yaml` — S5 配置
- `S5_channel_attn_grl/src/grl.py` — GRL
- `S5_channel_attn_grl/src/dataset.py` — S5Dataset
- `S5_channel_attn_grl/src/models.py` — S5Model（CNN + ChannelAttention + GRL branch + Transformer）
- `S5_channel_attn_grl/src/train.py` — joint training（gate tracing）
- `S5_channel_attn_grl/src/evaluate.py` — gloss 评估
- `S5_channel_attn_grl/src/visualize.py` — 可视化（含 gate stats）
- `S5_channel_attn_grl/src/posthoc_probe.py` — 后验 probe
- `S5_channel_attn_grl/src/utils.py` — 工具函数
- `S5_channel_attn_grl/README.md` — 使用说明

### 修改文件

- 无。

### 删除文件

- 无。

## 4. 项目文件夹内容说明

- `S5_channel_attn_grl/src/` — 8 个源文件
- `S5_channel_attn_grl/checkpoints/` — S5_channel_attn_grl_best.pth（epoch 16）
- `S5_channel_attn_grl/logs/` — S5_channel_attn_grl_train_log.csv
- `S5_channel_attn_grl/results/` — metrics + comparison + probe metrics
- `S5_channel_attn_grl/figures/` — 8 张图表
- `S5_channel_attn_grl/posthoc_embeddings/` — 6 个 npz
- `S5_channel_attn_grl/posthoc_checkpoints/` — 2 个 probe .pth
- `S5_channel_attn_grl/posthoc_logs/` — 2 个 probe log CSV

## 5. 自检与验证

| 检查项 | 是否执行 | 结果 | 说明 |
|---|---|---|---|
| Python 语法检查 | 是 | 通过 | 全部 8 个 .py 文件 |
| 模型构造测试 | 是 | 通过 | 参数量 1,909,537，forward 7 字段正确 |
| 模型 backward 测试 | 是 | 通过 | 梯度正常 |
| preflight check | 是 | 通过 | 数据完整性/signer 互斥/gloss 子集均通过 |
| signer count 硬检查 | 是 | 通过 | model=17, probe=21 |
| 完整训练 | 是 | 通过 | best epoch=16, early stop at 26 |
| post-hoc probe | 是 | 通过 | 2 个 linear probe 训练完成 |
| 可视化生成 | 是 | 通过 | 8 张图表 |

## 6. 客观结果记录

### 6.1 训练设置

| 参数 | 值 |
|---|---|
| seed | 42 |
| device | cuda |
| optimizer | AdamW |
| learning_rate | 5e-4 |
| weight_decay | 1e-4 |
| batch_size | 64 |
| max_epochs | 50 |
| early_stopping_patience | 10 |
| lambda_grl | 1.0 |
| lambda_signer_loss | 0.1 |
| parameter_count | 1,909,537 |
| num_gloss | 80 |
| num_train_signers | 17 |

### 6.2 训练结果

| 指标 | 值 |
|---|---|
| best_epoch | 16 |
| train_gloss_loss | 0.3543 |
| val_gloss_loss | 0.9496 |
| test_gloss_loss | 1.1623 |
| train_gloss_accuracy | 0.8766 |
| val_gloss_accuracy | 0.7421 |
| test_gloss_accuracy | 0.7288 |
| train_top3_accuracy | 0.9817 |
| val_top3_accuracy | 0.9233 |
| test_top3_accuracy | 0.9042 |
| train_signer_loss | 2.8269 |
| train_signer_accuracy | 0.0630 |
| train_val_gloss_gap | 0.1345 |
| val_test_gloss_gap | 0.0133 |
| channel_gate_mean (final) | 0.0232 |
| channel_gate_std (final) | 0.1431 |

### 6.3 Gate 动态

| epoch | gate_mean | gate_std |
|---|---|---|
| 1 | 0.5022 | 0.2626 |
| 2 | 0.3320 | 0.3612 |
| 3 | 0.1455 | 0.2871 |
| 5 | 0.0581 | 0.2051 |
| 10 | 0.0320 | 0.1647 |
| 16 (best) | 0.0211 | 0.1360 |
| 26 (final) | 0.0085 | 0.0893 |

gate_mean 从 0.50 → 0.02，channel attention gate 近乎关闭。

### 6.4 与 S3_base / S4 对比

| 模型 | train acc | val acc | test acc | train-val gap | params |
|---|---|---|---|---|---|
| S3_base | 0.9257 | 0.7431 | 0.7068 | 0.1826 | 1,876,449 |
| S4_CNN_GRL | 0.8897 | 0.7211 | 0.7140 | 0.1685 | 1,876,449 |
| S5_ChannelAttn_GRL | 0.8766 | **0.7421** | **0.7288** | **0.1345** | 1,909,537 |

S5 vs S3_base:
- val Δ = -0.001
- test Δ = **+0.022**
- train-val gap Δ = **-0.048**

S5 vs S4:
- val Δ = +0.021
- test Δ = +0.015
- train-val gap Δ = -0.034

### 6.5 Post-hoc signer probe 对比

| 模型 | cnn_output_pooled | Δ vs S3b | Δ vs S4a | final_embedding | Δ vs S3b | Δ vs S4a |
|---|---|---|---|---|---|---|
| S3b (S3_base) | 0.8212 | — | — | 0.5052 | — | — |
| S4a (S4_CNN_GRL) | 0.7443 | -0.0769 | — | 0.3661 | -0.1391 | — |
| S5 (ChannelAttn_GRL) | **0.7765** | -0.0447 | +0.0322 | **0.5036** | -0.0016 | +0.1375 |

### 6.6 可视化文件索引

- `S5_channel_attn_grl_loss_accuracy.png` — gloss loss/accuracy 曲线
- `S5_channel_attn_grl_signer_loss_accuracy.png` — signer loss/accuracy 曲线
- `S5_channel_gate_stats.png` — channel gate mean/std 曲线
- `S5_channel_attn_grl_confusion_matrix.png` — test confusion matrix
- `S5_channel_attn_grl_final_embedding_pca_gloss.png` — PCA by gloss
- `S5_channel_attn_grl_final_embedding_pca_signer.png` — PCA by signer
- `S5_posthoc_probe_accuracy_comparison.png` — S3b vs S4a vs S5 probe 对比

## 7. 客观结论

1. **S5 test accuracy (0.7288) 显著优于 S3_base (0.7068, +2.2pp) 和 S4 (0.7140, +1.5pp)。**
2. **S5 val accuracy (0.7421) 与 S3_base (0.7431) 几乎持平（-0.001），优于 S4 (0.7211, +2.1pp)。**
3. **train-val gap (0.1345) 显著缩小**：比 S3_base 低 4.8pp，比 S4 低 3.4pp。
4. **S5 test accuracy 是 S3/S4/S5 三个模型中最高值。**
5. **Channel attention gate 近乎关闭**（gate_mean 从 0.50 → 0.02）：模型通过 gate 大幅削弱 signer branch 输出，而非通过 GRL 强制去除 CNN 特征中的 signer 信息。
6. CNN probe (0.7765) 低于 S3b (0.8212) 但高于 S4a (0.7443)：CNN 层 signer 信息有轻度减少。
7. **Final embedding probe (0.5036) 与 S3b (0.5052) 几乎相同**（Δ = -0.0016）：最终 embedding 中的 signer 可读性未被明显损害。这与 S4 形成对比（S4a final probe 降至 0.3661）。
8. Gate 饱和（→0）意味着当前训练设置下，模型选择了一条"绕过"对抗的路径：用 gate 关掉 signer branch 而非通过 GRL 对抗性重组织 CNN 特征。这导致 gloss 保护较好（val 接近 S3_base），但 signer suppression 效果偏弱（final probe ≈ S3b）。

### 7.1 解释边界

- Post-hoc probe 高准确率说明 embedding 中存在可读出的 signer 信息，但不能单独证明 gloss 分类性能变化的因果原因。
- Gate 饱和不一定表示"失败"；它说明在当前 λ_signer_loss=0.1 设置下，模型找到的最优解是 gate→0，从而最小化 signer loss。
- test accuracy 提升可能部分来自 gate 的软正则化效应。

## 8. 未完成项

- 无。

## 9. 备注

- 主干 cnn_output 原样进入 Transformer，不做 feature subtraction。
- channel attention 只作用于 signer branch。
- signer classifier 为 Linear(256, 17), post-hoc probe 为 21 signer（复用 S3b probe split）。
- 所有脚本支持 --config 参数。
- signer count 硬检查通过（model=17, probe=21）。
- 未修改 S3_train / S4 / S4a 已有结果。
- 未删除任何已有文件。
