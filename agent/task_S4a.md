# task_S4a.md

## 任务名称

S4a：对 S4_CNN_GRL checkpoint 进行 post-hoc signer linear probe，定量验证 GRL 是否降低 signer 可读性

---

## 任务背景

S4 已经完成在 S3_base backbone 的 CNN 输出后接入 GRL signer adversarial branch 的训练。

S4 结果摘要：

```text
S3_base:
  train acc = 0.9257
  val acc   = 0.7431
  test acc  = 0.7068
  train-val gap = 0.1826

S4_CNN_GRL:
  train acc = 0.8897
  val acc   = 0.7211
  test acc  = 0.7140
  train-val gap = 0.1685
```

S4 的现象：

```text
1. test accuracy 相比 S3_base 微升 +0.0072
2. val accuracy 相比 S3_base 下降 -0.0220
3. train-val gap 缩小 -0.0141
4. train signer accuracy 仅 0.1123，接近随机水平 1/17 ≈ 0.0588
```

但是，S4 训练时记录的 `train_signer_accuracy` 只是 adversarial branch 在训练过程中的监控指标，不能直接等价于最终 embedding 中 signer 信息已经减少。

因此需要进行 S4a：

```text
冻结 S4_CNN_GRL best checkpoint，
提取 cnn_output_pooled 和 final_embedding，
按 S3b 的同口径方法训练 linear signer probe，
与 S3b 的 signer probe 结果对比，
确认 S4 的 GRL 是否真的降低了 signer 可读性。
```

S4a 是诊断任务，不训练 S4 backbone，不修改 S4 checkpoint，不引入新的 GRL / SRM / gloss 训练。

---

## 一、核心问题

S4a 需要回答：

```text
S4_CNN_GRL 是否相比 S3_base 显著降低了 cnn_output_pooled 和 final_embedding 中的 signer 可读性？
```

重点对比 S3b baseline：

```text
S3b / S3_base cnn_output_pooled linear probe test acc = 0.8212
S3b / S3_base final_embedding linear probe test acc   = 0.5052
```

S4a 需要输出：

```text
S4 cnn_output_pooled linear probe test acc
S4 final_embedding linear probe test acc
以及相对 S3b 的下降幅度
```

判断逻辑：

```text
如果 S4 cnn_output_pooled linear probe acc 明显低于 0.8212，
说明 CNN 后 GRL 确实降低了 CNN 层 signer 线性可读性。

如果 S4 final_embedding linear probe acc 明显低于 0.5052，
说明最终 embedding 中 signer 可读性也被降低。

如果 S4 probe acc 没有明显下降，
则 S4 的 test accuracy 微升可能不是由 signer 信息降低导致，需要谨慎解释。
```

---

## 二、任务边界

S4a 是 post-hoc 诊断任务。

允许：

```text
加载 S4_CNN_GRL best checkpoint
冻结 S4 模型
提取 embedding
训练新的 linear signer probe
计算 signer probe accuracy
绘制 confusion matrix
与 S3b probe 结果对比
```

禁止：

```text
更新 S4_CNN_GRL backbone 参数
继续训练 S4 gloss classifier
继续训练 S4 adversarial signer classifier
加入 GRL
加入 SRM
加入 MLP probe
加入 ArcFace / contrastive loss / center loss
修改 S3/S4 split
使用 probe 结果回头选择或修改 S4 checkpoint
```

S4a 只做 **linear probe**，不要做 MLP probe。

原因：

```text
S4 当前目标是验证 CNN 后 linear GRL 是否降低了线性 signer 可读性。
S3b 已显示 CNN 层 signer 信息高度线性可读，因此 linear probe 是本阶段最直接、最稳定的检查方式。
```

---

## 三、输入依赖

### 3.1 使用 S4 产物

S4a 必须使用：

```text
S4_cnn_grl/checkpoints/S4_cnn_grl_best.pth
S4_cnn_grl/configs/S4_cnn_grl.yaml
S4_cnn_grl/src/models.py
S4_cnn_grl/src/dataset.py
S4_cnn_grl/src/utils.py
S4_cnn_grl/results/S4_cnn_grl_metrics.json
S4_cnn_grl/reports/S4_cnn_grl_report.md
```

如果实际路径不同，必须在报告中记录实际使用路径。

注意：

```text
S4 checkpoint 内部的 adversarial signer classifier 是基于 S4 train split 构建的 17 类 signer head。
加载 S4 模型时必须使用 checkpoint/config 中的 num_signers = 17。
S4a post-hoc linear probe 的 signer label space 不能使用 S4 checkpoint 中的 signer_to_idx。
```

原因：

```text
S4 checkpoint 的 signer classifier 只服务于 S4 训练阶段的 adversarial branch。
S4a probe 需要按 S3b probe split 覆盖全部 21 个 signer，二者 label space 不同。
```

### 3.2 使用 S3 split

S4a 必须复用 S3/S4 的原始 signer-independent split 文件：

```text
S3_train/splits/train.csv
S3_train/splits/val.csv
S3_train/splits/test.csv
```

注意：

```text
这些 split 只用于提取 S4 embedding 的样本来源。
linear signer probe 不能直接使用原 S3 train/val/test 作为 probe split。
```

原因：

```text
S3/S4 的 train/val/test signer 互不重叠，
如果用原 train 训练 signer probe，再用原 val/test 评估，会出现未知 signer label。
```

### 3.3 使用 S3b probe split

S4a 必须优先复用 S3b 已经构造的 probe split：

```text
S3b_signer_probe/splits/probe_train.csv
S3b_signer_probe/splits/probe_val.csv
S3b_signer_probe/splits/probe_test.csv
S3b_signer_probe/splits/probe_split_summary.json
```

这样才能保证 S4a 与 S3b 的结果可直接对比。

如果 S3b probe split 文件不存在，则 S4a 需要按 S3b 的规则重新构造 probe split：

```text
1. 合并 S3_train/splits/train.csv、val.csv、test.csv
2. 对每个 signer 内部按 8:1:1 随机划分
3. seed = 42
4. 每个 signer 都必须出现在 probe_train/probe_val/probe_test
5. 样本数 >= 10 正常划分
6. 样本数 3~9 时至少 train/val/test 各 1
7. 样本数 < 3 时剔除 signer 并记录
```

正常情况下应复用 S3b 的 probe split，不应重新生成不同 split。

---

## 四、模型状态要求

S4a 不能训练 S4 模型。

加载 S4 checkpoint 后必须执行：

```python
model.eval()
for p in model.parameters():
    p.requires_grad = False
```

S4a 中禁止出现：

```text
S4 model optimizer.step()
S4 model loss.backward()
S4 model.train()
更新 S4 backbone
更新 S4 gloss classifier
更新 S4 signer classifier
```

允许训练的只有新增的 post-hoc linear probe。

---

## 五、需要提取的 embedding

S4a 只提取两类 embedding：

```text
1. cnn_output_pooled
2. final_embedding
```

不要提取 transformer_output_pooled，除非已有代码必须返回；即使返回，也不作为 S4a 主要结果。

### 5.1 cnn_output_pooled

从 S4 model forward 得到：

```text
cnn_output: [B, 64, 256]
```

使用与 S3/S4 相同的 frame mask 做 masked temporal mean pooling：

```text
cnn_output_pooled: [B, 256]
```

frame mask：

```python
frame_mask = valid_mask.any(axis=1)  # [64]
```

masked pooling：

```python
mask = frame_mask.float().unsqueeze(-1)      # [B, T, 1]
denom = mask.sum(dim=1).clamp(min=1.0)
cnn_output_pooled = (cnn_output * mask).sum(dim=1) / denom
```

### 5.2 final_embedding

直接使用 S4 forward 返回的：

```text
final_embedding: [B, 256]
```

如果模型 forward 未返回 final_embedding，需要修改 S4a 的 extraction wrapper，而不是重新训练或改动 S4 checkpoint。

---

## 六、embedding 文件保存要求

S4a 需要先提取并保存 embedding，再训练 probe。

输出路径：

```text
S4a_posthoc_probe/embeddings/
```

需要保存 6 个文件：

```text
cnn_output_pooled_probe_train.npz
cnn_output_pooled_probe_val.npz
cnn_output_pooled_probe_test.npz

final_embedding_probe_train.npz
final_embedding_probe_val.npz
final_embedding_probe_test.npz
```

每个 `.npz` 至少包含：

```text
embedding      # [N, C]
signer_id      # [N]
signer_label   # [N]
gloss_name     # [N]
gloss_label    # [N]
sample_id      # [N]
probe_split    # train / val / test
original_split # 原始 S3 split: train / val / test
```

如果 S3/S4 split CSV 中有 `processed_path`，也保存：

```text
npz_path       # [N]
```

---

## 七、signer label mapping

S4a 的 probe signer label mapping 必须与 S3b 保持一致。

优先读取：

```text
S3b_signer_probe/splits/probe_split_summary.json
```

如果其中包含 `signer_to_idx`，则直接复用。

如果没有，则根据 S3b probe_train.csv 或 S4a probe_train 构建：

```text
signer_to_idx = sorted unique signer_id from probe_train
idx_to_signer = inverse mapping
num_signers = len(signer_to_idx)
```

必须保证：

```text
probe_val signer ⊆ probe_train signer
probe_test signer ⊆ probe_train signer
```

否则报错停止。

当前预期：

```text
num_signers = 21
random baseline = 1 / 21 = 0.0476
majority baseline ≈ 0.0532
```

实际 baseline 必须从 probe_test 重新计算并写入报告。

严禁把 S4 checkpoint 中保存的 `signer_to_idx` 用作 S4a probe 的 signer label mapping。

必须区分：

```text
S4 model signer head:
  num_signers = 17
  来源 = S4 train split
  用途 = 仅用于正确加载 S4 checkpoint

S4a post-hoc linear probe:
  num_signers = 21
  来源 = S3b probe split / probe_split_summary.json
  用途 = 训练和评估 S4a signer linear probe
```

如果实现中发现 checkpoint config 的 num_signers 不是 17，或 probe split 的 num_signers 不是 21，必须停止并在报告中说明实际情况。

---

## 八、Linear Probe 模型

S4a 只训练 linear probe。

结构固定：

```text
Input embedding [B, C]
  ↓
Linear(C, num_signers)
  ↓
signer_logits [B, num_signers]
```

不允许使用：

```text
MLP
hidden layer
Dropout
BatchNorm
LayerNorm
ArcFace
class weight
```

不同 embedding 各自训练一个 probe：

```text
cnn_output_pooled_linear_probe
final_embedding_linear_probe
```

共 2 个 probe。

---

## 九、Probe 训练设置

两个 probe 使用完全相同的训练超参数，与 S3b linear probe 保持一致：

```text
seed = 42
optimizer = AdamW
learning_rate = 1e-3
weight_decay = 1e-4
batch_size = 256
max_epochs = 100
early_stopping = True
early_stopping_metric = probe_val_accuracy
early_stopping_mode = max
early_stopping_patience = 15
scheduler = None
loss = CrossEntropyLoss
class_weight = None
gradient_clip_norm = 1.0
mixed_precision = False
```

如果显存不足，可将 batch_size 降到 128，但必须在报告中记录。

由于 embedding 已经提前提取，probe 训练应该非常快。

---

## 十、评估指标

每个 linear probe 至少记录：

```text
probe_train loss
probe_val loss
probe_test loss
probe_train accuracy
probe_val accuracy
probe_test accuracy
best epoch
parameter count
random baseline accuracy
majority baseline accuracy
normalized test acc = probe_test_acc / random_baseline_acc
confusion matrix
per-signer accuracy
```

还需要记录与 S3b baseline 的差值：

```text
cnn_probe_delta = S4a_cnn_probe_test_acc - 0.8212
final_probe_delta = S4a_final_probe_test_acc - 0.5052
```

其中：

```text
如果 delta < 0，表示 S4 相比 S3_base 降低了 signer 可读性。
如果 delta ≈ 0，表示 S4 没有明显降低 signer 可读性。
如果 delta > 0，表示 S4 后 signer 可读性反而增强。
```

---

## 十一、可视化要求

S4a 至少生成：

```text
1. cnn_output_pooled_linear_probe_confusion_matrix.png
2. final_embedding_linear_probe_confusion_matrix.png
3. S4a_vs_S3b_probe_accuracy_comparison.png
```

对比图必须包含：

```text
S3b cnn_output_pooled linear probe test acc = 0.8212
S4a cnn_output_pooled linear probe test acc

S3b final_embedding linear probe test acc = 0.5052
S4a final_embedding linear probe test acc

random baseline
majority baseline
```

---

## 十二、输出目录结构

S4a 所有文件放在项目根目录：

```text
S4a_posthoc_probe/
  README.md
  src/
    extract_s4_embeddings.py
    train_linear_probe.py
    evaluate_probe.py
    plot_probe_results.py
    utils.py
  embeddings/
    cnn_output_pooled_probe_train.npz
    cnn_output_pooled_probe_val.npz
    cnn_output_pooled_probe_test.npz
    final_embedding_probe_train.npz
    final_embedding_probe_val.npz
    final_embedding_probe_test.npz
  checkpoints/
    cnn_output_pooled_linear_probe_best.pth
    final_embedding_linear_probe_best.pth
  logs/
    cnn_output_pooled_linear_probe_log.csv
    final_embedding_linear_probe_log.csv
  results/
    cnn_output_pooled_linear_probe_metrics.json
    final_embedding_linear_probe_metrics.json
    S4a_vs_S3b_probe_comparison.json
    S4a_signer_probe_comparison.csv
  figures/
    cnn_output_pooled_linear_probe_confusion_matrix.png
    final_embedding_linear_probe_confusion_matrix.png
    S4a_vs_S3b_probe_accuracy_comparison.png
  reports/
    S4a_posthoc_probe_report.md
```

任务完成后，还需要同步保存最终报告到：

```text
agent_report/S4a_posthoc_probe_report.md
```

---

## 十三、报告要求

报告必须客观记录以下内容。

### 13.1 使用的 S4 checkpoint

```text
S4 checkpoint path
checkpoint epoch
S4 metrics path
S4 train / val / test gloss accuracy
S4 train / val / test gloss loss
S4 train signer accuracy
S4 train signer loss
```

### 13.2 使用的 probe split

```text
是否复用 S3b probe split
probe_train / probe_val / probe_test 路径
probe_train / probe_val / probe_test 样本数
probe_train / probe_val / probe_test signer 数量
probe_train / probe_val / probe_test gloss 数量
random baseline
majority baseline
```

### 13.3 embedding 提取

对每类 embedding 记录：

```text
embedding name
embedding shape
样本数量
是否使用 masked pooling
是否跳过样本
original_split 分布
```

### 13.4 probe 模型与训练设置

记录：

```text
probe type = linear
input_dim
num_signers
optimizer
learning rate
weight decay
batch size
max epochs
early stopping 设置
loss function
class weight 是否使用
device
parameter count
```

### 13.5 probe 结果

用表格记录：

```text
embedding_type
train acc
val acc
test acc
train loss
val loss
test loss
best epoch
random baseline
majority baseline
normalized test acc
S3b baseline test acc
delta_vs_S3b
checkpoint path
```

### 13.6 与 S3b 对比结论

必须明确回答：

```text
S4 cnn_output_pooled signer linear probe acc 是否低于 S3b 的 0.8212
S4 final_embedding signer linear probe acc 是否低于 S3b 的 0.5052
signer 可读性降低主要发生在 CNN 层还是 final embedding
```

### 13.7 解释边界

报告必须写明：

```text
post-hoc probe 高准确率说明 embedding 中存在可读出的 signer 信息。
post-hoc probe 低准确率说明该 linear probe 难以读出 signer 信息，但不能证明完全没有 signer 影响。
probe 结果不能单独证明 gloss 分类性能变化的因果原因，需要结合 S4 val/test accuracy、PCA 和 confusion matrix 共同解释。
```

### 13.8 后续建议

根据结果给出下一步建议：

```text
如果 CNN probe 明显下降且 test acc 提升，说明 CNN 后 GRL 方向有效，后续可尝试 lambda_signer_loss = 0.03 / 0.05。
如果 CNN probe 下降但 val/test 都下降，说明去 signer 过强或损伤 gloss，可降低 lambda 或改用 softer regularization。
如果 CNN probe 没下降，说明当前 GRL 未有效压制 signer，可检查 GRL 实现或尝试更强/不同位置。
如果 final probe 仍高，后续可考虑 final_embedding GRL 或 dual GRL。
```

---

## 十四、验收标准

S4a 完成需要满足：

```text
1. 成功加载 S4_CNN_GRL best checkpoint
2. S4 模型参数全程冻结
3. 复用 S3b probe split，或按 S3b 规则重建并记录原因
4. 成功提取 cnn_output_pooled 和 final_embedding
5. 成功训练 2 个 linear signer probe
6. 不训练 MLP probe
7. 不更新 S4 backbone / gloss classifier / adversarial signer classifier
8. 输出 2 个 probe checkpoint、log、metrics
9. 输出 2 张 confusion matrix 和 1 张对比图
10. 显式对比 S3b baseline：0.8212 和 0.5052
11. 生成 S4a_posthoc_probe/reports/S4a_posthoc_probe_report.md
12. 同步生成 agent_report/S4a_posthoc_probe_report.md
```

---

## 十五、注意事项

1. S4a 是诊断任务，不是继续训练任务。
2. 不要用原 S3 train/val/test 直接做 signer probe split。
3. 不要重新划分 S3/S4 gloss split。
4. 不要把 S4 adversarial signer classifier 的 train accuracy 当作 post-hoc probe accuracy。
5. S4a 的 probe 必须重新训练，因为 post-hoc probe 测的是冻结 embedding 中 signer 信息是否可被线性读出。
6. 不要使用 MLP probe，本任务只看 linear signer 可读性。
7. 不要用 probe 结果反向修改 S4 checkpoint 或重新选择 S4 epoch。
8. 所有结论必须基于 S4a 实际 probe 结果和 S3b baseline 对比。
