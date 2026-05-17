# task_S3.md

## 任务名称

S3：基于 S2b 归一化数据训练 Small / Base / Large 三组 baseline backbone，并比较模型规模对 gloss 识别效果的影响

## 任务背景

当前项目已经完成 S2b geometry normalization。S3 阶段只训练干净的 gloss classification baseline，不引入 SRM、GRL、ArcFace、signer adversarial、contrastive loss 等额外机制。

S3 的目标是：

1. 使用当前 S2b 输出数据训练三个不同规模的 backbone。
2. 保证 train / val / test 按 signer 划分，三个集合 signer 交集为空。
3. 过滤 S2b 标记的低质量样本，低质量样本不进入训练、验证、测试。
4. 比较 Small / Base / Large 的 train、val、test 表现。
5. 为后续 S3a signer probe 和 SRM 插入位置选择一个合适的主 backbone。

---

## 一、输入数据

### 1.1 使用的数据目录

S3 必须使用 S2b 阶段输出的归一化后数据：

```text
data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/train.csv
data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/sequences/<participant_id>/<sequence_id>.npz
```

S2b 报告中记录的当前数据事实：

```text
总样本数：31724
signer 数量：21
gloss 数量：80
每个 .npz 中 sequence shape：[64, 124, 3]
每个 .npz 中 valid_mask shape：[64, 124]
```

### 1.2 CSV 字段映射

当前 S2b `train.csv` 的实际字段如下：

```text
path
participant_id
sequence_id
sign
processed_path
s2a_processed_path
low_quality
low_quality_reason
anchor_valid
normalization_applied
fallback_used
fallback_reason
shoulder_outlier_ratio
ref_center_x
ref_center_y
ref_width
scale_factor
```

S3 代码中必须使用以下实际字段映射：

```text
sample_id       = sequence_id
signer_id       = participant_id
gloss_label     = sign
npz_path        = processed_path
low_quality     = low_quality
```

不要假设存在 `normalized_keypoints`、`normalized_features`、`gloss_label`、`signer_id`、`sequence_length` 等字段；如果代码内部需要这些名称，只能由上述真实字段显式映射得到。

### 1.3 NPZ 字段

每个 S2b `.npz` 至少包含：

```text
sequence                  # float32, [64, 124, 3]
valid_mask                # uint8,   [64, 124]
observed_support_mask     # uint8,   [64, 124]
gap_interpolated_mask     # uint8,   [64, 124]
shoulder_keep_mask        # uint8,   [64]
```

S3 输入特征以实际 `sequence` 为准：

```text
raw sequence: [T, V, C] = [64, 124, 3]
model input:  [T, D]    = [64, 372]
D = 124 * 3
```

实现时将 `sequence.reshape(64, 124 * 3)` 作为模型输入。

---

## 二、低质量样本处理

低质量样本不进入 S3 的任何训练、验证或测试过程。

过滤规则：

```text
保留样本：low_quality == False
删除样本：low_quality == True
```

过滤必须发生在 train / val / test split 之前。

报告中必须记录：

```text
S2b 原始样本数
low_quality=True 样本数
过滤后可用样本数
过滤后 signer 数量
过滤后 gloss 数量
```

如果过滤后某个 gloss 或 signer 消失，需要在报告中明确记录。

---

## 三、数据划分

### 3.1 核心约束

必须按 signer 划分，而不是按样本随机划分。

要求：

```text
train_signers ∩ val_signers = ∅
train_signers ∩ test_signers = ∅
val_signers ∩ test_signers = ∅
```

同一个 `participant_id` 的所有样本只能出现在 train / val / test 中的一个集合。

### 3.2 划分比例

当前数据有 21 个 signer。按 signer 划分时，使用以下固定策略：

```text
train signer 数量：17
val signer 数量：2
test signer 数量：2
```

随机种子固定为：

```text
seed = 42
```

将过滤低质量样本后的 signer 列表打乱后分成 17 / 2 / 2。样本比例只要求接近 8 : 1 : 1，不需要做复杂优化。

报告中必须记录：

```text
train / val / test signer 列表
train / val / test 样本数量
train / val / test signer 数量
train / val / test gloss 数量
train / val / test 实际样本比例
signer 交集检查结果
每个 gloss 在 train / val / test 中的样本数量
每个 signer 在 train / val / test 中的样本数量
val 或 test 中缺失的 gloss
```

---

## 四、模型任务定义

### 4.1 输入

模型输入：

```text
x: [B, T, D]
B = batch size
T = 64
D = 372
```

当前 S2b 数据已经由 S2a 固定到 64 帧，因此 S3 不需要实现变长 sequence padding。

### 4.2 mask 使用

`valid_mask` 是点级 mask：

```text
valid_mask: [64, 124]
```

S3 baseline 的最简单固定策略：

1. 模型输入只使用 `sequence.reshape(64, 372)`。
2. 不把 `valid_mask` 拼接进模型输入。
3. 不使用 signer 信息作为模型输入。
4. 可从 `valid_mask.any(axis=1)` 得到帧级有效性，用于 masked temporal pooling。
5. 如果某个样本所有帧都无效，跳过该样本并在报告中记录；正常情况下不应出现。

### 4.3 输出

模型输出为 gloss 分类 logits：

```text
logits: [B, num_gloss]
num_gloss = 过滤低质量样本后 train split 中实际 gloss 类别数
```

label mapping 只能在 train split 上建立，并应用到 val / test。如果 val / test 出现 train 中不存在的 gloss，需要报错并停止，因为这会导致分类头无法评估。

### 4.4 Loss

统一使用普通 Cross Entropy Loss：

```text
loss = CrossEntropyLoss
```

S3 不使用：

```text
ArcFace
SRM
GRL
signer adversarial loss
center loss
contrastive loss
prototype loss
class weight
```

为保证三组模型可比，本阶段不使用 class weight。

---

## 五、模型结构

本阶段只训练三个模型：Small、Base、Large。

三个模型共享同一套训练策略，只改变模型规模。

### 5.1 共同结构

模型结构为：

```text
Input [B, 64, 372]
  ↓
1D-CNN blocks
  ↓
Transformer Encoder
  ↓
Masked Temporal Mean Pooling
  ↓
Linear Classifier
  ↓
logits [B, num_gloss]
```

Conv1d 输入转换规则：

```text
Transformer/CNN 前输入：[B, T, D]
Conv1d 输入：          [B, D, T]
Conv1d 输出后转回：    [B, T, C]
```

每个 1D-CNN block 使用：

```text
Conv1d
BatchNorm1d
GELU
Dropout
```

Temporal pooling 使用 masked mean pooling。帧级 mask 由 `valid_mask.any(axis=1)` 得到：

```text
frame_mask: [64]
embedding = sum(valid_frame_features) / valid_frame_count
```

### 5.2 S3_small

```text
input_dim = 372
cnn_channels = [128, 128]
kernel_size = 5
transformer_hidden_dim = 128
transformer_heads = 4
transformer_layers = 1
transformer_ffn_dim = 256
dropout = 0.2
```

### 5.3 S3_base

```text
input_dim = 372
cnn_channels = [128, 256, 256]
kernel_size = 5
transformer_hidden_dim = 256
transformer_heads = 4
transformer_layers = 2
transformer_ffn_dim = 512
dropout = 0.2
```

### 5.4 S3_large

```text
input_dim = 372
cnn_channels = [256, 256, 512]
kernel_size = 5
transformer_hidden_dim = 512
transformer_heads = 8
transformer_layers = 3
transformer_ffn_dim = 1024
dropout = 0.2
```

### 5.5 中间特征输出

为了后续 S3a signer probe，模型 forward 需要支持返回：

```text
cnn_output              # Transformer 前的序列特征
transformer_output      # Transformer 后的序列特征
final_embedding         # masked temporal pooling 后的 embedding
logits                  # gloss 分类输出
```

---

## 六、固定训练策略

根据当前数据规模（过滤前 31724 样本、21 signer、80 gloss）和常规单卡显存，S3 使用最简单固定训练策略。

所有模型必须使用完全一致的训练设置：

```text
seed = 42
optimizer = AdamW
learning_rate = 5e-4
weight_decay = 1e-4
batch_size = 64
max_epochs = 50
early_stopping = True
early_stopping_metric = val_accuracy
early_stopping_mode = max
early_stopping_patience = 10
scheduler = None
loss = CrossEntropyLoss
class_weight = None
num_workers = 4
mixed_precision = False
gradient_clip_norm = 1.0
```

如果显存不足，只允许把 `batch_size` 从 64 降到 32；三个模型必须使用相同 batch size。实际 batch size 必须写入报告。

如果没有 CUDA，则允许使用 CPU 完成小样本 smoke test，但正式训练报告中必须记录设备：

```text
device = cuda 或 cpu
```

---

## 七、评估指标

每个模型至少记录：

```text
train loss
val loss
test loss
train accuracy
val accuracy
test accuracy
train-val accuracy gap
val-test accuracy gap
per-class accuracy
confusion matrix
best epoch
parameter count
```

可以额外记录：

```text
top-3 accuracy
top-5 accuracy
```

但不能用 top-k 替代 top-1 accuracy。

---

## 八、可视化要求

每个模型至少生成：

```text
1. train/val loss 曲线
2. train/val accuracy 曲线
3. test confusion matrix
4. final embedding PCA 或 UMAP，按 gloss 着色
5. final embedding PCA 或 UMAP，按 signer 着色
```

可选生成：

```text
cnn_output PCA/UMAP，按 gloss 着色
cnn_output PCA/UMAP，按 signer 着色
transformer_output pooled PCA/UMAP，按 gloss 着色
transformer_output pooled PCA/UMAP，按 signer 着色
```

---

## 九、输出目录结构

S3 所有训练代码、配置、划分文件、日志、模型、结果和图像都放在项目根目录的 `S3_train/` 文件夹下。

必须使用以下目录结构：

```text
S3_train/
  README.md
  configs/
    S3_baseline.yaml
  src/
    dataset.py
    split.py
    models.py
    train.py
    evaluate.py
    visualize.py
    utils.py
  splits/
    split_summary.json
    train.csv
    val.csv
    test.csv
  checkpoints/
    S3_small_best.pth
    S3_base_best.pth
    S3_large_best.pth
  logs/
    S3_small_train_log.csv
    S3_base_train_log.csv
    S3_large_train_log.csv
  results/
    S3_small_metrics.json
    S3_base_metrics.json
    S3_large_metrics.json
    S3_model_comparison.csv
  figures/
    S3_small_loss_accuracy.png
    S3_small_confusion_matrix.png
    S3_small_embedding_gloss.png
    S3_small_embedding_signer.png
    S3_base_loss_accuracy.png
    S3_base_confusion_matrix.png
    S3_base_embedding_gloss.png
    S3_base_embedding_signer.png
    S3_large_loss_accuracy.png
    S3_large_confusion_matrix.png
    S3_large_embedding_gloss.png
    S3_large_embedding_signer.png
  reports/
    S3_report.md
```

任务完成后，还需要把最终报告同步保存到：

```text
agent_report/S3_report.md
```

---

## 十、报告要求

报告必须客观记录以下内容。

### 10.1 数据输入与字段映射

```text
S2b train.csv 路径
S2b sequence npz 路径模板
CSV 实际字段
NPZ 实际字段
sample_id / signer_id / gloss_label / npz_path 的实际映射
输入 shape：[64, 124, 3]
模型输入 shape：[64, 372]
```

### 10.2 低质量样本过滤

```text
过滤前样本数
low_quality=True 样本数
过滤后样本数
过滤后 signer 数量
过滤后 gloss 数量
```

### 10.3 数据划分

```text
seed
train / val / test signer 列表
train / val / test 样本数量
train / val / test signer 数量
train / val / test gloss 数量
实际样本比例
signer 交集检查结果
val/test 缺失 gloss 列表
```

### 10.4 模型结构

记录 Small / Base / Large 的实际参数：

```text
input_dim
cnn_channels
kernel_size
transformer_hidden_dim
transformer_heads
transformer_layers
transformer_ffn_dim
dropout
参数量
```

### 10.5 训练设置

```text
device
optimizer
learning rate
weight decay
batch size
epochs
early stopping 设置
scheduler
loss function
是否使用 class weight
gradient clip
```

### 10.6 结果对比

用表格记录：

```text
model
train acc
val acc
test acc
train loss
val loss
test loss
train-val gap
val-test gap
best epoch
parameter count
checkpoint path
```

### 10.7 可视化文件索引

列出每个模型生成的图像路径：

```text
loss/accuracy curve
confusion matrix
gloss-colored embedding visualization
signer-colored embedding visualization
```

### 10.8 客观结论

报告中可以写：

```text
哪个模型 val/test accuracy 最高
哪个模型 train-val gap 最小
哪个模型出现明显过拟合
哪个模型更适合作为后续 S3a signer probe 的 backbone
```

不要写没有数据支撑的主观判断。

---

## 十一、模型选择标准

S3 最终不是选择 train accuracy 最高的模型，而是选择更适合作为后续 S3a / SRM 研究基础的 backbone。

优先级：

```text
1. val accuracy / test accuracy 更高
2. train-val gap 更小
3. test confusion matrix 中 hard pairs 更少
4. embedding 按 gloss 着色更有结构
5. embedding 按 signer 着色不要明显强于 gloss 着色
6. 模型规模不要不必要地过大
```

如果 Large 只提高 train accuracy，但 val/test 没有提升或下降，不能直接选择 Large。

如果 Small train accuracy 明显上不去，说明可能欠拟合。

如果 Base 在 val/test 上最稳，优先选择 Base 作为后续 S3a backbone。

---

## 十二、验收标准

S3 完成需要满足：

```text
1. 成功读取 S2b 当前输出 train.csv 和 .npz 文件
2. low_quality=True 样本未进入 train / val / test
3. train / val / test 按 signer 划分，signer 交集为空
4. train / val / test 样本比例接近 8 : 1 : 1
5. Small / Base / Large 三个模型训练设置一致
6. 每个模型都有 best checkpoint、训练日志、metrics 和必要可视化
7. 所有 S3 训练产物位于根目录 S3_train/
8. 已生成 S3_train/reports/S3_report.md
9. 已同步生成 agent_report/S3_report.md
10. 报告中明确给出后续 S3a 建议使用哪个 backbone
```

---

## 十三、注意事项

1. 不要在 S3 阶段加入 SRM、GRL、ArcFace、signer adversarial 等机制。
2. 不要使用 `participant_id` 作为 gloss 分类输入。
3. `participant_id` 只能用于 signer split、统计分析和 embedding 可视化着色。
4. 不要把 `valid_mask`、`observed_support_mask`、`gap_interpolated_mask` 拼接进 baseline 输入；S3 baseline 输入只使用 `sequence`。
5. 不要静默保留 `low_quality=True` 样本。
6. 不要假设存在抽象字段名；所有字段以 S2b 当前 CSV 和 NPZ 实际字段为准。
7. 如果某个模型训练失败，需要记录失败原因、报错信息和已完成的文件修改。
8. 所有新增或修改文件需要在 `S3_report.md` 中客观列出。
