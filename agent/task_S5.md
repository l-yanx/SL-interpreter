# task_S5.md

## 任务名称

S5：在 S3_base backbone 的 CNN 输出后加入 Channel Attention + GRL signer branch，验证 attention-enhanced GRL 是否优于普通 GRL

---

## 任务背景

S3_base 是当前主要 backbone 之一。S3b signer probe 显示，S3_base 的 CNN 层和 final embedding 中存在明显可读出的 signer 信息：

```text
S3b / S3_base:
  cnn_output_pooled linear probe test acc = 0.8212
  final_embedding linear probe test acc   = 0.5052
```

S4 在 S3_base 的 CNN 输出后加入普通 GRL signer adversarial branch：

```text
cnn_output
  ↓
masked temporal mean pooling
  ↓
GRL
  ↓
Linear signer classifier
```

S4 结果显示：

```text
S4_CNN_GRL:
  train acc = 0.8897
  val acc   = 0.7211
  test acc  = 0.7140
  train-val gap = 0.1685
```

与 S3_base 对比：

```text
S3_base:
  train acc = 0.9257
  val acc   = 0.7431
  test acc  = 0.7068
  train-val gap = 0.1826
```

S4a post-hoc signer linear probe 显示，普通 GRL 确实降低了 signer 线性可读性：

```text
S4a / S4_CNN_GRL:
  cnn_output_pooled linear probe test acc = 0.7443
  final_embedding linear probe test acc   = 0.3661
```

但是 S4 的 val accuracy 下降，说明普通 GRL 可能对整个 CNN pooled feature 施加了过粗的 adversarial 约束，可能压制了一部分 gloss 有用信息。

因此 S5 尝试一个轻量 Channel Attention GRL 版本：

```text
不改变主干 cnn_output → Transformer 的路径；
只在 signer adversarial branch 中加入 channel attention gate；
让 signer branch 更集中关注 signer-sensitive channels；
通过 GRL 反向约束 backbone。
```

S5 是 **版本 1：Channel Attention GRL branch only**。

S5 不做 feature subtraction，不直接修改传给 Transformer 的 backbone 特征。

---

## 一、核心实验问题

S5 需要回答：

```text
相比 S4 的普通 mean pooling GRL，
在 signer branch 中加入 channel attention 后，
是否能更有效或更稳定地降低 signer 信息，
同时减少对 gloss 分类性能的损伤？
```

重点比较：

```text
1. S5 val/test gloss accuracy 是否优于 S4。
2. S5 val/test gloss accuracy 是否接近或优于 S3_base。
3. S5 train-val gap 是否小于 S3_base / S4。
4. S5 post-hoc signer probe 是否低于 S3b baseline。
5. S5 是否比 S4 更好地平衡去 signer 和保留 gloss。
```

---

## 二、任务边界

S5 是正式训练任务。

S5 允许：

```text
训练 S3_base backbone
训练 gloss classifier
训练新增的 channel attention module
训练新增的 signer classifier branch
使用 GRL 反转 signer loss 传回 backbone 的梯度
```

S5 不允许：

```text
使用 feature subtraction
修改主干 cnn_output 输入 Transformer 的路径
使用完整 SRM spatial/temporal attention
使用 temporal attention
使用 duration 信息
使用 ArcFace
使用 contrastive loss
使用 center loss
使用 class weight
使用 signer_id 作为 gloss classifier 输入
修改 train / val / test split
重新设计 backbone
加入额外数据增强策略
改动 S3_train / S4_cnn_grl / S4a_posthoc_probe 中已有结果
```

S5 只实现一个明确实验：

```text
S5_ChannelAttn_GRL:
  S3_base backbone
  CNN output 后分出 signer branch
  signer branch 使用 masked mean pooling + channel attention gate
  channel-attended signer feature 经过 GRL
  GRL 后接 linear signer classifier
  主干 cnn_output 原样进入 Transformer
```

不要实现：

```text
channel feature subtraction
temporal attention
dual attention
final_embedding GRL
dual GRL
MLP signer classifier
多个 lambda 对照
```

---

## 三、输入依赖

### 3.1 复用 S3 split

S5 必须复用 S3 的 train / val / test split：

```text
S3_train/splits/train.csv
S3_train/splits/val.csv
S3_train/splits/test.csv
```

禁止重新划分数据。

必须保证：

```text
train_signers ∩ val_signers = ∅
train_signers ∩ test_signers = ∅
val_signers ∩ test_signers = ∅
```

S5 使用 signer-independent split 评估 gloss 泛化能力。

### 3.2 使用 S2b 归一化数据

输入数据仍来自 S2b：

```text
data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/train.csv
data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/sequences/<participant_id>/<sequence_id>.npz
```

实际训练样本以 S3 split csv 为准。

每个 `.npz` 至少包含：

```text
sequence      # [64, 124, 3]
valid_mask    # [64, 124]
```

模型输入：

```text
sequence.reshape(64, 124 * 3) = [64, 372]
```

### 3.3 preflight check

训练启动前必须执行 preflight check，并写入 report：

```text
train/val/test csv 均存在
csv 中 processed_path 指向的 npz 均存在
所有训练样本 low_quality == 0
train/val/test signer 两两不重叠
val/test 中不存在 train 未见 gloss
每个 npz 的 sequence shape = [64, 124, 3]
每个 npz 的 valid_mask shape = [64, 124]
```

任一检查失败必须停止训练，不允许静默跳过异常样本。

### 3.4 使用 S3_base 模型规模

S5 主干必须使用 S3_base 模型规模：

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

### 3.5 checkpoint 初始化策略

S5 默认从头训练，不加载 S3_base 或 S4 checkpoint：

```text
initialize_from_s3_base_checkpoint = False
initialize_from_s4_checkpoint = False
```

原因：

```text
S5 是加入 channel attention + GRL 后的联合训练任务。
从头训练可以让 gloss loss、channel attention signer branch 和 adversarial signer loss 同步塑形 CNN 特征。
```

如果实现中保留 checkpoint 初始化参数，默认必须为 False，并在报告中记录。

---

## 四、标签定义

S5 同时有两个监督目标：

```text
1. gloss classification label
2. train signer classification label
```

### 4.1 gloss label mapping

gloss label mapping 必须只基于 S3 train split 构建：

```text
label_to_idx = sorted unique sign from S3_train/splits/train.csv
idx_to_label = inverse mapping
num_gloss = len(label_to_idx)
```

val/test 中不得出现 train 中不存在的 gloss。若出现，报错停止。

### 4.2 signer label mapping

S5 的 adversarial signer classifier 只在训练阶段使用。

由于 S3 split 是 signer-independent：

```text
train signer 与 val/test signer 不重叠
```

所以 S5 的 signer classifier label space 只能基于 train split 的 signer 构建：

```text
signer_to_idx = sorted unique participant_id from S3_train/splits/train.csv
idx_to_signer = inverse mapping
num_train_signers = len(signer_to_idx)
```

训练时只对 train split 计算 signer loss。

验证/测试时：

```text
不对 val/test 计算 signer loss
不计算 val/test signer accuracy
不要求 val/test signer 在 signer_to_idx 中
```

训练日志中可以记录 train signer accuracy，但它只用于监控 adversarial branch，不用于 early stopping 或 checkpoint 选择。

注意：

```text
S5 训练阶段的 signer classifier label space 只有 S3 train split 中的 signer。
当前预期 num_train_signers = 17。
该 signer_to_idx 只用于 S5 adversarial branch 训练和正确保存 / 加载 S5 checkpoint。
后续 post-hoc signer probe 不得复用 S5 checkpoint 中的 signer_to_idx。
```

---

## 五、模型结构

### 5.1 总体结构

S5 使用 S3_base 主干，并在 CNN output 后分出 channel attention signer adversarial branch。

主干路径必须保持不变：

```text
Input x [B, 64, 372]
  ↓
1D-CNN blocks
  ↓
cnn_output [B, 64, 256]
  ↓
Transformer Encoder
  ↓
transformer_output [B, 64, 256]
  ↓
Masked Temporal Mean Pooling
  ↓
final_embedding [B, 256]
  ↓
Linear gloss classifier
  ↓
gloss_logits [B, num_gloss]
```

signer branch：

```text
cnn_output [B, 64, 256]
  ↓
masked temporal mean pooling
  ↓
cnn_pooled [B, 256]
  ↓
channel attention gate
  ↓
gate [B, 256]
  ↓
signer_feature = cnn_pooled * gate
  ↓
GRL(lambda_grl)
  ↓
Linear signer classifier
  ↓
signer_logits [B, num_train_signers]
```

注意：

```text
Transformer 的输入必须是原始 cnn_output，不是 signer_feature，也不是 gated cnn_output。
S5 不做 clean_cnn_output。
S5 不做 cnn_output - alpha * signer_component。
```

### 5.2 Channel Attention Module

Channel attention module 采用 SE-block 风格 MLP。

输入：

```text
cnn_pooled [B, C]
C = 256
```

结构固定：

```text
Linear(C, C // 4)
GELU
Linear(C // 4, C)
Sigmoid
```

其中：

```text
C = 256
reduction = 4
hidden_dim = 64
```

代码结构建议：

```python
class ChannelAttention(nn.Module):
    def __init__(self, channels=256, reduction=4):
        super().__init__()
        hidden = channels // reduction
        self.net = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # x: [B, C]
        return self.net(x)
```

禁止修改为：

```text
temporal attention
Conv1d attention
multi-head attention
softmax attention
BatchNorm / LayerNorm attention
dropout attention
更深 MLP
```

### 5.3 Signer feature

signer branch 的输入特征固定为：

```python
cnn_pooled = masked_mean_pool(cnn_output, frame_mask)  # [B, 256]
gate = channel_attention(cnn_pooled)                   # [B, 256]
signer_feature = cnn_pooled * gate                     # [B, 256]
rev_feat = grad_reverse(signer_feature, lambda_grl)
signer_logits = signer_classifier(rev_feat)
```

不要使用：

```text
cnn_pooled + cnn_pooled * gate
cnn_pooled * (1 + gate)
cnn_pooled * (1 - gate)
cnn_output * gate[:, None, :] 再送 Transformer
clean feature
feature subtraction
```

### 5.4 Signer classifier

signer classifier 必须是 linear classifier：

```text
Linear(256, num_train_signers)
```

不要使用 MLP signer classifier。

### 5.5 forward 输出

模型 forward 必须返回 dict：

```python
{
    "gloss_logits": gloss_logits,
    "signer_logits": signer_logits,
    "cnn_output": cnn_output,
    "transformer_output": transformer_output,
    "final_embedding": final_embedding,
    "channel_gate": channel_gate,
    "signer_feature": signer_feature,
}
```

---

## 六、GRL 实现要求

### 6.1 GRL 定义

GRL 是 Gradient Reversal Layer。

前向传播：

```text
GRL(x) = x
```

反向传播：

```text
dL/dx = -lambda_grl * dL/dx
```

也就是说：

```text
forward 不改变 feature
backward 将从 signer loss 传回 channel attention 和 backbone 的梯度乘以 -lambda_grl
```

### 6.2 PyTorch 实现

必须使用自定义 autograd Function：

```python
import torch
from torch.autograd import Function

class GradientReversalFunction(Function):
    @staticmethod
    def forward(ctx, x, lambda_grl):
        ctx.lambda_grl = lambda_grl
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_grl * grad_output, None


def grad_reverse(x, lambda_grl):
    return GradientReversalFunction.apply(x, lambda_grl)
```

禁止使用：

```text
detach 近似 GRL
负 loss 替代 GRL
手动修改 optimizer 梯度
```

### 6.3 lambda 设置

本任务固定：

```text
lambda_grl = 1.0
lambda_signer_loss = 0.1
```

用户明确指定本阶段 lambda 仍使用 0.1。

总损失：

```python
total_loss = gloss_loss + 0.1 * signer_loss
```

不要设置：

```text
lambda schedule
warmup
动态 lambda
多个 lambda 对照
自动搜索 lambda
```

---

## 七、Loss 设计

### 7.1 gloss loss

```python
gloss_loss = CrossEntropyLoss(gloss_logits, gloss_label)
```

不使用 class weight。

### 7.2 signer loss

signer loss 只在 train split 中计算：

```python
signer_loss = CrossEntropyLoss(signer_logits, signer_label)
```

验证/测试时：

```text
只计算 gloss_loss 和 gloss accuracy
不计算 signer_loss
不计算 signer accuracy
```

### 7.3 total loss

固定：

```python
total_loss = gloss_loss + lambda_signer_loss * signer_loss
total_loss = gloss_loss + 0.1 * signer_loss
```

其中 GRL 的反向梯度由 `grad_reverse()` 完成。

不要使用：

```text
gloss_loss - signer_loss
负 signer loss
额外 attention regularization
gate sparsity loss
orthogonal loss
contrastive loss
```

### 7.4 训练日志

每个 epoch 必须记录：

```text
train_total_loss
train_gloss_loss
train_signer_loss
train_gloss_accuracy
train_signer_accuracy
train_channel_gate_mean
train_channel_gate_std
val_gloss_loss
val_gloss_accuracy
test_gloss_loss
test_gloss_accuracy
learning_rate
```

其中：

```text
train_channel_gate_mean/std 只用于监控 attention 是否饱和。
train_signer_accuracy 只用于监控 adversarial branch。
test_gloss_loss/accuracy 只作为观察指标，不参与 checkpoint 选择或调参。
```

`train_channel_gate_mean` 和 `train_channel_gate_std` 的统计口径固定为：

```text
在一个 train epoch 内收集所有 batch 的 channel_gate。
channel_gate shape = [B, 256]。
对该 epoch 内所有样本、所有 channel 的 gate 值整体计算 mean 和 std。
不要只记录最后一个 batch。
不要先按 channel 求均值后再丢失整体 std。
```

---

## 八、训练设置

S5 使用与 S4 尽量一致的训练设置。

固定训练超参数：

```text
seed = 42
optimizer = AdamW
learning_rate = 5e-4
weight_decay = 1e-4
batch_size = 64
max_epochs = 50
early_stopping = True
early_stopping_metric = val_gloss_accuracy
early_stopping_mode = max
early_stopping_patience = 10
scheduler = None
loss_gloss = CrossEntropyLoss
loss_signer = CrossEntropyLoss
lambda_grl = 1.0
lambda_signer_loss = 0.1
class_weight = None
num_workers = 4
mixed_precision = False
gradient_clip_norm = 1.0
```

如果显存不足，允许：

```text
batch_size = 32
```

但必须在报告中记录实际 batch size。

禁止 agent 自行修改：

```text
learning_rate
weight_decay
dropout
lambda_grl
lambda_signer_loss
model size
optimizer
early stopping metric
attention structure
```

除非代码无法运行，且必须在报告中明确说明原因。

---

## 九、模型选择与 checkpoint

### 9.1 best checkpoint 选择

best checkpoint 只能根据：

```text
val_gloss_accuracy
```

选择。

不要根据：

```text
train_signer_accuracy
train_total_loss
train_gloss_accuracy
test_accuracy
channel_gate_mean
```

选择 checkpoint。

### 9.2 checkpoint 内容

checkpoint 至少包含：

```text
model_state_dict
optimizer_state_dict
epoch
best_val_gloss_accuracy
config
label_to_idx
idx_to_label
signer_to_idx
idx_to_signer
```

保存路径：

```text
S5_channel_attn_grl/checkpoints/S5_channel_attn_grl_best.pth
```

---

## 十、评估指标

S5 评估必须与 S3_base / S4 对齐。

至少记录：

```text
train gloss loss
val gloss loss
test gloss loss
train gloss accuracy
val gloss accuracy
test gloss accuracy
train-val gloss accuracy gap
val-test gloss accuracy gap
best epoch
parameter count
train signer loss
train signer accuracy
channel_gate_mean
channel_gate_std
```

### 10.1 与 S3_base / S4 对比

报告中必须显式对比：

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

并计算：

```text
S5_val_acc - S3_base_val_acc
S5_test_acc - S3_base_test_acc
S5_train_val_gap - S3_base_train_val_gap

S5_val_acc - S4_val_acc
S5_test_acc - S4_test_acc
S5_train_val_gap - S4_train_val_gap
```

### 10.2 post-hoc signer probe

S5 训练完成后必须执行 post-hoc signer linear probe。

要求：

```text
复用 S4a 的 post-hoc probe 口径
复用 S3b probe split
只做 linear probe
只对 cnn_output_pooled 和 final_embedding 做 probe
不做 MLP probe
```

post-hoc signer probe 的 label space 必须与 S4a/S3b 保持一致：

```text
S5 model signer head:
  num_signers = 17
  来源 = S3 train split
  用途 = 仅用于 S5 训练和加载 S5 checkpoint

S5 post-hoc linear probe:
  num_signers = 21
  来源 = S3b probe split / probe_split_summary.json
  用途 = 训练和评估 S5 post-hoc signer linear probe
```

严禁把 S5 checkpoint 中保存的 `signer_to_idx` 用作 post-hoc probe 的 signer label mapping。

如果 checkpoint config 的 `num_train_signers` 不是 17，或 S3b probe split 的 `num_signers` 不是 21，必须停止并在报告中说明实际情况。

对比 baseline：

```text
S3b / S3_base:
  cnn_output_pooled linear probe test acc = 0.8212
  final_embedding linear probe test acc   = 0.5052

S4a / S4_CNN_GRL:
  cnn_output_pooled linear probe test acc = 0.7443
  final_embedding linear probe test acc   = 0.3661
```

S5 需要报告：

```text
S5 cnn_output_pooled linear probe test acc
S5 final_embedding linear probe test acc
S5 vs S3b delta
S5 vs S4a delta
```

post-hoc probe 结果不参与 S5 checkpoint 选择。

---

## 十一、可视化要求

S5 至少生成：

```text
1. train/val gloss loss 曲线
2. train/val gloss accuracy 曲线
3. train signer loss 曲线
4. train signer accuracy 曲线
5. train channel gate mean/std 曲线
6. test gloss confusion matrix
7. final_embedding PCA 按 gloss 着色
8. final_embedding PCA 按 signer 着色
9. post-hoc probe accuracy comparison 图
```

PCA 规则：

```text
只在 train final_embedding 上 fit StandardScaler 和 PCA
transform train / val / test
同一张图中画 train / val / test 三个 panel
三组数据必须使用同一套 StandardScaler 和 PCA 坐标系
gloss 着色图按 gloss label 着色
signer 着色图按 participant_id 着色
```

Channel gate 可选额外可视化：

```text
channel_gate_mean_per_channel.png
```

如果生成，需要在报告中说明该图只是用于观察 attention 分布，不直接代表通道重要性因果关系。

---

## 十二、输出目录结构

S5 所有文件放在项目根目录：

```text
S5_channel_attn_grl/
  README.md
  configs/
    S5_channel_attn_grl.yaml
  src/
    grl.py
    dataset.py
    models.py
    train.py
    evaluate.py
    visualize.py
    posthoc_probe.py
    utils.py
  checkpoints/
    S5_channel_attn_grl_best.pth
  logs/
    S5_channel_attn_grl_train_log.csv
  results/
    S5_channel_attn_grl_metrics.json
    S5_vs_S3_S4_comparison.json
    S5_posthoc_probe_metrics.json
  figures/
    S5_channel_attn_grl_loss_accuracy.png
    S5_channel_attn_grl_signer_loss_accuracy.png
    S5_channel_gate_stats.png
    S5_channel_attn_grl_confusion_matrix.png
    S5_channel_attn_grl_final_embedding_pca_gloss.png
    S5_channel_attn_grl_final_embedding_pca_signer.png
    S5_posthoc_probe_accuracy_comparison.png
  reports/
    S5_channel_attn_grl_report.md
```

任务完成后，还需要同步保存最终报告到：

```text
agent_report/S5_channel_attn_grl_report.md
```

---

## 十三、报告要求

报告必须客观记录以下内容。

### 13.1 数据与 split

```text
使用的 train / val / test csv 路径
train / val / test 样本数
train / val / test signer 数量
train / val / test gloss 数量
signer 交集检查结果
是否完全复用 S3 split
preflight check 结果
```

### 13.2 模型结构

记录：

```text
backbone = S3_base
主干 cnn_output 是否原样进入 Transformer = 是
GRL branch 插入位置 = CNN output masked pooling 后
channel attention 结构 = Linear(256,64)-GELU-Linear(64,256)-Sigmoid
signer_feature = cnn_pooled * channel_gate
signer classifier = Linear(256, num_train_signers)
num_gloss
num_train_signers
parameter count
```

### 13.3 GRL、Attention 与 Loss

必须明确写明：

```text
GRL forward: identity
GRL backward: -lambda_grl * gradient
lambda_grl = 1.0
lambda_signer_loss = 0.1
total_loss = gloss_loss + 0.1 * signer_loss
signer loss 只在 train split 中计算
val/test 不计算 signer loss
channel attention 只作用于 signer branch
channel attention 不修改 Transformer 输入
没有 feature subtraction
```

### 13.4 训练设置

记录：

```text
seed
device
optimizer
learning rate
weight decay
batch size
max epochs
early stopping metric
early stopping patience
gradient clip
mixed precision
是否从 S3/S4 checkpoint 初始化
```

其中：

```text
是否从 S3/S4 checkpoint 初始化 = False
```

### 13.5 训练结果

记录：

```text
best epoch
train gloss loss
val gloss loss
test gloss loss
train gloss acc
val gloss acc
test gloss acc
train signer loss
train signer acc
train-val gloss gap
val-test gloss gap
channel_gate_mean
channel_gate_std
```

### 13.6 与 S3_base / S4 对比

必须用表格记录：

```text
model
train acc
val acc
test acc
train-val gap
val-test gap
best epoch
parameter count
```

至少包含：

```text
S3_base
S4_CNN_GRL
S5_ChannelAttn_GRL
```

### 13.7 post-hoc signer probe 对比

必须记录：

```text
model
cnn_output_pooled linear probe test acc
final_embedding linear probe test acc
cnn delta vs S3b
cnn delta vs S4a
final delta vs S3b
final delta vs S4a
```

至少包含：

```text
S3b / S3_base
S4a / S4_CNN_GRL
S5 / S5_ChannelAttn_GRL
```

### 13.8 可视化文件索引

列出：

```text
loss/accuracy curve
signer loss/accuracy curve
channel gate stats
confusion matrix
PCA gloss figure
PCA signer figure
post-hoc probe comparison figure
```

### 13.9 客观结论

报告可以写：

```text
S5 是否提升 val/test accuracy
S5 是否优于 S4
S5 是否降低 train-val gap
S5 是否降低 post-hoc signer probe accuracy
channel gate 是否出现饱和
S5 是否比普通 GRL 更稳定
```

不要写没有数据支撑的主观判断。

### 13.10 后续建议

根据结果给出建议：

```text
如果 S5 比 S4 val/test 更好，且 signer probe 仍低于 S3b，说明 channel attention GRL 优于普通 GRL，可继续尝试 feature subtraction 版本。
如果 S5 与 S4 类似，说明 branch attention 对普通 GRL 改善有限，可优先尝试 lambda 对照。
如果 S5 signer probe 更低但 gloss acc 更差，说明 attention branch 对抗过强或误伤 gloss，可考虑降低 lambda 或暂缓 SRM。
如果 S5 gloss acc 更好但 signer probe 没降，说明提升可能来自训练扰动，需谨慎解释。
```

---

## 十四、验收标准

S5 完成需要满足：

```text
1. 完全复用 S3 split，没有重新划分数据
2. 使用 S3_base 模型规模
3. 主干 cnn_output 原样进入 Transformer
4. channel attention 只作用于 signer branch
5. channel attention 结构固定为 Linear(256,64)-GELU-Linear(64,256)-Sigmoid
6. signer_feature = cnn_pooled * channel_gate
7. GRL 接在 signer_feature 后、signer classifier 前
8. signer classifier 是 Linear(256, num_train_signers)
9. 实现真实 GRL autograd backward 反转梯度
10. total_loss = gloss_loss + 0.1 * signer_loss
11. lambda_grl = 1.0
12. lambda_signer_loss = 0.1
13. val/test 不计算 signer loss，不计算 signer accuracy
14. best checkpoint 只按 val_gloss_accuracy 选择
15. 执行 post-hoc linear signer probe，并与 S3b/S4a 对比
16. 生成 checkpoint、log、metrics、figures、report
17. 报告中显式与 S3_base、S4_CNN_GRL、S3b/S4a probe 结果对比
18. 报告同步保存到 agent_report/S5_channel_attn_grl_report.md
```

---

## 十五、注意事项

1. S5 是 attention-enhanced GRL branch，不是 feature subtraction SRM。
2. 不要修改主干送入 Transformer 的 cnn_output。
3. 不要使用 temporal attention 或 duration 信息。
4. 不要把 channel gate 解释为绝对因果通道重要性；它只是模型训练出的 branch attention 权重。
5. 不要通过 `loss = gloss_loss - signer_loss` 实现对抗。
6. 不要对 val/test signer 做 signer classification 评估。
7. 不要把 train signer accuracy 高/低单独解释为 GRL 成败，必须结合 post-hoc probe。
8. 如果 channel_gate_mean 长期接近 0 或 1，说明 attention 可能饱和，需要在报告中记录，但不要自行修改结构。
9. 如果 gloss accuracy 明显下降，报告中如实记录，不要自行调参重跑。
10. S5 只做单一实验，不扩展为多 lambda 或多结构矩阵。
