# task_S4.md

## 任务名称

S4：在 S3_base backbone 的 CNN 输出后接入 GRL signer adversarial branch，验证去 signer 约束对 signer-independent gloss 分类的影响

---

## 任务背景

S3 阶段已经完成 Small / Base / Large 三组 baseline backbone 训练，其中 S3_base 的结果为：

```text
S3_base:
  train acc = 0.9257
  val acc   = 0.7431
  test acc  = 0.7068
```

S3a PCA 诊断显示：S3_base 的 Transformer / Final Embedding 在 PCA 前两个主成分上主要呈现 gloss 结构，signer 结构不明显。

S3b signer classifier probe 进一步显示：

```text
cnn_output_pooled:
  linear probe test acc = 0.8212
  mlp probe test acc    = 0.9055

transformer_output_pooled:
  linear probe test acc = 0.5052
  mlp probe test acc    = 0.7650

final_embedding:
  linear probe test acc = 0.5052
  mlp probe test acc    = 0.7650
```

这说明：

1. S3_base 的 CNN 层局部时序特征中存在非常强的 signer 可读信息。
2. Transformer 会削弱部分线性 signer 信息，但并未完全去除 signer 信息。
3. PCA 中 signer 不明显，不代表 embedding 中不存在 signer 信息。
4. 后续应优先在 **CNN 输出后、Transformer 输入前** 加入 GRL signer adversarial branch。

S4 的目标是：

```text
在 S3_base 结构基础上，
在 CNN output 后接入 GRL + signer classifier，
通过 signer adversarial loss 抑制 CNN 层中的 signer 可判别信息，
并观察 signer-independent gloss classification 的 val/test 表现是否提升。
```

---

## 一、核心实验问题

S4 需要回答：

```text
在 S3_base 的 CNN 输出后加入 GRL signer adversarial branch，
是否能够减少 signer-specific 信息，
并提升或稳定 signer-independent gloss 分类性能？
```

具体关注：

```text
1. S4_CNN_GRL 的 val/test gloss accuracy 是否优于 S3_base。
2. S4_CNN_GRL 的 train-val gap 是否小于 S3_base。
3. 加入 GRL 后，模型是否仍能正常学习 gloss。
4. CNN 层 signer 信息是否被抑制。
5. GRL 是否导致 gloss discriminative feature 被过度破坏。
```

---

## 二、任务边界

S4 是正式训练任务，不是 probe 诊断任务。

S4 允许：

```text
训练 S3_base backbone
训练 gloss classifier
训练新增的 signer classifier branch
使用 GRL 反转 signer loss 传回 backbone 的梯度
```

S4 不允许：

```text
使用完整 SRM attention/subtraction 模块
使用 ArcFace
使用 contrastive loss
使用 center loss
使用 class weight
使用 signer_id 作为 gloss classifier 输入
修改 train / val / test split
重新设计模型主干
加入额外数据增强策略
改动 S3_train 中已有结果
```

S4 只实现一个明确实验：

```text
S4_CNN_GRL:
  S3_base backbone
  CNN output 后接 GRL
  GRL 后接 linear signer classifier
```

不要实现多个位置对比，不要实现 final_embedding GRL，不要实现 dual GRL。后续如果需要再单独新建任务。

---

## 三、输入依赖

### 3.1 复用 S3 数据和 split

S4 必须复用 S3 的 train / val / test split：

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

S4 使用 signer-independent split 评估 gloss 泛化能力。

训练启动前必须做 preflight check，并把检查结果写入 report：

```text
train/val/test csv 均存在
csv 中 path / processed_path 指向的 npz 均存在
所有训练样本 low_quality == 0
train/val/test signer 两两不重叠
val/test 中不存在 train 未见 gloss
每个 npz 的 sequence shape = [64, 124, 3]
每个 npz 的 valid_mask shape = [64, 124]
```

任一检查失败必须停止训练，不允许静默跳过异常样本。

### 3.2 使用 S2b 归一化数据

输入数据仍然来自 S2b：

```text
data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/train.csv
data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/sequences/<participant_id>/<sequence_id>.npz
```

但实际训练样本必须以 S3 split csv 中的样本为准。

每个 `.npz` 至少包含：

```text
sequence      # [64, 124, 3]
valid_mask    # [64, 124]
```

模型输入：

```text
sequence.reshape(64, 124 * 3) = [64, 372]
```

### 3.3 复用 S3_base 模型配置

S4 主干结构必须使用 S3_base 的模型规模：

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

### 3.4 checkpoint 初始化策略

S4 默认从头训练，不加载 S3_base checkpoint。

原因：

```text
S4 是加入 GRL 后的联合训练任务。
如果直接从已经收敛的 S3_base checkpoint 开始，CNN 特征中 signer 信息已经高度形成，GRL 可能较难重新塑形早期特征。
从头训练可以让 gloss loss 和 adversarial signer loss 同步约束 backbone。
```

因此 S4 训练时：

```text
initialize_from_s3_base_checkpoint = False
```

如果实现中保留 checkpoint 初始化参数，默认必须为 False，并在报告中记录。

---

## 四、标签定义

S4 同时有两个监督目标：

```text
1. gloss classification label
2. signer classification label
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

S4 中 signer adversarial branch 的 signer classifier 只在训练阶段使用。

由于 S3 split 是 signer-independent：

```text
train signer 与 val/test signer 不重叠
```

所以 S4 的 signer classifier label space 只能基于 train split 的 signer 构建：

```text
signer_to_idx = sorted unique participant_id from S3_train/splits/train.csv
idx_to_signer = inverse mapping
num_train_signers = len(signer_to_idx)
```

S4 训练时只对 train split 计算 signer loss。

S4 验证/测试时：

```text
不对 val/test 计算 signer loss
不计算 val/test signer accuracy
不要求 val/test signer 在 signer_to_idx 中
```

原因：

```text
val/test signer 是未见 signer，不属于训练 signer classifier 的类别空间。
S4 的最终评价指标是 signer-independent gloss accuracy，而不是 signer classification accuracy。
```

训练日志中可以记录 train signer accuracy，但它只用于监控 signer classifier 是否在学习，不能作为最终模型选择指标。

---

## 五、模型结构

### 5.1 主结构

S4 使用 S3_base 主干，并在 CNN output 后插入 GRL signer adversarial branch。

整体结构：

```text
Input x [B, 64, 372]
  ↓
1D-CNN blocks
  ↓
cnn_output [B, 64, 256]
  ├──────────────────────────────────────────────┐
  │                                              │
  │  Signer adversarial branch                   │
  │  masked temporal mean pooling                │
  │    ↓                                         │
  │  cnn_output_pooled [B, 256]                  │
  │    ↓                                         │
  │  GRL(lambda_grl)                             │
  │    ↓                                         │
  │  Linear signer classifier                    │
  │    ↓                                         │
  │  signer_logits [B, num_train_signers]        │
  │                                              │
  └──────────────────────────────────────────────┘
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

### 5.2 GRL 插入位置

GRL 必须接在：

```text
cnn_output masked temporal mean pooling 之后
signer classifier 之前
```

也就是：

```python
cnn_output = self.cnn(x)                         # [B, T, 256]
cnn_pooled = masked_mean_pool(cnn_output, mask)  # [B, 256]
rev_feat = grad_reverse(cnn_pooled, lambda_grl)
signer_logits = self.signer_classifier(rev_feat)
```

不要把 GRL 接在：

```text
输入层
CNN block 内部
Transformer output 后
final_embedding 后
gloss classifier 前
```

本任务只做 CNN 后 GRL。

### 5.3 CNN output pooling

signer branch 使用 `cnn_output` 的 masked temporal mean pooling。

frame mask 规则必须与 S3 一致：

```python
frame_mask = valid_mask.any(axis=1)  # [64]
```

masked mean pooling：

```python
def masked_mean_pool(x, frame_mask):
    # x: [B, T, C]
    # frame_mask: [B, T], True for valid frames
    mask = frame_mask.float().unsqueeze(-1)      # [B, T, 1]
    denom = mask.sum(dim=1).clamp(min=1.0)       # [B, 1]
    pooled = (x * mask).sum(dim=1) / denom       # [B, C]
    return pooled
```

如果某个样本所有帧都无效，跳过该样本并记录。正常情况下不应出现。

### 5.4 Signer classifier 结构

S4 signer classifier 必须使用 **linear classifier**，不要使用 MLP。

结构：

```text
Input: cnn_output_pooled [B, 256]
  ↓
Linear(256, num_train_signers)
  ↓
signer_logits
```

原因：

```text
S3b 显示 CNN 层 signer 信息已经高度线性可读，linear probe test acc = 82.12%。
S4 先使用最简单的 linear domain classifier，避免引入过强非线性对抗分支导致 gloss 特征被过度破坏。
```

禁止在 S4 中自行改成 MLP signer classifier。

### 5.5 forward 输出

模型 forward 必须返回：

```text
gloss_logits
signer_logits
cnn_output
transformer_output
final_embedding
```

建议返回 dict：

```python
{
    "gloss_logits": gloss_logits,
    "signer_logits": signer_logits,
    "cnn_output": cnn_output,
    "transformer_output": transformer_output,
    "final_embedding": final_embedding,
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
backward 将从 signer loss 传回 backbone 的梯度乘以 -lambda_grl
```

### 6.2 PyTorch 实现

必须使用自定义 autograd Function 实现：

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

不要使用 detach 近似 GRL。

不要把 signer loss 写成负数来替代 GRL。

正确方式是：

```text
loss = gloss_loss + lambda_signer_loss * signer_loss
```

其中梯度反转只在 `grad_reverse()` 中完成。

### 6.3 lambda_grl 与 lambda_signer_loss 区分

S4 中有两个不同系数：

```text
lambda_grl:
  控制 signer loss 传回 backbone 时的梯度反转强度

lambda_signer_loss:
  控制 signer_loss 在总 loss 中的权重
```

本任务固定：

```text
lambda_grl = 1.0
lambda_signer_loss = 0.1
```

总损失：

```python
total_loss = gloss_loss + lambda_signer_loss * signer_loss
```

注意：

```text
不要把 lambda_grl 和 lambda_signer_loss 合并。
不要设置 lambda_grl schedule。
不要设置动态 lambda。
不要自行搜索多个 lambda。
```

S4 只跑一个固定设置。

### 6.4 梯度方向解释

训练过程中：

```text
signer classifier:
  通过 signer_loss 正常学习预测 train signer

CNN backbone:
  通过 GRL 收到反向 signer 梯度
  被优化为减少 cnn_output 中的 train signer 可判别信息

gloss branch:
  通过 gloss_loss 正常学习 gloss 分类
```

因此 signer branch 的目标不是让 signer classifier 变差，而是让 backbone 隐藏 signer 信息。

---

## 七、Loss 设计

### 7.1 gloss loss

gloss loss 使用普通 Cross Entropy：

```python
gloss_loss = CrossEntropyLoss(gloss_logits, gloss_label)
```

不使用 class weight。

### 7.2 signer loss

signer loss 只在 train split 中计算：

```python
signer_loss = CrossEntropyLoss(signer_logits, signer_label)
```

S4 的训练 dataloader 是 train split，因此训练时每个 batch 都可以计算 signer_loss。

验证/测试时：

```text
只计算 gloss_loss 和 gloss accuracy
不计算 signer_loss
不计算 signer accuracy
```

### 7.3 total loss

总损失固定为：

```python
total_loss = gloss_loss + 0.1 * signer_loss
```

其中：

```text
lambda_grl = 1.0
lambda_signer_loss = 0.1
```

不要使用：

```text
gloss_loss - signer_loss
负 signer loss
动态 loss 权重
warm-up loss 权重
多个 lambda 对照
```

### 7.4 训练阶段记录

训练日志中每个 epoch 必须记录：

```text
train_total_loss
train_gloss_loss
train_signer_loss
train_gloss_accuracy
train_signer_accuracy
val_gloss_loss
val_gloss_accuracy
test_gloss_loss
test_gloss_accuracy
learning_rate
```

其中：

```text
train_signer_accuracy 仅用于监控 signer classifier 训练状态
不能用于 early stopping
不能用于选择 best checkpoint
```

test_gloss_loss 和 test_gloss_accuracy 只允许作为观察指标记录，不得参与 early stopping、checkpoint 选择或任何超参数调整。

---

## 八、训练设置

S4 使用与 S3_base 尽量一致的训练设置。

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
```

选择 checkpoint。

### 9.2 保存内容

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
S4_cnn_grl/checkpoints/S4_cnn_grl_best.pth
```

---

## 十、评估指标

S4 评估必须与 S3_base 对齐，至少记录：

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
```

额外记录：

```text
train signer loss
train signer accuracy
```

但不要用 signer acc 做模型选择。

### 10.1 与 S3_base 对比

报告中必须显式对比：

```text
S3_base val accuracy = 0.7431
S3_base test accuracy = 0.7068
S3_base train accuracy = 0.9257
```

并计算：

```text
S4_val_acc - S3_base_val_acc
S4_test_acc - S3_base_test_acc
S4_train_val_gap - S3_base_train_val_gap
```

### 10.2 可选的 S3b-style post-hoc signer probe

S4 训练完成后，建议进行一个轻量后验检查：

```text
复用 S3b 的 linear probe 流程
只对 S4 的 cnn_output_pooled 和 final_embedding 做 linear signer probe
```

目的：

```text
观察 S4 是否降低了 signer 信息可读性
```

如果时间不足，可以不做；但如果做了，必须放在：

```text
S4_cnn_grl/posthoc_probe/
```

如果执行 post-hoc probe，必须保证与 S3b probe 口径一致：

```text
复用 S3b 的 probe split 规则
复用 S3b 的 signer_to_idx 构建规则
复用 S3b 的 linear probe 训练超参数
至少输出 cnn_output_pooled linear probe test acc
至少输出 final_embedding linear probe test acc
```

报告中必须与当前 S3b baseline 显式对比：

```text
S3b cnn_output_pooled linear probe test acc = 0.8212
S3b final_embedding linear probe test acc = 0.5052
```

注意：

```text
post-hoc probe 是训练结束后的诊断，不参与 S4 模型训练和 checkpoint 选择。
```

---

## 十一、可视化要求

S4 至少生成：

```text
1. train/val gloss loss 曲线
2. train/val gloss accuracy 曲线
3. train signer loss 曲线
4. train signer accuracy 曲线
5. test gloss confusion matrix
6. final_embedding PCA 按 gloss 着色
7. final_embedding PCA 按 signer 着色
```

PCA 规则：

```text
只在 train final_embedding 上 fit StandardScaler 和 PCA
transform train / val / test
同一张图中画 train / val / test 三个子图或三列 panel
三组数据必须使用同一套 StandardScaler 和 PCA 坐标系
gloss 着色图按 gloss label 着色
signer 着色图按 participant_id 着色
```

如果时间允许，也生成：

```text
cnn_output_pooled PCA 按 gloss / signer 着色
```

---

## 十二、输出目录结构

S4 所有文件放在项目根目录：

```text
S4_cnn_grl/
  README.md
  configs/
    S4_cnn_grl.yaml
  src/
    grl.py
    dataset.py
    models.py
    train.py
    evaluate.py
    visualize.py
    utils.py
  checkpoints/
    S4_cnn_grl_best.pth
  logs/
    S4_cnn_grl_train_log.csv
  results/
    S4_cnn_grl_metrics.json
    S4_vs_S3_base_comparison.json
  figures/
    S4_cnn_grl_loss_accuracy.png
    S4_cnn_grl_signer_loss_accuracy.png
    S4_cnn_grl_confusion_matrix.png
    S4_cnn_grl_final_embedding_pca_gloss.png
    S4_cnn_grl_final_embedding_pca_signer.png
  reports/
    S4_cnn_grl_report.md
```

任务完成后，还需要同步保存最终报告到：

```text
agent_report/S4_cnn_grl_report.md
```

如果执行了 post-hoc signer probe，则额外保存：

```text
S4_cnn_grl/posthoc_probe/
  results/
  figures/
  reports/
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
```

### 13.2 模型结构

记录：

```text
backbone = S3_base
GRL 插入位置 = CNN output masked pooling 后、signer classifier 前
cnn_channels
kernel_size
transformer_hidden_dim
transformer_heads
transformer_layers
transformer_ffn_dim
dropout
signer classifier 结构
num_gloss
num_train_signers
parameter count
```

### 13.3 GRL 与 Loss

必须明确写明：

```text
GRL forward: identity
GRL backward: -lambda_grl * gradient
lambda_grl = 1.0
lambda_signer_loss = 0.1
total_loss = gloss_loss + 0.1 * signer_loss
signer loss 只在 train split 中计算
val/test 不计算 signer loss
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
是否从 S3_base checkpoint 初始化
```

其中：

```text
是否从 S3_base checkpoint 初始化 = False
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
```

### 13.6 与 S3_base 对比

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
S4_cnn_grl
```

### 13.7 可视化文件索引

列出：

```text
loss/accuracy curve
signer loss/accuracy curve
confusion matrix
PCA gloss figure
PCA signer figure
```

### 13.8 客观结论

报告可以写：

```text
S4 是否提升 val/test accuracy
S4 是否降低 train-val gap
S4 是否导致 train accuracy 明显下降
S4 的 train signer accuracy 变化趋势
PCA 中 gloss/signature 结构是否明显变化
```

不要写没有数据支撑的主观判断。

### 13.9 后续建议

根据结果给出建议：

```text
如果 S4 val/test 提升且 train-val gap 下降，建议继续尝试 lambda 对照或 light-SRM。
如果 S4 signer 信息下降但 gloss acc 也下降，建议减小 lambda_signer_loss。
如果 S4 无提升，建议后续尝试 final_embedding GRL 或重新分析 hard pairs / gloss variance。
```

---

## 十四、验收标准

S4 完成需要满足：

```text
1. 完全复用 S3 split，没有重新划分数据
2. 使用 S3_base 模型规模
3. GRL 只接在 CNN output masked pooling 后、signer classifier 前
4. signer classifier 是 Linear(256, num_train_signers)
5. 实现真实 GRL autograd backward 反转梯度
6. total_loss = gloss_loss + 0.1 * signer_loss
7. lambda_grl = 1.0
8. lambda_signer_loss = 0.1
9. val/test 不计算 signer loss，不计算 signer accuracy
10. best checkpoint 只按 val_gloss_accuracy 选择
11. 生成 checkpoint、log、metrics、figures、report
12. 报告中显式与 S3_base 结果对比
13. 报告同步保存到 agent_report/S4_cnn_grl_report.md
```

---

## 十五、注意事项

1. GRL 不是普通 classifier branch；关键是 backward 反转梯度。
2. 不要通过 `loss = gloss_loss - signer_loss` 来实现对抗。
3. 不要对 val/test signer 做分类评估，因为 val/test signer 未出现在 train signer label space 中。
4. 不要把 train signer accuracy 低解释为模型失败；GRL 的目标是让 backbone 隐藏 signer 信息，同时 signer classifier 仍尝试学习。
5. 不要把 train signer accuracy 高直接解释为 GRL 无效；signer classifier 与 backbone 是对抗关系，需要结合后验 probe 判断。
6. 如果 gloss accuracy 明显下降，可能是 signer adversarial 过强，报告中如实记录，不要自行调参重跑。
7. S4 只做 CNN 后 GRL 单一实验，不要扩展为多实验矩阵。
