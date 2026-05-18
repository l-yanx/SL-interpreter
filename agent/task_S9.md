# task_S9.md

## 任务名称

S9：基于 S5_ChannelAttn_GRL 的 softmax 系列炼丹实验，进行 lambda / dropout / label smoothing / normalized softmax / weight decay 受控 ablation

---

## 任务背景

当前主线模型为 S5_ChannelAttn_GRL。S5 在不显著降低 final embedding signer probe 的情况下，取得了当前较好的整体效果：

```text
S5_ChannelAttn_GRL:
  train Top-1 = 0.8766
  val Top-1   = 0.7421
  test Top-1  = 0.7288
  train-val gap = 0.1345
```

S6 Top-k 诊断显示：

```text
train:
  Top-1 = 0.877
  Top-3 = 0.982
  Top-5 = 0.991

val:
  Top-1 = 0.742
  Top-3 = 0.923
  Top-5 = 0.955

test:
  Top-1 = 0.729
  Top-3 = 0.904
  Top-5 = 0.939
```

S6 的 Top-k gap：

```text
Top-1 train-val gap = 0.135
Top-3 train-val gap = 0.058
Top-5 train-val gap = 0.036
```

S7 hard pair analysis 说明：

```text
1. S5 的 embedding 已经基本成形。
2. test Top-5 很高，说明正确 gloss 大多已经进入候选集合。
3. Top-1 错误中大量样本真实类位于 rank=2。
4. 当前主要瓶颈是 Top-1 排序边界、hard pairs 和跨 signer 边界稳定性。
```

S8a 冻结 embedding 训练 margin head 的结果说明：

```text
1. CosFace head-only 有小幅正向信号（test Top-1 +0.0072），但未达到预设明显提升阈值 0.010。
2. head-only 不能充分解决 embedding 空间中 hard pair 过近的问题。
3. 直接进入复杂 margin joint training 之前，可以先回到 S5 softmax 框架下做受控炼丹。
```

因此 S9 回到 S5 结构，不改 backbone 主结构，不使用 ArcFace / CosFace，不做 feature subtraction，只做 softmax 系列的受控 ablation。

S9 的目标：

```text
在保持 S5 已经成形的 embedding 和高 Top-5 候选覆盖的基础上，
通过 lambda、dropout、label smoothing、normalized softmax、weight decay 等手段，
降低 Top-1 过拟合，
提升 val/test Top-1，
改善 hard pairs，
同时避免 Top-5 明显下降。
```

---

## 一、核心实验问题

S9 需要回答：

```text
1. S5 的 Top-1 过拟合能否通过 softmax 系列正则化降低？
2. dropout 是否能减少 train-val gap 并保持 Top-5？
3. label smoothing 是否能降低分类头过度自信并改善 hard pair 排序？
4. normalized softmax 是否能在不加 margin 的情况下稳定 embedding/logit 尺度？
5. lambda_signer_loss 的强弱是否影响 S5 ChannelAttn_GRL 的泛化表现？
6. 更强 weight decay 是否能降低边界过拟合？
7. 哪一种 softmax 改动最适合作为 S5 的后续主线？
```

---

## 二、任务边界

S9 是 S5 结构上的受控训练实验。

允许：

```text
使用 S5_ChannelAttn_GRL 的模型结构
从头训练 S5 结构
调整 lambda_signer_loss
调整 dropout
调整 label_smoothing
调整 classifier 是否使用 normalized softmax
调整 weight_decay
记录 channel_gate_mean/std
计算 Top-1 / Top-3 / Top-5
分析 rank distribution 和 hard pairs
```

禁止：

```text
使用 ArcFace
使用 CosFace
使用 additive angular margin
使用 contrastive loss
使用 center loss
使用 hard-pair loss
使用 feature subtraction
修改主干 cnn_output 输入 Transformer 的路径
使用 temporal attention
使用 duration 信息
重新划分 train/val/test split
使用 test 指标选择 checkpoint
修改 S5/S6/S7/S8a 已有结果
```

S9 不做：

```text
post-hoc signer probe
新的 signer classifier probe
SRM feature removal
joint margin training
```

S9 的所有实验都必须保持：

```text
主干 cnn_output 原样进入 Transformer
channel attention 只作用于 signer branch
signer branch = masked mean pooling -> channel gate -> pooled * gate -> GRL -> linear signer classifier
```

---

## 三、输入依赖

### 3.1 复用 S3 split

S9 必须复用 S3/S5 的 signer-independent split：

```text
S3_train/splits/train.csv
S3_train/splits/val.csv
S3_train/splits/test.csv
```

禁止重新划分数据。

必须检查：

```text
train_signers ∩ val_signers = ∅
train_signers ∩ test_signers = ∅
val_signers ∩ test_signers = ∅
```

### 3.2 使用 S2b 归一化数据

输入数据仍来自 S2b：

```text
data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/
```

实际样本以 S3 split csv 中 `processed_path` 为准。

每个 `.npz` 至少包含：

```text
sequence      # [64, 124, 3]
valid_mask    # [64, 124]
```

模型输入：

```text
sequence.reshape(64, 124 * 3) = [64, 372]
frame_mask = valid_mask.any(axis=1)
```

### 3.3 参考 S5 / S6 / S7 / S8a 产物

S9 需要读取以下文件用于 baseline 对比和 hard pair 分析：

```text
S5_channel_attn_grl/results/S5_channel_attn_grl_metrics.json
S5_channel_attn_grl/reports/S5_channel_attn_grl_report.md

S6_topk_analysis/results/topk_summary_metrics.json
S6_topk_analysis/results/test_top1_confusion_pairs.csv
S6_topk_analysis/results/test_top_confusion_pairs_top20.csv

S7_hard_pair_analysis/results/hard_pair_list.csv
S7_hard_pair_analysis/results/hard_pair_center_distance.csv

S8a_margin_head/reports/S8a_margin_head_report.md
```

如果 S6/S7/S8a 产物不存在，S9 训练仍可执行，但对应对比部分必须跳过并在报告中说明。

---

## 四、preflight check

S9 开始前必须执行 preflight check，并写入总报告：

```text
train/val/test csv 均存在
csv 中 processed_path 指向的 npz 均存在
train/val/test signer 两两不重叠
val/test 中不存在 train 未见 gloss
每个 npz 的 sequence shape = [64, 124, 3]
每个 npz 的 valid_mask shape = [64, 124]
num_gloss = 80
train signer 数量 = 17
所有实验配置数量 = 11（1 个 S5 control retrain + 10 个 ablation）
每个实验只修改指定变量
```

任一核心检查失败必须停止。

---

## 五、基础模型结构

S9 所有实验使用 S5_ChannelAttn_GRL 结构。

实现要求：

```text
S9 必须在 S9_softmax_ablation/src/ 中复制或改造 S5 代码。
不得直接修改 S5_channel_attn_grl/src/ 中的既有文件。
当前 S5 train.py 中 dropout、CrossEntropyLoss、classifier 类型、每 epoch test 评估等口径不满足 S9；
S9 代码必须显式参数化 dropout、label_smoothing、classifier_type、weight_decay、lambda_signer_loss。
```

### 5.1 Backbone

固定使用 S3_base / S5 主干规模：

```text
input_dim = 372
cnn_channels = [128, 256, 256]
kernel_size = 5
transformer_hidden_dim = 256
transformer_heads = 4
transformer_layers = 2
transformer_ffn_dim = 512
dropout = 按实验配置
```

主干路径：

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
gloss classifier
  ↓
gloss_logits [B, 80]
```

### 5.2 Channel attention signer branch

所有实验保持 S5 的 signer branch：

```text
cnn_output [B, 64, 256]
  ↓
masked temporal mean pooling
  ↓
cnn_pooled [B, 256]
  ↓
channel attention gate
  ↓
channel_gate [B, 256]
  ↓
signer_feature = cnn_pooled * channel_gate
  ↓
GRL(lambda_grl=1.0)
  ↓
Linear(256, num_train_signers)
  ↓
signer_logits
```

Channel attention 固定为：

```text
Linear(256, 64)
GELU
Linear(64, 256)
Sigmoid
```

禁止改为：

```text
temporal attention
Conv1d attention
multi-head attention
feature subtraction
gate lower bound
gate regularization
```

---

## 六、Gloss classifier 类型

S9 有两种 classifier 类型：

### 6.1 ordinary softmax classifier

普通线性分类头：

```text
Linear(256, 80)
```

训练 loss：

```python
gloss_loss = CrossEntropyLoss(label_smoothing=配置值)
```

推理：

```python
logits = classifier(final_embedding)
```

### 6.2 normalized softmax classifier

normalized softmax 只做归一化，不加 margin。

结构：

```text
classifier_weight: [80, 256]
scale: 30.0
```

训练和推理均使用：

```python
x_norm = F.normalize(final_embedding, dim=1)
w_norm = F.normalize(classifier_weight, dim=1)
logits = scale * F.linear(x_norm, w_norm)
gloss_loss = CrossEntropyLoss(label_smoothing=配置值)
```

weight decay 口径：

```text
normalized softmax 实验中，weight_decay 仍作用于所有 trainable parameters，
包括 classifier_weight。
不得为 normalized softmax 单独改变 optimizer parameter groups。
```

固定：

```text
scale = 30.0
margin = none
```

禁止：

```text
CosFace margin
ArcFace margin
label-dependent margin
eval/test 使用 label
```

---

## 七、Loss 设计

每个实验都使用：

```python
total_loss = gloss_loss + lambda_signer_loss * signer_loss
```

其中：

```text
gloss_loss = CE(gloss_logits, gloss_label, label_smoothing=配置值)
signer_loss = CE(signer_logits, signer_label)
lambda_grl = 1.0
lambda_signer_loss = 按实验配置
```

注意：

```text
signer loss 只在 train split 计算。
val/test 不计算 signer loss，也不计算 val/test signer accuracy。
val/test signer_label 可能为 -1，不得送入 signer CrossEntropyLoss。
label smoothing 只作用于 gloss loss，不作用于 signer loss。
label smoothing 只影响训练 loss；所有评估 Top-k 仍基于普通 eval logits 排序。
```

禁止：

```text
gloss_loss - signer_loss
负 signer loss
class weight
hard-pair weight
contrastive loss
center loss
gate sparsity loss
```

---

## 八、10 组实验配置

S9 必须训练以下 10 个实验。每个实验从头训练，不加载 S5 checkpoint。

此外必须训练 1 个同代码同环境 control：

### S9_control_s5_retrain

```text
experiment_name = S9_control_s5_retrain
lambda_signer_loss = 0.1
dropout = 0.2
label_smoothing = 0.0
classifier_type = ordinary_softmax
weight_decay = 1e-4
```

目的：

```text
复现 S5 配置，作为同一 S9 代码路径和当前环境下的 control。
S5 historical baseline 仍作为历史对比，但 S9 ablation 的主要受控比较应优先参考 S9_control_s5_retrain。
```

### S9a_lambda_0.05

```text
experiment_name = S9a_lambda_0.05
lambda_signer_loss = 0.05
dropout = 0.2
label_smoothing = 0.0
classifier_type = ordinary_softmax
weight_decay = 1e-4
```

目的：

```text
测试更弱 signer adversarial regularization 是否保留更多 gloss-useful 信息。
```

### S9b_lambda_0.2

```text
experiment_name = S9b_lambda_0.2
lambda_signer_loss = 0.2
dropout = 0.2
label_smoothing = 0.0
classifier_type = ordinary_softmax
weight_decay = 1e-4
```

目的：

```text
测试更强 signer branch 在 gate 可能塌缩的情况下是否能提高泛化。
```

### S9c_dropout_0.3

```text
experiment_name = S9c_dropout_0.3
lambda_signer_loss = 0.1
dropout = 0.3
label_smoothing = 0.0
classifier_type = ordinary_softmax
weight_decay = 1e-4
```

目的：

```text
中等 dropout，直接针对 Top-1 train-val gap。
```

### S9d_dropout_0.4

```text
experiment_name = S9d_dropout_0.4
lambda_signer_loss = 0.1
dropout = 0.4
label_smoothing = 0.0
classifier_type = ordinary_softmax
weight_decay = 1e-4
```

目的：

```text
更强 dropout，检查是否进一步降低过拟合或导致欠拟合。
```

### S9e_label_smoothing_0.05

```text
experiment_name = S9e_label_smoothing_0.05
lambda_signer_loss = 0.1
dropout = 0.2
label_smoothing = 0.05
classifier_type = ordinary_softmax
weight_decay = 1e-4
```

目的：

```text
轻 label smoothing，降低分类头过度自信。
```

### S9f_label_smoothing_0.1

```text
experiment_name = S9f_label_smoothing_0.1
lambda_signer_loss = 0.1
dropout = 0.2
label_smoothing = 0.10
classifier_type = ordinary_softmax
weight_decay = 1e-4
```

目的：

```text
强 label smoothing，测试更强置信度正则。
```

### S9g_norm_softmax

```text
experiment_name = S9g_norm_softmax
lambda_signer_loss = 0.1
dropout = 0.2
label_smoothing = 0.0
classifier_type = normalized_softmax
normalized_softmax_scale = 30.0
weight_decay = 1e-4
```

目的：

```text
稳定 embedding / classifier 权重尺度，不加 margin。
```

### S9h_norm_softmax_label_smoothing_0.05

```text
experiment_name = S9h_norm_softmax_label_smoothing_0.05
lambda_signer_loss = 0.1
dropout = 0.2
label_smoothing = 0.05
classifier_type = normalized_softmax
normalized_softmax_scale = 30.0
weight_decay = 1e-4
```

目的：

```text
组合 normalized softmax 与轻 label smoothing。
```

### S9i_dropout_0.3_label_smoothing_0.05

```text
experiment_name = S9i_dropout_0.3_label_smoothing_0.05
lambda_signer_loss = 0.1
dropout = 0.3
label_smoothing = 0.05
classifier_type = ordinary_softmax
weight_decay = 1e-4
```

目的：

```text
组合中等 dropout 与轻 label smoothing，是本轮最重要的组合实验之一。
```

### S9j_weight_decay_5e-4

```text
experiment_name = S9j_weight_decay_5e-4
lambda_signer_loss = 0.1
dropout = 0.2
label_smoothing = 0.0
classifier_type = ordinary_softmax
weight_decay = 5e-4
```

目的：

```text
测试更强参数正则化。
```

---

## 九、训练设置

除实验配置指定项外，所有实验共享以下训练设置：

```text
seed = 42
optimizer = AdamW
learning_rate = 5e-4
batch_size = 64
max_epochs = 50
early_stopping = True
early_stopping_metric = val_top1_accuracy
early_stopping_mode = max
early_stopping_patience = 10
scheduler = None
loss_gloss = CrossEntropyLoss(label_smoothing=配置值)
loss_signer = CrossEntropyLoss
lambda_grl = 1.0
class_weight = None
num_workers = 4
mixed_precision = False
gradient_clip_norm = 1.0
```

如果显存不足，允许：

```text
batch_size = 32
```

但必须在对应实验 report 中记录实际 batch size。

训练期间评估口径：

```text
每个 epoch 只允许评估 train / val。
test split 只能在 best checkpoint 根据 val_top1 固定后，做一次最终评估和诊断分析。
训练日志中不得逐 epoch 写入 test accuracy / test loss。
```

禁止 agent 自行修改：

```text
learning_rate
batch_size
max_epochs
early_stopping_metric
early_stopping_patience
optimizer
model size
attention structure
lambda_grl
```

除非代码无法运行，且必须在报告中说明。

---

## 十、checkpoint 选择

每个实验的 best checkpoint 只能根据：

```text
val_top1_accuracy
```

选择。

禁止根据：

```text
test accuracy
test Top-5
hard pair result
train loss
gate mean
```

选择 checkpoint。

checkpoint 保存路径：

```text
S9_softmax_ablation/checkpoints/<experiment_name>_best.pth
```

checkpoint 至少包含：

```text
model_state_dict
optimizer_state_dict
epoch
best_val_top1_accuracy
config
label_to_idx
idx_to_label
signer_to_idx
idx_to_signer
```

Resume / overwrite 规则：

```text
run_ablation.py 必须支持跳过已完成且 checkpoint/results 完整的实验。
如果需要重跑已完成实验，必须显式传入 --overwrite。
单个实验失败时，记录失败原因后继续后续实验，不允许静默跳过。
失败记录保存到：
  S9_softmax_ablation/results/failed_experiments.csv
```

---

## 十一、评估指标

每个实验必须在 train / val / test 上计算：

```text
top1_acc
top3_acc
top5_acc
top5_minus_top1

top1_train_val_gap
top3_train_val_gap
top5_train_val_gap

top1_val_test_gap
top3_val_test_gap
top5_val_test_gap

train_gloss_loss
val_gloss_loss
test_gloss_loss

train_signer_loss
train_signer_accuracy

channel_gate_mean
channel_gate_std
channel_gate_min
channel_gate_max
best_epoch
parameter_count
```

必须与 S5 baseline 对比：

```text
S5 baseline:
  train top1 = 0.8766
  train top3 = 0.9817
  train top5 = 0.9908
  val top1 = 0.7421
  val top3 = 0.9233
  val top5 = 0.9553
  test top1 = 0.7288
  test top3 = 0.9042
  test top5 = 0.9386
  top1 train-val gap = 0.1345
```

主要比较口径：

```text
历史 S5 baseline 用于纵向对比。
S9_control_s5_retrain 用于同代码同环境下的主要 ablation control。
报告中必须同时列出 delta_vs_S5_historical 和 delta_vs_S9_control。
```

---

## 十二、Rank distribution 分析

每个实验必须统计 test split 的真实类 rank 分布：

```text
rank=1
rank=2
rank=3
rank=4
rank=5
rank>5
```

并与 S5 baseline 对比：

```text
S5 baseline test:
  rank=1  = 0.7288
  rank=2  = 0.1347
  rank=3  = 0.0409
  rank=4  = 0.0223
  rank=5  = 0.0121
  rank>5  = 0.0614
```

重点观察：

```text
rank=2 是否减少
rank>5 是否增加
```

---

## 十三、Hard pair 分析

如果存在 S7 hard_pair_list.csv，则每个实验必须统计 S7 hard pairs 在 test split 中的 confusion count。

输出：

```text
S9_softmax_ablation/results/hard_pair_comparison.csv
```

字段至少包含：

```text
true_gloss
pred_gloss
S5_count
S5_top5_contains_true_ratio
S5_mean_true_rank
S9_control_count
S9a_count
S9b_count
S9c_count
S9d_count
S9e_count
S9f_count
S9g_count
S9h_count
S9i_count
S9j_count
S9_control_top5_contains_true_ratio
S9a_top5_contains_true_ratio
...
S9j_top5_contains_true_ratio
S9_control_mean_true_rank
S9a_mean_true_rank
...
S9j_mean_true_rank
S9_control_delta_vs_S5
S9a_delta_vs_S5
...
S9j_delta_vs_S5
```

重点关注：

```text
wake -> awake
pen -> pencil
goose -> duck
hear -> listen
lips -> mouth
mouse -> shhh
kiss -> kitty
listen -> owl
home -> kiss
who -> shhh
```

---

## 十四、Per-gloss 分析

每个实验必须统计 test split per-gloss：

```text
gloss_name
num_samples
top1_acc
top3_acc
top5_acc
top5_minus_top1
```

输出：

```text
S9_softmax_ablation/results/per_gloss_metrics_<experiment_name>.csv
```

同时生成合并表：

```text
S9_softmax_ablation/results/per_gloss_comparison.csv
```

字段至少包含：

```text
gloss_name
S5_top1
S9_control_top1
S9a_top1
S9b_top1
...
S9j_top1
S9_control_delta_vs_S5
S9a_delta_vs_S5
...
S9j_delta_vs_S5
S9a_delta_vs_S9_control
...
S9j_delta_vs_S9_control
```

---

## 十五、判定标准

S9 使用以下判定标准。判定只用于报告描述，不用于 checkpoint 选择。
优先使用 `delta_vs_S9_control` 判断 ablation 是否有效；同时报告 `delta_vs_S5_historical`。

### 15.1 强正向

```text
test Top-1 提升 >= 0.010
且 test Top-5 下降 < 0.005
且 train-val Top-1 gap 不增大
```

### 15.2 可接受正向

满足任一：

```text
test Top-1 提升 0.005 ~ 0.010 且 test Top-5 不明显下降
```

或：

```text
test Top-1 基本持平，但 train-val Top-1 gap 缩小 >= 0.020，且 Top-5 不下降
```

### 15.3 负向

满足任一：

```text
test Top-1 下降
test Top-5 下降 >= 0.010
train-val Top-1 gap 明显增大
rank>5 明显增加
```

### 15.4 Top-5 明显下降

```text
相对 S5 baseline 同 split Top-5 下降 >= 0.010
```

---

## 十六、可视化要求

S9 至少生成以下图表：

```text
1. topk_accuracy_comparison_all.png
   - S5 historical + S9_control + S9a~S9j 的 train/val/test Top-1/Top-3/Top-5 对比

2. test_top1_bar.png
   - S5 historical + S9_control + S9a~S9j 的 test Top-1 诊断柱状图

3. test_top5_bar.png
   - S5 historical + S9_control + S9a~S9j 的 test Top-5 诊断柱状图

4. top1_gap_comparison.png
   - S5 historical + S9_control + S9a~S9j 的 Top-1 train-val gap / val-test gap

5. rank_distribution_comparison.png
   - S5 historical + S9_control + S9a~S9j 的 test rank bucket 分布

6. rank2_rankgt5_comparison.png
   - S5 historical + S9_control + S9a~S9j 的 rank=2 与 rank>5 对比

7. channel_gate_mean_std_comparison.png
   - S9_control + S9a~S9j 的 gate mean/std 对比

8. hard_pair_delta_top20.png
   - S7 top hard pairs 在 S9_control + S9a~S9j 下的 confusion count delta

9. per_gloss_delta_heatmap.png
   - gloss × experiment 的 test Top-1 delta heatmap

10. train_val_curve_best_candidates.png
   - 综合推荐前 3 个实验的 train/val 训练曲线，不包含逐 epoch test 曲线
```

图表保存到：

```text
S9_softmax_ablation/figures/
```

---

## 十七、输出目录结构

S9 所有文件放在项目根目录：

```text
S9_softmax_ablation/
  README.md
  configs/
    S9_ablation_matrix.yaml
    S9_control_s5_retrain.yaml
    S9a_lambda_0.05.yaml
    S9b_lambda_0.2.yaml
    S9c_dropout_0.3.yaml
    S9d_dropout_0.4.yaml
    S9e_label_smoothing_0.05.yaml
    S9f_label_smoothing_0.1.yaml
    S9g_norm_softmax.yaml
    S9h_norm_softmax_label_smoothing_0.05.yaml
    S9i_dropout_0.3_label_smoothing_0.05.yaml
    S9j_weight_decay_5e-4.yaml
  src/
    dataset.py
    grl.py
    models.py
    train_one_experiment.py
    run_ablation.py
    evaluate_topk.py
    analyze_hard_pairs.py
    visualize_ablation.py
    utils.py
  checkpoints/
    S9_control_s5_retrain_best.pth
    S9a_lambda_0.05_best.pth
    S9b_lambda_0.2_best.pth
    S9c_dropout_0.3_best.pth
    S9d_dropout_0.4_best.pth
    S9e_label_smoothing_0.05_best.pth
    S9f_label_smoothing_0.1_best.pth
    S9g_norm_softmax_best.pth
    S9h_norm_softmax_label_smoothing_0.05_best.pth
    S9i_dropout_0.3_label_smoothing_0.05_best.pth
    S9j_weight_decay_5e-4_best.pth
  logs/
    <experiment_name>_train_log.csv
  predictions/
    <experiment_name>_train_predictions_topk.csv
    <experiment_name>_val_predictions_topk.csv
    <experiment_name>_test_predictions_topk.csv
  results/
    ablation_summary_metrics.csv
    ablation_summary_metrics.json
    rank_distribution_comparison.csv
    hard_pair_comparison.csv
    per_gloss_comparison.csv
    per_gloss_metrics_<experiment_name>.csv
    best_candidate_summary.csv
    val_selected_candidate_summary.csv
    test_diagnostic_ranking.csv
    failed_experiments.csv
  figures/
    topk_accuracy_comparison_all.png
    test_top1_bar.png
    test_top5_bar.png
    top1_gap_comparison.png
    rank_distribution_comparison.png
    rank2_rankgt5_comparison.png
    channel_gate_mean_std_comparison.png
    hard_pair_delta_top20.png
    per_gloss_delta_heatmap.png
    train_val_curve_best_candidates.png
  reports/
    S9_softmax_ablation_report.md
```

任务完成后，还需要同步保存最终报告到：

```text
agent_report/S9_softmax_ablation_report.md
```

---

## 十八、报告要求

### 18.1 输入与设置

报告必须记录：

```text
数据 split 路径
train/val/test 样本数
train/val/test signer 数量
num_gloss
S5 baseline 指标来源
10 个 ablation 实验配置表
S9_control_s5_retrain 配置与结果
preflight check 结果
```

### 18.2 总体结果表

报告必须包含：

```text
model
lambda_signer_loss
dropout
label_smoothing
classifier_type
weight_decay
train_top1
val_top1
test_top1
test_top3
test_top5
train_val_gap_top1
val_test_gap_top1
rank2_ratio
rank_gt5_ratio
gate_mean
gate_std
best_epoch
delta_test_top1_vs_S5_historical
delta_test_top1_vs_S9_control
delta_val_top1_vs_S9_control
判定结果
```

### 18.3 最佳候选

报告必须列出：

```text
test Top-1 最高的前 3 个实验
val Top-1 最高的前 3 个实验
train-val gap 最小的前 3 个实验
Top-5 最稳定的前 3 个实验
综合推荐前 3 个实验
```

综合推荐标准：

```text
综合推荐必须基于 val Top-1、val/train-val gap、Top-5 稳定性和 delta_vs_S9_control。
test Top-1 最高的前 3 个实验只作为最终诊断列表，不参与综合推荐排序。
优先 val Top-1 不低于 S9_control_s5_retrain
同时 train-val gap 不明显变大
Top-5 下降 < 0.005
rank>5 不明显增加
```

### 18.4 各类手段总结

分别总结：

```text
lambda 调整是否有效
dropout 是否有效
label smoothing 是否有效
normalized softmax 是否有效
weight decay 是否有效
组合实验是否优于单独实验
```

### 18.5 Hard pair 总结

报告必须总结：

```text
改善最多的 hard pairs
恶化最多的 hard pairs
哪些实验对 hard pairs 最友好
哪些 hard pairs 始终无法改善
```

重点关注：

```text
wake/awake
pen/pencil
goose/duck
hear/listen
lips/mouth
mouse/shhh
listen/owl
home/kiss
```

### 18.6 Per-gloss 总结

报告必须列出：

```text
每个最佳候选提升最大的前 10 个 gloss
每个最佳候选下降最大的前 10 个 gloss
始终表现差的 gloss
```

### 18.7 后续建议

根据结果给出建议：

```text
如果某个 S9 softmax 实验明显优于 S5，建议将其作为新 baseline。
新 baseline 推荐必须优先要求相对 S9_control_s5_retrain 的 val 指标有改善或不退化。
如果 normalized softmax 表现好，后续可考虑温和 margin 或 CosFace joint。
如果 dropout/label smoothing 表现好，说明过拟合/过度自信是主要问题。
如果所有 S9 提升有限，说明需要进入 backbone+margin joint training 或数据质量分析。
如果 Top-5 下降明显，说明对应正则或归一化破坏候选空间，不建议采用。
```

### 18.8 解释边界

报告必须写明：

```text
S9 是受控炼丹实验，不证明某类方法在所有数据上必然有效。
test 指标仅用于最终诊断对比，不用于 checkpoint 选择。
test 指标不得用于综合推荐排序、调参、提前停止或决定是否重跑实验。
每个实验只按 val_top1 选 best checkpoint。
Top-5 高说明候选覆盖强，但不代表 Top-1 已解决。
Hard pair 改善需要结合整体指标，不能只看单个 pair。
S9_control_s5_retrain 用于估计同代码同环境随机性；历史 S5 baseline 不能替代 control。
```

---

## 十九、验收标准

S9 完成需要满足：

```text
1. 成功完成 10 个 ablation 实验训练
1a. 成功完成 S9_control_s5_retrain
2. 每个实验完全复用 S3/S5 split
3. 每个实验从头训练，不加载 S5 checkpoint
4. 每个实验只修改指定变量
5. 每个实验按 val_top1 选择 best checkpoint
6. 每个实验导出 train/val/test predictions
7. 每个实验计算 Top-1/Top-3/Top-5
8. 每个实验计算 rank distribution
9. 每个实验记录 channel_gate_mean/std/min/max
10. 生成 ablation_summary_metrics.csv/json
11. 生成 hard_pair_comparison.csv
12. 生成 per_gloss_comparison.csv
13. 生成 failed_experiments.csv（如无失败也要写空表）
14. 生成至少 10 张图表
15. 生成 S9_softmax_ablation_report.md
16. 同步保存报告到 agent_report/S9_softmax_ablation_report.md
17. 不覆盖 S5/S6/S7/S8a 任何文件
```

---

## 二十、注意事项

1. S9 是 softmax 系列炼丹实验，不要加入 ArcFace/CosFace。
2. S9 不做 post-hoc signer probe。
3. S9 不做 feature subtraction。
4. normalized softmax 不加 margin。
5. label smoothing 只用于 gloss loss，不用于 signer loss。
6. val/test 不计算 signer loss。
7. channel_gate_mean/std 必须基于整个 train epoch 的所有 batch gate 统计，不能只记录最后一个 batch。
8. test 指标不能用于 checkpoint 选择。
9. 如果某个实验训练失败，必须记录失败原因，不允许静默跳过。
10. 结论必须基于完整表格和图表，不要只看单个 test Top-1。
11. 若 CUDA 不可用，必须先在报告/日志中记录 CPU 运行状态和预计耗时；不建议静默用 CPU 跑完整 11 组。
12. test 只能用于最终诊断，不得用于综合推荐排序。
