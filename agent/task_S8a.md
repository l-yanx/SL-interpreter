# task_S8a.md

## 任务名称

S8a：冻结 S5 backbone，仅训练 CosFace / ArcFace margin classifier head，验证 Top-1 排序边界是否可由分类头改进

---

## 任务背景

S5 是当前效果最好的模型：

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

Top-k gap：

```text
Top-1 train-val gap = 0.135
Top-3 train-val gap = 0.058
Top-5 train-val gap = 0.036
```

这说明：

```text
1. S5 的 embedding 已经形成较稳定的 gloss 候选空间。
2. Top-5 泛化明显比 Top-1 稳定。
3. 当前过拟合主要集中在 Top-1 排序边界，而不是候选空间完全失效。
```

S7 hard pair / ranking analysis 进一步显示：

```text
1. test 中 Top-1 错但 Top-5 对的样本里，64.1% 的正确类排在 rank=2。
2. rank<=3 的比例达到 83.6%。
3. 83.8% 的 Top-1 错误样本在 embedding 空间中更靠近预测类中心。
4. wake/awake、pen/pencil、goose/duck、hear/listen、lips/mouth 等 hard pairs 类中心距离很近。
```

因此，S8a 的目标是：

```text
冻结 S5 backbone，仅使用 S5 final_embedding 训练新的 margin classifier head，
验证在 embedding 已经成形的前提下，
仅靠 CosFace / ArcFace 分类头是否能改善 Top-1 排序和 hard pair 边界。
```

S8a 是 **head-only training diagnostic**，不是正式重新训练 backbone 的模型实验。

解释边界：

```text
S7 显示 83.8% 的 Top-1 错误样本在 embedding 空间中更靠近预测类中心。
因此 S8a 不应预期解决所有 hard pair。
S8a 主要验证 frozen embedding 下，分类头边界 / logits 排序是否仍有可改进空间，
尤其关注 rank=2 错误、margin<0 错误和 Top-1 wrong but Top-5 correct 样本。
```

---

## 一、核心实验问题

S8a 需要回答：

```text
1. 冻结 S5 backbone 后，仅替换分类头为 CosFace / ArcFace，能否提升 val/test Top-1？
2. Margin head 是否能减少 Top-1 train-val gap？
3. Margin head 是否能减少 rank=2 错误？
4. Margin head 是否能改善 S7 中识别出的 hard pairs？
5. Margin head 是否会损伤 Top-5 候选覆盖能力？
6. CosFace 与 ArcFace 哪个更适合当前已经成形的 embedding？
```

核心判断：

```text
如果 head-only margin classifier 提升 Top-1，且 Top-5 基本不下降，
说明当前主要瓶颈确实包括分类头边界 / logits 排序问题。

如果 head-only margin classifier 无提升，
说明仅改分类头不足，需要后续考虑 backbone + margin joint training 或 hard-pair loss。

如果 Top-1 提升但 Top-5 明显下降，
说明 margin 过强，破坏了原有候选空间，不适合作为下一阶段方向。
```

判定阈值：

```text
Top-5 明显下降定义为相对 S5 original 同 split Top-5 下降 >= 0.01。
Top-1 明显提升定义为相对 S5 original 同 split Top-1 提升 >= 0.01。
这些阈值只用于报告描述，不用于 checkpoint 选择。
```

---

## 二、任务边界

S8a 是 head-only 训练诊断任务。

允许：

```text
加载 S5 best checkpoint
冻结 S5 backbone
提取 S5 final_embedding
训练新的 CosFace head
训练新的 ArcFace head
训练一个普通 Linear head baseline
比较 Linear / CosFace / ArcFace 的 Top-1 / Top-3 / Top-5
分析 hard pairs 改善情况
生成报告和可视化
```

禁止：

```text
更新 S5 backbone 参数
更新 S5 原始 classifier 参数
重新训练 S5 模型
修改 S5 / S6 / S7 已有结果
重新划分 train / val / test split
使用 test 指标选择 checkpoint 或调参
引入 GRL / SRM / feature subtraction
引入 contrastive loss / center loss / hard-pair loss
使用 class weight
```

S8a 只能训练新增的分类头：

```text
Linear baseline head
CosFace head
ArcFace head
```

S8a 不允许训练 backbone。

说明：

```text
Linear baseline 是在 frozen S5 final_embedding 上重新训练的普通分类头，
用于判断冻结 embedding 在相同 head-only 设置下可达到的 baseline。
它不等同于 S5 original classifier 的严格复现；
S5 original classifier 是与 backbone 联合训练得到的。
```

---

## 三、输入依赖

### 3.1 使用 S5 产物

S8a 必须使用：

```text
S5_channel_attn_grl/checkpoints/S5_channel_attn_grl_best.pth
S5_channel_attn_grl/configs/S5_channel_attn_grl.yaml
S5_channel_attn_grl/src/models.py
S5_channel_attn_grl/src/dataset.py
S5_channel_attn_grl/src/utils.py
S5_channel_attn_grl/results/S5_channel_attn_grl_metrics.json
S5_channel_attn_grl/reports/S5_channel_attn_grl_report.md
```

S8a 只能读取 S5 产物，不允许覆盖 S5 目录中的任何文件。

### 3.2 使用 S3 split

S8a 必须复用 S3/S5 的 signer-independent split：

```text
S3_train/splits/train.csv
S3_train/splits/val.csv
S3_train/splits/test.csv
```

禁止重新划分数据。

### 3.3 可复用 S7 embedding

S8a 优先复用 S7 提取好的 final_embedding：

```text
S7_hard_pair_analysis/embeddings/train_final_embedding.npz
S7_hard_pair_analysis/embeddings/val_final_embedding.npz
S7_hard_pair_analysis/embeddings/test_final_embedding.npz
```

如果 S7 embedding 不存在，则允许重新加载 S5 checkpoint 并提取 final_embedding，但必须满足：

```text
model.eval()
for p in model.parameters():
    p.requires_grad = False
```

重新提取的 embedding 必须保存到：

```text
S8a_margin_head/embeddings/
```

### 3.4 使用 S6 / S7 分析产物

S8a 需要读取 S6/S7 的分析文件用于对比 hard pairs：

```text
S6_topk_analysis/results/test_top1_confusion_pairs.csv
S6_topk_analysis/results/test_top_confusion_pairs_top20.csv
S7_hard_pair_analysis/results/hard_pair_list.csv
S7_hard_pair_analysis/results/hard_pair_center_distance.csv
S7_hard_pair_analysis/results/test_error_sample_center_distance.csv
S7_hard_pair_analysis/reports/S7_hard_pair_analysis_report.md
```

如果 S7 hard pair 文件不存在，则 S8a 仍可训练 head，但 hard pair 对比部分必须跳过并在报告中说明。

S8a 与 S5 original 的对比必须优先读取 S6/S7 产物：

```text
S6_topk_analysis/predictions/train_predictions_topk.csv
S6_topk_analysis/predictions/val_predictions_topk.csv
S6_topk_analysis/predictions/test_predictions_topk.csv
S6_topk_analysis/results/topk_summary_metrics.json
S6_topk_analysis/results/per_gloss_topk_metrics.csv
S7_hard_pair_analysis/results/rank_bucket_summary.csv
```

禁止从报告正文手工抄写 S5 original 指标作为唯一来源。

---

## 四、preflight check

S8a 开始前必须执行 preflight check，并写入报告：

```text
S5 checkpoint 存在
S5 config 存在
S3 train/val/test split 存在
S5 checkpoint 中 label_to_idx 数量 = 80
S5 checkpoint 中 config.num_gloss = 80
S5 checkpoint classifier.weight shape = [80, 256]
S5 checkpoint classifier.weight shape[1] = 256
train/val/test embedding 文件存在或可成功重新提取
embedding.shape[1] = 256
embedding 中 sample_id 与 S6 predictions 对应 split 顺序一致
embedding 中 original_split 全部等于对应 split
embedding 中 gloss_label 范围为 [0, 79]
train/val/test 中 gloss label set 均包含 80 类且一致
train/val/test signer 两两不重叠
```

任一核心检查失败必须停止。

---

## 五、Embedding 数据要求

S8a 训练分类头时只使用 embedding，不直接使用原始 sequence。

每个 split 的 embedding 数据至少包含：

```text
embedding       # [N, 256]
sample_id
participant_id
gloss_name
gloss_label
original_split
npz_path
```

如果使用 S7 embedding，其中还可能包含：

```text
top1_pred_gloss
top5_pred_glosses
rank_of_true_gloss
top1_correct
top5_correct
```

这些字段只用于分析，不参与训练。

训练输入：

```text
x = final_embedding [B, 256]
y = gloss_label [B]
```

---

## 六、实验设置

S8a 需要训练三个 head-only 模型：

```text
1. S8a_linear_head
2. S8a_cosface_head
3. S8a_arcface_head
```

### 6.1 Linear head baseline

目的：

```text
作为冻结 embedding 下的普通分类头 baseline，
判断 S5 原始 classifier 与重新训练 Linear head 的差异。
```

结构：

```text
Linear(256, 80)
```

loss：

```text
CrossEntropyLoss(logits, label)
```

初始化：

```text
Linear / CosFace / ArcFace head 默认均使用 seed=42 随机初始化。
不得从 S5 original classifier weight 初始化。
如果未来需要 S5 classifier initialization ablation，必须作为单独实验记录，不属于 S8a 主实验。
```

### 6.2 CosFace head

输入：

```text
embedding [B, 256]
label [B]
```

计算：

```python
x_norm = F.normalize(embedding, dim=1)
w_norm = F.normalize(weight, dim=1)
cosine = F.linear(x_norm, w_norm)  # [B, num_classes]

phi = cosine - m
one_hot = one_hot(label)
logits = s * (one_hot * phi + (1 - one_hot) * cosine)
loss = CrossEntropyLoss(logits, label)
```

固定超参数：

```text
s = 30.0
m = 0.20
```

不要搜索多个 margin。

### 6.3 ArcFace head

输入：

```text
embedding [B, 256]
label [B]
```

计算：

```python
x_norm = F.normalize(embedding, dim=1)
w_norm = F.normalize(weight, dim=1)
cosine = F.linear(x_norm, w_norm).clamp(-1 + eps, 1 - eps)
theta = arccos(cosine)
phi = cos(theta + m)
one_hot = one_hot(label)
logits = s * (one_hot * phi + (1 - one_hot) * cosine)
loss = CrossEntropyLoss(logits, label)
```

固定超参数：

```text
s = 30.0
m = 0.20
eps = 1e-7
```

不要搜索多个 margin。

### 6.4 推理阶段 logits 规则

训练时 CosFace / ArcFace 需要 label 才能给真实类加 margin。

验证 / 测试推理时不能使用 label 加 margin。

因此 eval / test 时必须使用：

```python
logits = s * cosine
```

也就是：

```text
不加 margin
不使用 label
只使用 normalized embedding 与 normalized class weights 的 cosine similarity
乘以 scale s
```

Linear head 推理使用普通 logits。

概率导出口径：

```text
top1_prob / top3_probs / top5_probs 必须由 eval/test 阶段 logits 经 softmax 得到。
CosFace / ArcFace 的 eval/test 概率必须基于 s * cosine，不得基于带 label margin 的训练 logits。
```

---

## 七、训练超参数

三个 head 使用相同训练设置：

```text
seed = 42
optimizer = AdamW
learning_rate = 1e-3
weight_decay = 1e-4
batch_size = 512
max_epochs = 100
early_stopping = True
early_stopping_metric = val_top1_accuracy
early_stopping_mode = max
early_stopping_patience = 15
scheduler = None
loss = CrossEntropyLoss
class_weight = None
gradient_clip_norm = 1.0
mixed_precision = False
device = cuda if available else cpu
num_workers = 4
```

如果显存不足，允许：

```text
batch_size = 256
```

但必须在报告中记录。

注意：

```text
只训练 head 参数。
embedding 是固定 tensor，不参与梯度更新。
必须记录实际 device、batch_size、num_workers、seed 和 torch/cuda 版本。
```

---

## 八、模型选择

每个 head 的 best checkpoint 只能根据：

```text
val_top1_accuracy
```

选择。

禁止根据：

```text
test_top1_accuracy
test_top5_accuracy
train_loss
hard pair test improvement
```

选择 checkpoint。

说明：

```text
hard_pair_comparison、test rank distribution、test per-gloss 和 test logit margin
只能在各 head 的 best checkpoint 根据 val_top1 固定后再计算。
这些 test 诊断结果不得影响 early stopping、checkpoint 选择、head 选择或 margin/s 调整。
```

保存路径：

```text
S8a_margin_head/checkpoints/S8a_linear_head_best.pth
S8a_margin_head/checkpoints/S8a_cosface_head_best.pth
S8a_margin_head/checkpoints/S8a_arcface_head_best.pth
```

checkpoint 至少包含：

```text
head_state_dict
epoch
best_val_top1_accuracy
config
label_to_idx
idx_to_label
head_type
s
m
```

Linear head 的 `s` / `m` 可保存为 null。

另外保存：

```text
S8a_margin_head/results/training_summary.csv
S8a_margin_head/results/training_summary.json
```

字段至少包含：

```text
head_type
parameter_count
best_epoch
best_val_top1_accuracy
batch_size
learning_rate
weight_decay
s
m
device
seed
```

---

## 九、评估指标

### 9.1 总体 Top-k

每个 head 必须在 train / val / test 上计算：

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
```

必须与 S5 原始结果对比：

```text
S5 original:
  train top1 = 0.877
  train top3 = 0.982
  train top5 = 0.991
  val top1 = 0.742
  val top3 = 0.923
  val top5 = 0.955
  test top1 = 0.729
  test top3 = 0.904
  test top5 = 0.939
```

### 9.2 Rank 分布

每个 head 必须统计 test split 的真实类 rank 分布：

```text
rank = 1
rank = 2
rank = 3
rank = 4
rank = 5
rank > 5
```

并与 S6/S5 原始 rank 分布对比：

```text
S5 original test:
  rank=1: 72.88%
  rank=2: 13.45%
  rank=3: 4.09%
  rank=4: 2.23%
  rank=5: 1.21%
  rank>5: 6.14%
```

重点观察：

```text
rank=2 是否减少
rank>5 是否增加
```

### 9.3 Top-1 错但 Top-5 对分析

每个 head 必须统计：

```text
top1_wrong_top5_correct_count
top1_wrong_top5_correct_ratio_among_all
top1_wrong_top5_correct_ratio_among_top1_errors
```

并统计其中真实类 rank=2/3/4/5 的分布。

### 9.4 Hard pair 改善

基于 S7 的 hard_pair_list.csv，对每个 head 统计 test split 中 hard pair 的混淆情况：

```text
true_gloss
pred_gloss
S5_original_count
S5_original_top5_contains_true_ratio
linear_head_count
cosface_head_count
arcface_head_count
linear_top5_contains_true_ratio
cosface_top5_contains_true_ratio
arcface_top5_contains_true_ratio
linear_delta_vs_s5
cosface_delta_vs_s5
arcface_delta_vs_s5
```

输出：

```text
S8a_margin_head/results/hard_pair_comparison.csv
```

重点观察 S7 中典型 hard pairs：

```text
wake → awake
pen → pencil
goose → duck
hear → listen
lips → mouth
mouse → shhh
kiss → kitty
listen → owl
```

### 9.5 Per-gloss accuracy

每个 head 必须统计 test split per-gloss：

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
S8a_margin_head/results/per_gloss_metrics_<head_type>.csv
```

还需生成合并表：

```text
S8a_margin_head/results/per_gloss_comparison.csv
```

字段：

```text
gloss_name
S5_top1
linear_top1
cosface_top1
arcface_top1
linear_delta
cosface_delta
arcface_delta
```

### 9.6 Logit margin 分析

每个 head 对 test Top-1 错误样本计算：

```text
true_logit
pred_logit
logit_margin_pred_minus_true = pred_logit - true_logit
```

并记录：

```text
mean
median
p25
p75
```

用于观察 margin head 是否降低错误类对真实类的 logit 优势。

---

## 十、输出预测文件

每个 head 必须导出 train / val / test 的 predictions：

```text
S8a_margin_head/predictions/<head_type>_train_predictions_topk.csv
S8a_margin_head/predictions/<head_type>_val_predictions_topk.csv
S8a_margin_head/predictions/<head_type>_test_predictions_topk.csv
```

其中 `<head_type>` 为：

```text
linear
cosface
arcface
```

字段至少包含：

```text
sample_id
original_split
participant_id
gloss_name
gloss_label
top1_pred_label
top1_pred_gloss
top1_prob
top3_pred_labels
top3_pred_glosses
top3_probs
top5_pred_labels
top5_pred_glosses
top5_probs
top1_correct
top3_correct
top5_correct
rank_of_true_gloss
is_top1_wrong_top5_correct
npz_path
```

`top3_pred_*` 和 `top5_pred_*` 字段必须保存为 JSON list 字符串。

注意：

```text
rank_of_true_gloss 使用 1-based rank，基于全部 80 类 eval logits 排序。
top3_pred_* / top5_pred_* 顺序必须按 eval softmax 概率从高到低。
```

---

## 十一、可视化要求

S8a 至少生成以下图表：

```text
1. topk_accuracy_comparison.png
   - S5 original / Linear / CosFace / ArcFace 在 train/val/test 的 Top-1/Top-3/Top-5 对比

2. top1_gap_comparison.png
   - S5 original / Linear / CosFace / ArcFace 的 Top-1 train-val gap 和 val-test gap

3. test_rank_distribution_comparison.png
   - S5 original / Linear / CosFace / ArcFace 的 test rank bucket 分布

4. hard_pair_delta_comparison_top20.png
   - S7 top hard pairs 在 Linear / CosFace / ArcFace 下的 confusion count 变化

5. per_gloss_top1_delta_cosface.png
   - CosFace 相比 S5 original 的 per-gloss top1 delta

6. per_gloss_top1_delta_arcface.png
   - ArcFace 相比 S5 original 的 per-gloss top1 delta

7. logit_margin_distribution_comparison.png
   - Linear / CosFace / ArcFace 的 test error logit margin 分布

8. top1_wrong_top5_correct_rank_distribution_comparison.png
   - S5 original / Linear / CosFace / ArcFace 的 Top-1 wrong but Top-5 correct rank 分布
```

图表保存到：

```text
S8a_margin_head/figures/
```

---

## 十二、输出目录结构

S8a 所有文件放在项目根目录：

```text
S8a_margin_head/
  README.md
  configs/
    S8a_margin_head.yaml
  src/
    prepare_embeddings.py
    heads.py
    train_heads.py
    evaluate_heads.py
    analyze_hard_pairs.py
    visualize_results.py
    utils.py
  embeddings/
    train_final_embedding.npz        # 如果复用 S7，可软链接或复制
    val_final_embedding.npz
    test_final_embedding.npz
  checkpoints/
    S8a_linear_head_best.pth
    S8a_cosface_head_best.pth
    S8a_arcface_head_best.pth
  logs/
    S8a_linear_head_train_log.csv
    S8a_cosface_head_train_log.csv
    S8a_arcface_head_train_log.csv
  predictions/
    linear_train_predictions_topk.csv
    linear_val_predictions_topk.csv
    linear_test_predictions_topk.csv
    cosface_train_predictions_topk.csv
    cosface_val_predictions_topk.csv
    cosface_test_predictions_topk.csv
    arcface_train_predictions_topk.csv
    arcface_val_predictions_topk.csv
    arcface_test_predictions_topk.csv
  results/
    topk_summary_comparison.csv
    topk_summary_comparison.json
    rank_distribution_comparison.csv
    hard_pair_comparison.csv
    per_gloss_metrics_linear.csv
    per_gloss_metrics_cosface.csv
    per_gloss_metrics_arcface.csv
    per_gloss_comparison.csv
    logit_margin_summary.csv
    training_summary.csv
    training_summary.json
  figures/
    topk_accuracy_comparison.png
    top1_gap_comparison.png
    test_rank_distribution_comparison.png
    hard_pair_delta_comparison_top20.png
    per_gloss_top1_delta_cosface.png
    per_gloss_top1_delta_arcface.png
    logit_margin_distribution_comparison.png
    top1_wrong_top5_correct_rank_distribution_comparison.png
  reports/
    S8a_margin_head_report.md
```

任务完成后，还需要同步保存最终报告到：

```text
agent_report/S8a_margin_head_report.md
```

---

## 十三、报告要求

### 13.1 输入与设置

报告必须记录：

```text
S5 checkpoint path
embedding 来源：复用 S7 或重新提取
train/val/test 样本数
embedding_dim
num_gloss
head types: Linear / CosFace / ArcFace
CosFace s/m
ArcFace s/m
preflight check result
是否冻结 backbone = True
head 初始化方式
实际 device / batch_size / num_workers / seed
```

### 13.2 Top-k 总体对比

报告必须用表格记录：

```text
model
split
top1
top3
top5
top5_minus_top1
```

至少包含：

```text
S5_original
S8a_linear_head
S8a_cosface_head
S8a_arcface_head
```

### 13.3 Gap 对比

报告必须记录：

```text
model
top1_train_val_gap
top3_train_val_gap
top5_train_val_gap
top1_val_test_gap
top3_val_test_gap
top5_val_test_gap
```

并说明：

```text
margin head 是否降低 Top-1 gap
margin head 是否损伤 Top-5 gap
Top-5 是否出现 >= 0.01 的明显下降
```

### 13.4 Rank 分布对比

报告必须记录 test split：

```text
model
rank=1 ratio
rank=2 ratio
rank=3 ratio
rank=4 ratio
rank=5 ratio
rank>5 ratio
```

重点分析：

```text
rank=2 是否下降
rank>5 是否上升
```

### 13.5 Hard pair 对比

报告必须列出：

```text
S7 top 20 hard pairs 在 S5_original / Linear / CosFace / ArcFace 下的 count
```

并说明：

```text
哪些 hard pairs 改善
哪些 hard pairs 恶化
哪些 hard pairs 不受影响
hard pair comparison 是否只在 val-selected best checkpoint 固定后计算
```

重点关注：

```text
wake/awake
pen/pencil
goose/duck
hear/listen
lips/mouth
mouse/shhh
kiss/kitty
listen/owl
```

### 13.6 Per-gloss 对比

报告必须列出：

```text
CosFace Top-1 提升最大的前 10 个 gloss
CosFace Top-1 下降最大的前 10 个 gloss
ArcFace Top-1 提升最大的前 10 个 gloss
ArcFace Top-1 下降最大的前 10 个 gloss
```

### 13.7 Logit margin 分析

报告必须记录：

```text
head_type
test_error_count
logit_margin_pred_minus_true_mean
logit_margin_pred_minus_true_median
p25
p75
```

并说明：

```text
margin head 是否降低错误类相对真实类的 logit 优势
```

### 13.8 结论判断

报告必须明确回答：

```text
1. 仅替换 head 是否提升 Top-1？
2. CosFace 是否优于 Linear baseline？
3. ArcFace 是否优于 CosFace？
4. Top-5 是否保持稳定？
5. hard pairs 是否改善？
6. 是否值得进入 S8b joint training？
```

### 13.9 后续建议

根据结果给出建议：

```text
如果 CosFace/ArcFace head-only 提升 Top-1 且 Top-5 不降，建议做 S8b：backbone + margin head 联合训练。
如果 head-only 无提升，但 Linear baseline 也接近 S5，说明冻结 embedding 限制较大，仍可尝试 joint training。
如果 Top-5 明显下降，说明当前固定 margin 可能过强；后续如要降低 m，必须作为单独实验，不属于 S8a。
如果 hard pairs 改善明显，建议后续重点围绕 margin/ranking loss。
如果 listen/owl 等 representation 问题仍无改善，继续回看 raw data/keypoint quality。
```

### 13.10 解释边界

报告必须写明：

```text
S8a 是 head-only 诊断实验，不能直接代表完整 margin training 的最终效果。
冻结 embedding 限制了 margin head 改变类间结构的能力。
如果错误样本 embedding 本身更靠近错误类中心，head-only 方法可能无法彻底修复该错误。
CosFace/ArcFace eval 时不使用 label margin，只使用 normalized cosine logits。
test split 仅用于诊断，不用于调参或模型选择。
```

---

## 十四、验收标准

S8a 完成需要满足：

```text
1. 成功读取或提取 S5 final_embedding
2. S5 backbone 全程冻结
3. 成功训练 Linear / CosFace / ArcFace 三个 head
4. 每个 head 的 checkpoint 只按 val_top1 选择
5. 导出每个 head 的 train/val/test predictions
6. 计算 Top-1 / Top-3 / Top-5
7. 计算 rank distribution
8. 计算 hard pair comparison
9. 计算 per-gloss comparison
10. 计算 logit margin summary
11. 生成 training_summary.csv/json
12. 生成至少 8 张图表
13. 生成 S8a_margin_head_report.md
14. 同步保存报告到 agent_report/S8a_margin_head_report.md
15. 不训练、不修改 S5 backbone 或 S5 原始 checkpoint
```

---

## 十五、注意事项

1. S8a 是诊断任务，不是正式最终模型。
2. 不要用 test 指标选择 checkpoint 或调 margin。
3. 不要搜索多个 m/s。
4. 不要加入 class weight。
5. CosFace / ArcFace 训练时需要 label，eval/test 时不能用 label margin。
6. 如果 eval 时错误地对真实类加 margin，结果无效，必须重跑。
7. Linear baseline 很重要，不能省略。
8. 如果 head-only 结果不如 S5 original，不代表 margin 方法无效，可能需要 joint training。
9. 如果 Top-5 下降明显，说明 margin 可能破坏候选空间，需要在报告中重点说明。
10. 所有输出必须保存在 S8a_margin_head/，不能覆盖 S5/S6/S7 任何文件。
11. Linear / CosFace / ArcFace 主实验均随机初始化 head，不从 S5 classifier 初始化。
12. hard pair / test 指标只能作为最终诊断，不能用于选择 checkpoint 或调参。
