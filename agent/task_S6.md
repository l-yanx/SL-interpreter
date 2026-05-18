# task_S6.md

## 任务名称

S6：基于 S5 best checkpoint 进行 Top-k 过拟合与候选排序诊断，比较 Top-1 / Top-3 / Top-5 泛化差异

---

## 任务背景

当前实验已经完成：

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

S5_ChannelAttn_GRL:
  train acc = 0.8766
  val acc   = 0.7421
  test acc  = 0.7288
  train-val gap = 0.1345
```

S5 是目前 test accuracy 最高、train-val gap 最小的模型。S5 的 embedding PCA 已经出现较明显 gloss 结构，说明最初“embedding 成形”的目标基本达成。

S6 不继续训练新模型，而是对 S5 best checkpoint 进行 Top-k 诊断，回答：

```text
当前 S5 的错误主要是 embedding 没有学到正确 gloss，
还是正确 gloss 已经进入 Top-5 候选，但 Top-1 排序仍不稳定？
```

---

## 一、核心实验问题

S6 是分析任务，不是训练任务。

S6 需要回答：

```text
1. S5 的 Top-1 / Top-3 / Top-5 在 train / val / test 上分别是多少？
2. Top-1 的过拟合 gap 与 Top-5 的过拟合 gap 是否不同？
3. 如果 Top-5 gap 明显小于 Top-1 gap，是否说明 representation 已经基本有效，主要问题转向候选排序？
4. Top-1 错误但 Top-5 命中的样本占多少？
5. 哪些 gloss 类别 Top-1 低但 Top-5 高？
6. 哪些 hard pairs / confused pairs 在 Top-5 中已经能覆盖正确类？
7. 当前模型后续更应该优化 backbone、分类头 margin，还是 hard pairs 区分？
```

---

## 二、任务边界

S6 只做 evaluation / analysis / visualization。

允许：

```text
加载 S5 best checkpoint
冻结 S5 模型
在 train / val / test 上做 forward
计算 Top-1 / Top-3 / Top-5 accuracy
分析 Top-1 错但 Top-5 对的样本
统计 per-gloss Top-k accuracy
统计 confusion pairs
导出错误样本表
生成可视化图表
撰写分析报告
```

禁止：

```text
训练 S5 模型
微调 S5 checkpoint
训练新的 classifier
训练 probe
重新划分 train / val / test split
修改 S3 / S4 / S5 已有结果
改动数据预处理
根据 test 指标选择 checkpoint 或调参
```

S6 不引入：

```text
GRL
SRM
Channel Attention 新结构
feature subtraction
ArcFace
contrastive loss
center loss
data augmentation
```

---

## 三、输入依赖

### 3.1 使用 S5 产物

S6 必须使用：

```text
S5_channel_attn_grl/checkpoints/S5_channel_attn_grl_best.pth
S5_channel_attn_grl/configs/S5_channel_attn_grl.yaml
S5_channel_attn_grl/src/models.py
S5_channel_attn_grl/src/dataset.py
S5_channel_attn_grl/src/utils.py
S5_channel_attn_grl/src/evaluate.py
S5_channel_attn_grl/results/S5_channel_attn_grl_metrics.json
S5_channel_attn_grl/reports/S5_channel_attn_grl_report.md
```

如果实际路径不同，必须在报告中记录实际路径。

说明：

```text
S5_channel_attn_grl/src/evaluate.py 只作为加载模型和计算 logits 的参考实现。
S6 不应直接把结果写回 S5_channel_attn_grl/results/，也不应覆盖任何 S5 产物。
S5_channel_attn_grl/results/S5_channel_attn_grl_metrics.json 已包含 Top-5 指标；
但 S6 仍必须重新基于 S5 best checkpoint 的 logits 计算 Top-k、rank 和逐样本表。
```

### 3.2 复用 S3 split

S6 必须复用 S3/S5 的 signer-independent split：

```text
S3_train/splits/train.csv
S3_train/splits/val.csv
S3_train/splits/test.csv
```

禁止重新划分数据。

### 3.3 使用 S2b 归一化数据

实际样本仍来自 S2b processed npz：

```text
data/S2b_normalization/processed/selected_signs_T64_norm_shoulder/sequences/<participant_id>/<sequence_id>.npz
```

模型输入规则与 S5 一致：

```text
sequence      # [64, 124, 3]
valid_mask    # [64, 124]
input = sequence.reshape(64, 372)
frame_mask = valid_mask.any(axis=1)
```

CSV 字段映射：

```text
sample_id      = sequence_id
participant_id = participant_id
signer_id      = participant_id
gloss_name     = sign
npz_path       = processed_path
original_split = train / val / test
```

注意：

```text
S5 的 signer_to_idx 只由 train signer 构建。
val/test signer 是 signer-independent 未见 signer，因此 S6 不要使用 signer_label 做分析字段。
S6 只需要记录原始 participant_id/signature id，不需要把 val/test signer 映射到训练 signer label。
processed_path 是权威 npz 路径；npz_base_dir 只作为配置记录，不要用它拼接覆盖 processed_path。
```

### 3.4 preflight check

分析开始前必须执行 preflight check，并写入 report：

```text
S5 checkpoint 存在
S5 config 存在
train/val/test csv 均存在
csv 中 processed_path 指向的 npz 均存在
train/val/test signer 两两不重叠
val/test 中不存在 train 未见 gloss
每个 npz 的 sequence shape = [64, 124, 3]
每个 npz 的 valid_mask shape = [64, 124]
S5 checkpoint 中 label_to_idx 数量 = 80
S5 checkpoint 中 config.num_gloss = 80
S5 checkpoint 中 classifier.weight shape = [80, 256]
S5 checkpoint 中 signer_to_idx 数量 = 17
S5 checkpoint 中 signer_classifier.weight shape = [17, 256]
```

任一检查失败必须停止。

---

## 四、模型状态要求

S6 只进行推理分析。

加载 S5 checkpoint 后必须执行：

```python
model.eval()
for p in model.parameters():
    p.requires_grad = False
```

S6 中禁止出现：

```text
model.train()
loss.backward()
optimizer.step()
scheduler.step()
更新模型参数
```

可以计算 cross entropy loss 作为评估指标，但不能反向传播。

---

## 五、逐样本预测结果

S6 必须对 train / val / test 分别导出逐样本预测表。

输出路径：

```text
S6_topk_analysis/predictions/
```

文件：

```text
train_predictions_topk.csv
val_predictions_topk.csv
test_predictions_topk.csv
```

每行样本至少包含：

```text
sample_id
original_split
participant_id
signer_id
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

注意：

```text
top3_pred_labels / top3_pred_glosses / top3_probs 必须保存为 JSON list 字符串，顺序按概率从高到低。
top5_pred_labels / top5_pred_glosses / top5_probs 必须保存为 JSON list 字符串，顺序按概率从高到低。
rank_of_true_gloss 使用 1-based rank，必须基于全部 80 类 logits 排序计算，不是只在 Top-5 内计算。
top1_correct / top3_correct / top5_correct / is_top1_wrong_top5_correct 建议保存为 0/1。
```

---

## 六、Top-k 指标

S6 必须计算：

```text
train_top1_acc
train_top3_acc
train_top5_acc

val_top1_acc
val_top3_acc
val_top5_acc

test_top1_acc
test_top3_acc
test_top5_acc
```

并计算 gap：

```text
top1_train_val_gap = train_top1_acc - val_top1_acc
top3_train_val_gap = train_top3_acc - val_top3_acc
top5_train_val_gap = train_top5_acc - val_top5_acc

top1_val_test_gap = val_top1_acc - test_top1_acc
top3_val_test_gap = val_top3_acc - test_top3_acc
top5_val_test_gap = val_top5_acc - test_top5_acc
```

还需要计算候选覆盖提升：

```text
train_top5_minus_top1 = train_top5_acc - train_top1_acc
val_top5_minus_top1 = val_top5_acc - val_top1_acc
test_top5_minus_top1 = test_top5_acc - test_top1_acc
```

并对 train / val / test 分别统计：

```text
top1_wrong_top5_correct_count
top1_wrong_top5_correct_ratio_among_all
top1_wrong_top5_correct_ratio_among_top1_errors
```

---

## 七、per-gloss Top-k 分析

S6 必须对每个 gloss 统计：

```text
gloss_name
gloss_label
split
num_samples
top1_acc
top3_acc
top5_acc
top5_minus_top1
top1_error_count
top1_wrong_top5_correct_count
top1_wrong_top5_correct_ratio_among_errors
mean_true_rank
median_true_rank
```

输出文件：

```text
S6_topk_analysis/results/per_gloss_topk_metrics.csv
```

还需要生成：

```text
per_gloss_lowest_top1.csv
per_gloss_highest_top5_minus_top1.csv
per_gloss_top1_low_top5_high.csv
```

定义：

```text
per_gloss_lowest_top1:
  按 test top1_acc 从低到高排序

per_gloss_highest_top5_minus_top1:
  按 test top5_minus_top1 从高到低排序

per_gloss_top1_low_top5_high:
  test top1_acc 低于全局 test_top1_acc
  且 test top5_acc 高于全局 test_top5_acc
```

这类 gloss 说明模型能把正确类放进候选，但最终排序不稳定。

---

## 八、confusion pair 与 Top-5 覆盖分析

S6 必须基于 test split 的 Top-1 错误统计 confusion pairs。

定义：

```text
true_gloss -> top1_pred_gloss
```

只统计：

```text
top1_correct = 0
```

输出：

```text
S6_topk_analysis/results/test_top1_confusion_pairs.csv
```

每行包含：

```text
true_gloss
pred_gloss
count
true_gloss_total
pred_rate_within_true
top5_contains_true_count
top5_contains_true_ratio
mean_true_rank
median_true_rank
```

其中 `top5_contains_true_ratio` 表示在该 confusion pair 中，虽然 Top-1 预测成 pred_gloss，但 true_gloss 是否仍在 Top-5 候选中。

排序：

```text
count 从高到低
```

还需要输出：

```text
S6_topk_analysis/results/test_top_confusion_pairs_top20.csv
```

包含 top 20 confusion pairs。

---

## 九、错误样本导出

S6 必须导出 Top-1 错但 Top-5 对的样本：

```text
S6_topk_analysis/results/test_top1_wrong_top5_correct_samples.csv
```

字段至少包含：

```text
sample_id
participant_id
gloss_name
top1_pred_gloss
top1_prob
top5_pred_glosses
top5_probs
rank_of_true_gloss
npz_path
```

也要导出 Top-5 仍然错误的样本：

```text
S6_topk_analysis/results/test_top5_wrong_samples.csv
```

字段至少包含：

```text
sample_id
participant_id
gloss_name
top1_pred_gloss
top1_prob
top5_pred_glosses
top5_probs
rank_of_true_gloss
npz_path
```

解释：

```text
Top-1 错但 Top-5 对：多半是排序 / hard pair / 分类边界问题。
Top-5 仍错：多半是 representation 缺失、检测质量、样本异常、强混淆或数据问题。
```

---

## 十、可视化要求

S6 至少生成：

```text
1. topk_accuracy_by_split.png
   - train / val / test 的 Top-1、Top-3、Top-5 柱状图

2. topk_gap_comparison.png
   - Top-1 / Top-3 / Top-5 的 train-val gap 和 val-test gap

3. top5_minus_top1_by_split.png
   - train / val / test 的 Top5-Top1 差值

4. per_gloss_test_top1_acc_bar.png
   - test split 每个 gloss 的 Top-1 accuracy，按 acc 排序

5. per_gloss_test_top5_minus_top1_bar.png
   - test split 每个 gloss 的 Top5-Top1 差值，按差值排序

6. test_confusion_pairs_top20.png
   - test top 20 confusion pairs 的 count 条形图

7. test_true_rank_distribution.png
   - test split 中 true gloss rank 的分布直方图

8. top1_wrong_top5_correct_ratio_by_gloss.png
   - 每个 gloss 的 top1 wrong but top5 correct ratio
```

图表必须保存到：

```text
S6_topk_analysis/figures/
```

---

## 十一、输出目录结构

S6 所有文件放在项目根目录：

```text
S6_topk_analysis/
  README.md
  configs/
    S6_topk_analysis.yaml
  src/
    evaluate_topk.py
    analyze_per_gloss.py
    analyze_confusions.py
    visualize_topk.py
    utils.py
  predictions/
    train_predictions_topk.csv
    val_predictions_topk.csv
    test_predictions_topk.csv
  results/
    topk_summary_metrics.json
    topk_summary_metrics.csv
    per_gloss_topk_metrics.csv
    per_gloss_lowest_top1.csv
    per_gloss_highest_top5_minus_top1.csv
    per_gloss_top1_low_top5_high.csv
    test_top1_confusion_pairs.csv
    test_top_confusion_pairs_top20.csv
    test_top1_wrong_top5_correct_samples.csv
    test_top5_wrong_samples.csv
  figures/
    topk_accuracy_by_split.png
    topk_gap_comparison.png
    top5_minus_top1_by_split.png
    per_gloss_test_top1_acc_bar.png
    per_gloss_test_top5_minus_top1_bar.png
    test_confusion_pairs_top20.png
    test_true_rank_distribution.png
    top1_wrong_top5_correct_ratio_by_gloss.png
  reports/
    S6_topk_analysis_report.md
```

任务完成后，还需要同步保存最终报告到：

```text
agent_report/S6_topk_analysis_report.md
```

---

## 十二、报告要求

报告必须客观记录以下内容。

### 12.1 使用的模型与数据

```text
S5 checkpoint path
S5 best epoch
S5 val/test top1 from previous report
S5 train/val/test Top-1/Top-3/Top-5 from metrics.json, used only as cross-check
train/val/test csv path
train/val/test sample count
train/val/test signer count
train/val/test gloss count
preflight check result
```

### 12.2 Top-k 总体结果

用表格记录：

```text
split
top1_acc
top3_acc
top5_acc
top5_minus_top1
top1_wrong_top5_correct_count
top1_wrong_top5_correct_ratio_among_all
top1_wrong_top5_correct_ratio_among_top1_errors
```

### 12.3 Top-k gap

用表格记录：

```text
metric
train_val_gap
val_test_gap
```

至少包含：

```text
top1
top3
top5
```

并客观描述：

```text
Top-5 gap 是否小于 Top-1 gap
Top-5 是否说明候选覆盖更稳定
```

### 12.4 per-gloss 分析

报告必须列出：

```text
test Top-1 最低的前 10 个 gloss
test Top5-Top1 差值最高的前 10 个 gloss
test Top-1 低但 Top-5 高的 gloss 列表
```

每项至少包含：

```text
gloss_name
num_samples
top1_acc
top3_acc
top5_acc
top5_minus_top1
mean_true_rank
```

### 12.5 confusion pair 分析

报告必须列出 test top 20 confusion pairs，每项至少包含：

```text
true_gloss
pred_gloss
count
pred_rate_within_true
top5_contains_true_ratio
mean_true_rank
```

### 12.6 样本分析索引

报告需要提供以下文件路径：

```text
test_top1_wrong_top5_correct_samples.csv
test_top5_wrong_samples.csv
```

并说明：

```text
Top-1 wrong but Top-5 correct 样本用于分析排序问题。
Top-5 wrong 样本用于分析 representation 缺失、检测质量、hard confusion 或数据异常。
```

### 12.7 解释边界

报告必须写明：

```text
Top-5 高不等于 Top-1 问题已经解决。
Top-5 高说明正确 gloss 经常进入候选集合，但最终排序仍可能不稳定。
Top-5 低说明模型连候选集合都无法覆盖正确类，更可能是 representation 或数据质量问题。
Top-k 诊断不改变模型，只用于决定下一步优化方向。
```

### 12.8 后续建议

根据 S6 结果给出建议：

```text
如果 Top-5 明显高于 Top-1 且 Top-5 gap 小，后续重点转向分类头 margin / hard pair ranking / ArcFace 等排序优化。
如果 Top-5 也明显过拟合，后续需要继续改善 backbone、数据质量或正则化。
如果少数 gloss Top-1 低但 Top-5 高，优先分析这些 gloss 的 hard pairs。
如果某些 gloss Top-5 仍低，优先回看 raw data / keypoint quality / 类内差异。
```

---

## 十三、验收标准

S6 完成需要满足：

```text
1. 成功加载 S5 best checkpoint
2. 模型全程 eval + frozen
3. 完全复用 S3/S5 split
4. 生成 train/val/test 三个 predictions_topk.csv
5. 计算 Top-1 / Top-3 / Top-5 acc
6. 计算 Top-k train-val gap 和 val-test gap
7. 生成 per_gloss_topk_metrics.csv
8. 生成 confusion pair 分析表
9. 生成 Top-1 错但 Top-5 对样本表
10. 生成 Top-5 仍错样本表
11. 生成至少 8 张可视化图表
12. 生成 S6_topk_analysis_report.md
13. 同步保存报告到 agent_report/S6_topk_analysis_report.md
14. 不训练、不修改任何模型 checkpoint
```

---

## 十四、注意事项

1. S6 是分析任务，不是训练任务。
2. 不要用 test 指标做任何模型选择或调参。
3. 不要把 Top-5 高解释成模型已经完全解决分类问题。
4. Top-1 wrong but Top-5 correct 样本说明正确类已进入候选，但排序失败。
5. Top-5 wrong 样本说明正确类没有进入候选，更值得回看数据和特征。
6. 所有结论必须基于导出的表格和图表，不要凭单张 PCA 图做判断。
7. S5 report 正文主要列出 Top-3；S5 metrics.json 已包含 Top-5。S6 仍必须重新基于 logits 计算 Top-1/Top-3/Top-5。
8. rank_of_true_gloss 必须基于全部 80 类排序计算。
9. S6 只能读取 S5 目录，不允许覆盖 S5 checkpoint、metrics、figures 或 reports。
