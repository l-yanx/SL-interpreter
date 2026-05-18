# S6 Top-k Analysis Report

## 1. 使用的模型与数据

### 模型

- S5 checkpoint path: `S5_channel_attn_grl/checkpoints/S5_channel_attn_grl_best.pth`
- S5 config path: `S5_channel_attn_grl/configs/S5_channel_attn_grl.yaml`
- S5 best epoch: 16
- S5 param count: 1,909,537
- S5 previously reported val Top-1: 0.7421, test Top-1: 0.7288

### 数据

- train CSV: `S3_train/splits/train.csv`
- val CSV: `S3_train/splits/val.csv`
- test CSV: `S3_train/splits/test.csv`

| Split | Samples | Signers | Glosses |
|-------|---------|---------|---------|
| train | 24088   | 17      | 80      |
| val   | 2908    | 2       | 80      |
| test  | 2640    | 2       | 80      |

### Preflight Check

所有检查通过:
- S5 checkpoint 存在且包含 label_to_idx=80, signer_to_idx=17
- classifier.weight shape = [80, 256], signer_classifier.weight shape = [17, 256]
- train/val/test CSV 均存在
- 所有 npz 文件存在且 sequence shape = [64, 124, 3], valid_mask shape = [64, 124]
- train/val/test signer 两两不重叠
- val/test 中不存在 train 未见 gloss

### 与 S5 metrics.json 交叉验证

S6 重新计算的指标与 S5 metrics.json 一致:

| Metric       | S5 metrics.json | S6 recomputed | Match |
|-------------|-----------------|---------------|-------|
| train Top-1 | 0.8766          | 0.8766        | Yes   |
| val Top-1   | 0.7421          | 0.7421        | Yes   |
| test Top-1  | 0.7288          | 0.7288        | Yes   |
| train Top-3 | 0.9817          | 0.9817        | Yes   |
| val Top-3   | 0.9233          | 0.9233        | Yes   |
| test Top-3  | 0.9042          | 0.9042        | Yes   |
| train Top-5 | 0.9908          | 0.9908        | Yes   |
| val Top-5   | 0.9553          | 0.9553        | Yes   |
| test Top-5  | 0.9386          | 0.9386        | Yes   |

---

## 2. Top-k 总体结果

| Split | Top-1   | Top-3   | Top-5   | Top5-Top1 | Top1 Wrong Top5 Correct | Ratio of All | Ratio of Top1 Errors |
|-------|---------|---------|---------|-----------|------------------------|-------------|---------------------|
| train | 0.8766  | 0.9817  | 0.9908  | 0.1142    | 2751                   | 0.1142      | 0.9256              |
| val   | 0.7421  | 0.9233  | 0.9553  | 0.2132    | 620                    | 0.2132      | 0.8267              |
| test  | 0.7288  | 0.9042  | 0.9386  | 0.2098    | 554                    | 0.2098      | 0.7737              |

关键观察:
- test split 上 554/716 = 77.4% 的 Top-1 错误样本在 Top-5 中已覆盖正确类
- val split 上 620/750 = 82.7% 的 Top-1 错误样本在 Top-5 中已覆盖正确类
- 表明大多数 Top-1 错误是排序问题，而非 representation 缺失

---

## 3. Top-k Gap

| Metric | Train-Val Gap | Val-Test Gap |
|--------|--------------|-------------|
| Top-1  | 0.1345       | 0.0133      |
| Top-3  | 0.0584       | 0.0191      |
| Top-5  | 0.0355       | 0.0167      |

客观描述:
- Top-5 的 train-val gap (0.0355) 明显小于 Top-1 的 train-val gap (0.1345)，差约 3.8 倍
- Top-5 的 val-test gap (0.0167) 与 Top-1 的 val-test gap (0.0133) 接近
- Top-5 的候选覆盖在 train/val/test 之间更稳定（gap 更小），说明正确 gloss embedding 在未见 signer 上仍能进入候选集
- Top-1 gap 远大于 Top-5 gap，说明主要问题在于候选排序而非候选覆盖

---

## 4. Per-Gloss 分析

### 4.1 test Top-1 最低的前 10 个 gloss

| Gloss       | #Samples | Top-1   | Top-3   | Top-5   | Top5-Top1 | Mean Rank |
|-------------|----------|---------|---------|---------|-----------|-----------|
| hear        | 28       | 0.0000  | 1.0000  | 1.0000  | 1.0000    | 2.04      |
| pen         | 33       | 0.1818  | 0.9091  | 0.9697  | 0.7879    | 2.12      |
| lips        | 37       | 0.2432  | 0.7838  | 0.9459  | 0.7027    | 2.97      |
| mouse       | 37       | 0.2703  | 0.7568  | 0.8919  | 0.6216    | 4.84      |
| kiss        | 28       | 0.2857  | 0.8929  | 1.0000  | 0.7143    | 2.21      |
| listen      | 35       | 0.2857  | 0.4286  | 0.5143  | 0.2286    | 11.54     |
| goose       | 41       | 0.2927  | 0.9268  | 0.9512  | 0.6585    | 2.39      |
| wake        | 37       | 0.3243  | 0.9730  | 1.0000  | 0.6757    | 1.76      |
| sleepy      | 32       | 0.4375  | 0.9063  | 0.9375  | 0.5000    | 2.59      |
| hello       | 32       | 0.4375  | 0.5938  | 0.6250  | 0.1875    | 5.59      |

### 4.2 test Top5-Top1 差值最高的前 10 个 gloss

| Gloss       | #Samples | Top-1   | Top-3   | Top-5   | Top5-Top1 | Mean Rank |
|-------------|----------|---------|---------|---------|-----------|-----------|
| hear        | 28       | 0.0000  | 1.0000  | 1.0000  | 1.0000    | 2.04      |
| pen         | 33       | 0.1818  | 0.9091  | 0.9697  | 0.7879    | 2.12      |
| kiss        | 28       | 0.2857  | 0.8929  | 1.0000  | 0.7143    | 2.21      |
| lips        | 37       | 0.2432  | 0.7838  | 0.9459  | 0.7027    | 2.97      |
| wake        | 37       | 0.3243  | 0.9730  | 1.0000  | 0.6757    | 1.76      |
| goose       | 41       | 0.2927  | 0.9268  | 0.9512  | 0.6585    | 2.39      |
| mouse       | 37       | 0.2703  | 0.7568  | 0.8919  | 0.6216    | 4.84      |
| sleepy      | 32       | 0.4375  | 0.9062  | 0.9375  | 0.5000    | 2.59      |
| pizza       | 25       | 0.4800  | 0.7200  | 0.9600  | 0.4800    | 2.92      |
| glasswindow | 33       | 0.5455  | 0.7273  | 1.0000  | 0.4545    | 2.09      |

### 4.3 test Top-1 低但 Top-5 高的 gloss (17 个)

这些 gloss 的 test Top-1 < 全局 test Top-1 (0.7288) 但 test Top-5 > 全局 test Top-5 (0.9386):

hear, pen, kiss, lips, wake, goose, pizza, glasswindow, home, tooth, who, mouth, taste, aunt, find, penny, up

这些 gloss 的代表性问题: 正确类已进入 Top-5 候选，但排序不稳定。

### 4.4 listen 作为特殊异常

listen (test Top-1=0.2857, Top-3=0.4286, Top-5=0.5143) 是唯一 Top-5 仍然很低的难例。mean rank = 11.54 说明正确类常排在较远位置。需要关注 raw data 质量或 listen 的手语特征是否与其他 gloss 高度混淆。

---

## 5. Confusion Pair 分析

### test Top 20 Confusion Pairs

| True Gloss   | Pred Gloss  | Count | Pred Rate | Top5 Contains True | Mean Rank |
|-------------|------------|-------|-----------|-------------------|-----------|
| wake        | awake      | 23    | 0.6216    | 1.0000            | 2.00      |
| mouse       | shhh       | 23    | 0.6216    | 0.9130            | 2.91      |
| pen         | pencil     | 23    | 0.6970    | 1.0000            | 2.00      |
| goose       | duck       | 21    | 0.5122    | 1.0000            | 2.24      |
| hear        | listen     | 19    | 0.6786    | 1.0000            | 2.00      |
| kiss        | kitty      | 18    | 0.6429    | 1.0000            | 2.78      |
| listen      | owl        | 14    | 0.4000    | 0.0000            | 23.07     |
| home        | kiss       | 13    | 0.4063    | 1.0000            | 2.00      |
| first       | gift       | 12    | 0.3636    | 0.8333            | 3.42      |
| bye         | alligator  | 11    | 0.4231    | 0.6364            | 4.45      |
| pizza       | look       | 11    | 0.4400    | 1.0000            | 3.45      |
| lips        | tooth      | 11    | 0.2973    | 1.0000            | 2.73      |
| who         | shhh       | 10    | 0.2778    | 1.0000            | 3.00      |
| taste       | mad        | 10    | 0.3030    | 0.9000            | 3.10      |
| drink       | nuts       | 10    | 0.2857    | 0.9000            | 2.80      |
| doll        | shhh       | 9     | 0.2432    | 0.8889            | 2.78      |
| hear        | ear        | 9     | 0.3214    | 1.0000            | 2.11      |
| lips        | mouth      | 9     | 0.2432    | 1.0000            | 2.00      |
| glasswindow | tooth      | 8     | 0.2424    | 1.0000            | 3.00      |
| duck        | bird       | 7     | 0.1892    | 1.0000            | 2.57      |

关键发现:
- 18/20 的 top confusion pairs 的 top5_contains_true_ratio ≥ 0.83，即混淆对中正确类多数在 Top-5 内
- listen→owl 是唯一 top5_contains_true_ratio = 0.0 的 pair，且 mean rank = 23.07，是重度 representation 问题
- 主要混淆模式: 语义/视觉相似 (wake/awake, pen/pencil, goose/duck, hear/listen) 或手形相似 (mouse/shhh)

---

## 6. 样本分析索引

### 输出文件

- `S6_topk_analysis/results/test_top1_wrong_top5_correct_samples.csv`: 554 个样本，用于分析排序问题
- `S6_topk_analysis/results/test_top5_wrong_samples.csv`: 162 个样本，用于分析 representation 缺失/检测质量/数据异常

### 说明

- Top-1 wrong but Top-5 correct (554 样本, 77.4% of errors): 正确类已进入 Top-5 候选，主要问题是排序/分类边界/hard pair 区分
- Top-5 still wrong (162 样本, 22.6% of errors): 正确类未进入 Top-5 候选，更可能是 representation 缺失、关键点质量、样本异常或强混淆

---

## 7. 解释边界

- Top-5 高不等于 Top-1 问题已经解决。Top-5 acc = 0.9386 说明正确 gloss 经常进入候选集合，但 Top-1 acc = 0.7288 说明最终排序仍不稳定。
- Top-5 低说明模型连候选集合都无法覆盖正确类，更可能是 representation 或数据质量问题。test 上仅 162 样本 (6.1%) 属于此类。
- Top-k 诊断不改变模型，只用于决定下一步优化方向。
- 本报告所有结论基于导出的表格和图表，不基于单张 PCA 图或主观判断。
- rank_of_true_gloss 基于全部 80 类 logits 排序计算 (1-based)。

---

## 8. 后续建议

基于 S6 结果:

1. **Top-5 明显高于 Top-1 且 Top-5 gap 小**: test Top-5 = 0.9386 vs Top-1 = 0.7288，77.4% 的 Top-1 错误是排序问题。后续重点转向分类头 margin / hard pair ranking / ArcFace 等排序优化。

2. **排序问题的优先级高于 representation 问题**: 仅 162 样本 (6.1%) 的 Top-5 仍错，大部分错误可通过改善排序解决。

3. **少数 gloss Top-1 低但 Top-5 高**: hear, pen, kiss, lips, wake, goose 等 17 个 gloss 优先分析 hard pairs，这些 gloss 的 mean rank < 5 说明正确 embedding 已成形但分类边界不够锐利。

4. **listen 需要特殊关注**: Top-5 = 0.5143, mean rank = 11.54，是唯一 representation 明显不足的类别。建议回看 raw data / keypoint quality / 与其他 gloss (owl) 的强混淆模式。

5. **wake/awake 混淆**: 23 个错误中有 23 个 Top-5 包含正确类 (mean rank=2.0)，是典型的 hard pair 排序问题，适合用 margin-based 方法处理。

---

## 9. 输出文件清单

### Predictions
- `S6_topk_analysis/predictions/train_predictions_topk.csv`
- `S6_topk_analysis/predictions/val_predictions_topk.csv`
- `S6_topk_analysis/predictions/test_predictions_topk.csv`

### Results
- `S6_topk_analysis/results/topk_summary_metrics.json`
- `S6_topk_analysis/results/topk_summary_metrics.csv`
- `S6_topk_analysis/results/per_gloss_topk_metrics.csv`
- `S6_topk_analysis/results/per_gloss_lowest_top1.csv`
- `S6_topk_analysis/results/per_gloss_highest_top5_minus_top1.csv`
- `S6_topk_analysis/results/per_gloss_top1_low_top5_high.csv`
- `S6_topk_analysis/results/test_top1_confusion_pairs.csv`
- `S6_topk_analysis/results/test_top_confusion_pairs_top20.csv`
- `S6_topk_analysis/results/test_top1_wrong_top5_correct_samples.csv`
- `S6_topk_analysis/results/test_top5_wrong_samples.csv`

### Figures
- `S6_topk_analysis/figures/topk_accuracy_by_split.png`
- `S6_topk_analysis/figures/topk_gap_comparison.png`
- `S6_topk_analysis/figures/top5_minus_top1_by_split.png`
- `S6_topk_analysis/figures/per_gloss_test_top1_acc_bar.png`
- `S6_topk_analysis/figures/per_gloss_test_top5_minus_top1_bar.png`
- `S6_topk_analysis/figures/test_confusion_pairs_top20.png`
- `S6_topk_analysis/figures/test_true_rank_distribution.png`
- `S6_topk_analysis/figures/top1_wrong_top5_correct_ratio_by_gloss.png`

### Reports
- `S6_topk_analysis/reports/S6_topk_analysis_report.md`
