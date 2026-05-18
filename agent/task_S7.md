# task_S7.md

## 任务名称

S7：基于 S6 Top-k 结果进行 hard pairs / ranking analysis，定位 Top-1 排序错误与相似类边界问题

---

## 任务背景

S6 已经完成基于 S5 best checkpoint 的 Top-k 诊断。关键结论是：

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

test split 中：

```text
Top5 - Top1 = 0.2098
```

这说明：

```text
1. S5 的 embedding 已经形成较稳定的 gloss 候选空间。
2. test Top-5 accuracy 已达到 93.9%，说明大多数样本的正确 gloss 已经进入候选集合。
3. 当前主要瓶颈不再是 backbone 完全无法学习 gloss，而是 Top-1 排序、相似类别边界和 hard pairs。
```

S6 中观察到的高频 confusion pairs 包括：

```text
pen → pencil
mouse → shhh
wake → awake
goose → duck
hear → listen
kiss → kitty
listen → owl
home → kiss
first → gift
pizza → look
```

S7 的目标是：

```text
基于 S6 导出的逐样本 Top-k 预测和 S5 embedding，
系统分析 Top-1 错但 Top-5 对的样本、rank=2/3/4/5 的候选排序错误、
高频 confusion pairs 以及 hard pair 的 embedding 距离关系，
为后续是否使用 ArcFace / margin classifier / hard-pair loss 提供依据。
```

---

## 一、核心实验问题

S7 需要回答：

```text
1. Top-1 错但 Top-5 对的样本主要集中在哪些 gloss 和 confusion pair？
2. 正确 gloss 通常排在第 2、3、4、5 中的哪一位？
3. 高频 confusion pairs 是否在 final_embedding 中距离很近？
4. 这些 hard pairs 是训练集也难，还是只在 unseen signer val/test 中难？
5. hard pair 的错误是单向还是双向？
6. 是否存在少数类别主导了大部分 Top-1 排序错误？
7. 当前问题更适合用 margin classifier / ArcFace / hard-pair loss，还是优先回看数据质量？
```

---

## 二、任务边界

S7 是分析任务，不训练新模型。

允许：

```text
读取 S6_topk_analysis 的 predictions 和 results
加载 S5 best checkpoint
冻结 S5 模型
提取 S5 final_embedding
计算类中心、样本到类中心距离、pairwise center distance
分析 hard pairs 的 embedding 相似性
统计 rank=2/3/4/5 的错误分布
生成 hard pair 可视化
导出 hard pair 分析表
撰写报告
```

禁止：

```text
训练 S5 模型
微调 checkpoint
训练新的 classifier
重新划分数据
改动 S3/S4/S5/S6 已有结果
使用 test 指标进行调参或模型选择
引入 ArcFace / contrastive loss / hard-pair loss 训练
```

S7 只做诊断，不做模型优化。

---

## 三、输入依赖

### 3.1 使用 S6 产物

S7 必须优先读取 S6 输出：

```text
S6_topk_analysis/predictions/train_predictions_topk.csv
S6_topk_analysis/predictions/val_predictions_topk.csv
S6_topk_analysis/predictions/test_predictions_topk.csv

S6_topk_analysis/results/topk_summary_metrics.json
S6_topk_analysis/results/per_gloss_topk_metrics.csv
S6_topk_analysis/results/test_top1_confusion_pairs.csv
S6_topk_analysis/results/test_top_confusion_pairs_top20.csv
S6_topk_analysis/results/test_top1_wrong_top5_correct_samples.csv
S6_topk_analysis/results/test_top5_wrong_samples.csv
S6_topk_analysis/reports/S6_topk_analysis_report.md
```

禁止重新实现一套不同口径的 Top-k 预测统计，除非 S6 产物不存在。若 S6 产物不存在，应停止并报告缺失文件。

说明：

```text
S7 只能读取 S6_topk_analysis/ 中的产物，不允许覆盖 S6 predictions/results/figures/reports。
S7 的 rank、Top-k correct、Top-k candidates 必须以 S6 predictions 为准。
如需重新 forward S5，只用于提取 final_embedding，不用于重新定义 Top-k 统计口径。
```

### 3.2 使用 S5 产物

S7 需要加载 S5 best checkpoint 以提取 final_embedding：

```text
S5_channel_attn_grl/checkpoints/S5_channel_attn_grl_best.pth
S5_channel_attn_grl/configs/S5_channel_attn_grl.yaml
S5_channel_attn_grl/src/models.py
S5_channel_attn_grl/src/dataset.py
S5_channel_attn_grl/src/utils.py
```

S7 只能读取 S5 产物，不允许覆盖 S5 目录中的文件。

### 3.3 复用 S3 split

S7 必须复用 S3/S5/S6 使用的 split：

```text
S3_train/splits/train.csv
S3_train/splits/val.csv
S3_train/splits/test.csv
```

禁止重新划分数据。

---

## 四、preflight check

S7 开始前必须执行 preflight check，并写入报告：

```text
S6 predictions 三个 csv 均存在
S6 topk_summary_metrics.json 存在
S6 test_top1_confusion_pairs.csv 存在
S5 checkpoint 存在
S5 config 存在
S3 train/val/test split 存在
S6 predictions 中 sample_id 与 split csv 可对应
S6 predictions 中 sample_id 顺序与 embedding 提取顺序可严格对齐
S6 predictions 中 top5_pred_glosses 为合法 JSON list 字符串
S6 predictions 中 top5_pred_glosses / top5_probs 长度均为 5
S6 predictions 中 top5_correct=1 的样本，其 gloss_name 必须出现在 top5_pred_glosses 中
S6 predictions 中 rank_of_true_gloss 存在且为 1-based rank
S5 checkpoint 中 label_to_idx 数量 = 80
S5 checkpoint 中 config.num_gloss = 80
S5 checkpoint classifier.weight shape = [80, 256]
S5 checkpoint final_embedding dim = 256
```

任一检查失败必须停止。

---

## 五、模型状态要求

S7 只提取 embedding，不训练模型。

加载 S5 checkpoint 后必须执行：

```python
model.eval()
for p in model.parameters():
    p.requires_grad = False
```

S7 中禁止出现：

```text
model.train()
loss.backward()
optimizer.step()
scheduler.step()
```

---

## 六、需要提取的 embedding

S7 只需要提取：

```text
final_embedding
```

不需要重新分析 cnn_output，也不需要 signer probe。

对 train / val / test 分别保存：

```text
S7_hard_pair_analysis/embeddings/train_final_embedding.npz
S7_hard_pair_analysis/embeddings/val_final_embedding.npz
S7_hard_pair_analysis/embeddings/test_final_embedding.npz
```

每个 `.npz` 至少包含：

```text
embedding          # [N, 256]
sample_id
participant_id
gloss_name
gloss_label
original_split
top1_pred_gloss
top5_pred_glosses
rank_of_true_gloss
top1_correct
top5_correct
npz_path
```

embedding 必须与 S6 predictions 的 sample_id 顺序可追踪。

顺序对齐要求：

```text
每个 split 的 embedding 输出行顺序必须严格等于对应 S6 predictions CSV 的行顺序。
推荐以 S6 predictions CSV 作为主表，按其中的 npz_path / sample_id 加载样本并提取 embedding。
如果复用 S5Dataset + DataLoader，必须在保存前 assert：
  extracted_sample_ids == predictions_csv.sample_id.astype(str).tolist()
任一 split 顺序不一致必须停止，不允许用位置索引强行合并。
```

---

## 七、Rank 分布分析

### 7.1 全局 rank 分布

基于 S6 predictions，统计 train / val / test 的 true gloss rank 分布：

```text
rank = 1
rank = 2
rank = 3
rank = 4
rank = 5
rank > 5
```

输出：

```text
S7_hard_pair_analysis/results/rank_bucket_summary.csv
```

字段：

```text
split
rank_bucket
count
ratio
```

### 7.2 Top-1 错但 Top-5 对的 rank 分布

只分析：

```text
top1_correct = 0
top5_correct = 1
```

统计 true rank：

```text
2 / 3 / 4 / 5
```

输出：

```text
S7_hard_pair_analysis/results/top1_wrong_top5_correct_rank_distribution.csv
```

目的：

```text
判断当前排序错误主要是 rank=2 近邻错误，还是 rank=4/5 的弱候选覆盖。
```

解释：

```text
如果大多数 rank=2，说明模型已经非常接近正确，重点是 margin / top1 boundary。
如果大量 rank=4/5，说明候选空间有覆盖，但类间排序仍较不稳定。
```

---

## 八、Hard pair 定义与统计

S7 中 hard pair 主要基于 test split。

### 8.1 hard pair 来源

hard pair 来源包括：

```text
1. S6 test_top1_confusion_pairs.csv 中 count 排名前 20 的 pair
2. S6 test_top1_confusion_pairs.csv 中 count >= 5 的 pair
3. Top-1 错但 Top-5 对样本中 count 排名前 20 的 true_gloss → top1_pred_gloss pair
4. Top-1 错但 Top-5 对样本中 count >= 3 的 true_gloss → top1_pred_gloss pair
```

合并去重后得到：

```text
S7_hard_pair_analysis/results/hard_pair_list.csv
```

字段：

```text
true_gloss
pred_gloss
count
source
is_top20
is_count_ge_5
top5_contains_true_ratio
mean_true_rank
median_true_rank
```

字段说明：

```text
source 是多来源字段，用分号拼接，例如：
  top20;count_ge_5;top1_wrong_top5_correct_top20;top1_wrong_top5_correct_count_ge_3
同一 pair 多来源命中时只保留一行，并合并 source。
count/top5_contains_true_ratio/mean_true_rank/median_true_rank 优先来自 S6 test_top1_confusion_pairs.csv；
如果 pair 只来自 Top-1 错但 Top-5 对样本统计，则基于该子集重新计算并在 source 中记录。
```

### 8.2 单向 / 双向混淆

对每个 hard pair `A -> B`，检查是否存在反向 `B -> A`。

输出：

```text
S7_hard_pair_analysis/results/hard_pair_bidirectional_analysis.csv
```

字段：

```text
gloss_a
gloss_b
a_to_b_count
b_to_a_count
total_pair_confusion
directionality_ratio
is_bidirectional
```

定义：

```text
directionality_ratio = max(a_to_b_count, b_to_a_count) / total_pair_confusion
is_bidirectional = a_to_b_count > 0 and b_to_a_count > 0
```

聚合口径：

```text
gloss_a / gloss_b 使用字典序或其他固定规则生成 unordered pair key。
同一个 unordered pair 只能输出一行，避免 A-B 和 B-A 重复。
directionality_ratio 越接近 1，说明越单向；越接近 0.5，说明越双向。
```

解释：

```text
双向混淆更可能是真实类间边界接近。
单向混淆可能是类别不均衡、某类原型过强、某类检测质量差或单类动作表达不稳定。
```

---

## 九、Embedding 距离分析

S7 需要基于 S5 final_embedding 做距离分析。

### 9.1 类中心计算

使用 train split 的 final_embedding 计算每个 gloss 的 train class center：

```text
center_g = mean(final_embedding of train samples with gloss=g)
```

保存：

```text
S7_hard_pair_analysis/results/train_class_centers.npz
```

包含：

```text
center_embeddings  # [80, 256]
gloss_labels
gloss_names
num_train_samples_per_gloss
```

### 9.2 类中心距离矩阵

计算所有 gloss center 之间的距离：

```text
cosine_distance = 1 - cosine_similarity
euclidean_distance
```

距离计算口径：

```text
train class center 使用 train split final_embedding 的原始均值。
计算 cosine_distance 时，必须对 center embedding 或 sample embedding 做 L2 normalize 后再计算 cosine similarity。
计算 euclidean_distance 时，使用原始 final_embedding / center embedding。
```

输出：

```text
S7_hard_pair_analysis/results/class_center_distance_matrix.csv
S7_hard_pair_analysis/results/class_center_nearest_neighbors.csv
```

`class_center_nearest_neighbors.csv` 字段：

```text
gloss_name
neighbor_rank
neighbor_gloss
cosine_distance
euclidean_distance
is_confusion_pair
confusion_count
```

每个 gloss 至少保留最近 10 个 neighbor。

### 9.3 hard pair center distance

对 hard_pair_list 中的每个 pair，提取 train center 距离：

```text
true_gloss_center vs pred_gloss_center
```

输出：

```text
S7_hard_pair_analysis/results/hard_pair_center_distance.csv
```

字段：

```text
true_gloss
pred_gloss
confusion_count
top5_contains_true_ratio
mean_true_rank
cosine_distance
euclidean_distance
true_center_neighbor_rank_of_pred
pred_center_neighbor_rank_of_true
```

解释：

```text
如果 confusion pair 的 center distance 很小，说明 pair 在 embedding 空间中本身接近，适合 margin / hard pair ranking。
如果 center distance 不小但仍混淆，可能是个别 signer、样本质量或局部轨迹问题。
```

### 9.4 错误样本到类中心距离

对 test split 中 Top-1 错误样本，计算：

```text
distance(sample_embedding, true_class_center)
distance(sample_embedding, predicted_class_center)
margin = dist_to_true_center - dist_to_pred_center
```

输出：

```text
S7_hard_pair_analysis/results/test_error_sample_center_distance.csv
```

字段：

```text
sample_id
participant_id
true_gloss
top1_pred_gloss
rank_of_true_gloss
top5_correct
dist_to_true_center_cosine
dist_to_pred_center_cosine
cosine_margin_true_minus_pred
dist_to_true_center_euclidean
dist_to_pred_center_euclidean
euclidean_margin_true_minus_pred
true_logit
pred_logit
logit_margin_pred_minus_true
npz_path
```

解释：

```text
margin > 0：样本离预测类中心更近，说明 embedding 本身偏向预测类。
margin < 0：样本离真实类中心更近但 classifier 仍预测错误，说明分类头/边界可能不稳定。
```

注意：

```text
这里的 margin 是相对于 train class center 的 proxy margin，不等同于 classifier logits margin。
为辅助判断分类头排序问题，建议同时导出 true_logit、pred_logit、logit_margin_pred_minus_true。
```

其中：

```text
true_logit = S5 classifier 对真实 gloss_label 的 logit
pred_logit = S5 classifier 对 top1_pred_label 的 logit
logit_margin_pred_minus_true = pred_logit - true_logit
```

### 9.5 hard pair split 对比

为了回答 hard pair 是 train 也难，还是主要出现在 unseen signer val/test，S7 需要在 train / val / test 上统计 hard pair 的 split 分布。

输出：

```text
S7_hard_pair_analysis/results/hard_pair_split_comparison.csv
```

字段：

```text
split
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

说明：

```text
只统计 hard_pair_list.csv 中的 pair。
train/val/test 均基于对应 S6 predictions，口径与 S6 confusion pair 一致。
```

### 9.6 错误集中度分析

为了判断少数 gloss 是否主导 Top-1 排序错误，S7 需要按 true gloss 统计 test split 错误集中度。

输出：

```text
S7_hard_pair_analysis/results/error_concentration_by_gloss.csv
```

字段：

```text
gloss_name
num_test_samples
top1_error_count
top1_error_ratio_within_gloss
top5_wrong_count
top5_wrong_ratio_within_gloss
top1_wrong_top5_correct_count
top1_error_share_among_all_errors
cumulative_top1_error_share
```

排序：

```text
按 top1_error_count 从高到低排序。
```

---

## 十、Hard pair 可视化

S7 至少生成以下图表：

```text
1. rank_bucket_distribution_by_split.png
   - train/val/test 的 rank=1/2/3/4/5/>5 分布

2. top1_wrong_top5_correct_rank_distribution.png
   - test 中 Top-1 错但 Top-5 对样本的 true rank=2/3/4/5 分布

3. hard_pair_confusion_count_top20.png
   - hard pair count top20

4. hard_pair_bidirectional_heatmap.png
   - top hard gloss 的 pairwise confusion heatmap

5. class_center_distance_heatmap_top_hard_glosses.png
   - hard gloss 子集的 center distance heatmap

6. hard_pair_center_distance_vs_confusion_count.png
   - x = center cosine distance, y = confusion count

7. error_sample_margin_distribution.png
   - Top-1 错误样本的 true-vs-pred center margin 分布

8. hard_pair_embedding_pca_top_pairs.png
   - 选取 top 5 hard pairs，在 final_embedding PCA 或 UMAP 中可视化真实类和预测类样本
```

注意：

```text
PCA/UMAP 只用于可视化，不作为定量结论。
如果使用 UMAP，需要固定 random_state=42。
若 UMAP 未安装，可以只做 PCA，并在报告中说明。
```

---

## 十一、Top hard pairs 局部样本导出

对 top 10 hard pairs，导出对应的 test 样本清单：

```text
S7_hard_pair_analysis/results/top10_hard_pair_samples.csv
```

字段：

```text
pair_id
true_gloss
pred_gloss
sample_id
participant_id
rank_of_true_gloss
top5_correct
top5_pred_glosses
top5_probs
dist_to_true_center_cosine
dist_to_pred_center_cosine
cosine_margin_true_minus_pred
npz_path
true_logit
pred_logit
logit_margin_pred_minus_true
```

目的：

```text
方便后续回看 raw video / keypoint sequence / 可视化轨迹。
```

---

## 十二、输出目录结构

S7 所有文件放在项目根目录：

```text
S7_hard_pair_analysis/
  README.md
  configs/
    S7_hard_pair_analysis.yaml
  src/
    extract_embeddings.py
    analyze_rank_distribution.py
    analyze_hard_pairs.py
    analyze_embedding_distance.py
    visualize_hard_pairs.py
    utils.py
  embeddings/
    train_final_embedding.npz
    val_final_embedding.npz
    test_final_embedding.npz
  results/
    rank_bucket_summary.csv
    top1_wrong_top5_correct_rank_distribution.csv
    hard_pair_list.csv
    hard_pair_bidirectional_analysis.csv
    train_class_centers.npz
    class_center_distance_matrix.csv
    class_center_nearest_neighbors.csv
    hard_pair_center_distance.csv
    test_error_sample_center_distance.csv
    top10_hard_pair_samples.csv
    hard_pair_split_comparison.csv
    error_concentration_by_gloss.csv
  figures/
    rank_bucket_distribution_by_split.png
    top1_wrong_top5_correct_rank_distribution.png
    hard_pair_confusion_count_top20.png
    hard_pair_bidirectional_heatmap.png
    class_center_distance_heatmap_top_hard_glosses.png
    hard_pair_center_distance_vs_confusion_count.png
    error_sample_margin_distribution.png
    hard_pair_embedding_pca_top_pairs.png
  reports/
    S7_hard_pair_analysis_report.md
```

任务完成后，还需要同步保存最终报告到：

```text
agent_report/S7_hard_pair_analysis_report.md
```

---

## 十三、报告要求

### 13.1 使用的输入

报告必须记录：

```text
S5 checkpoint path
S6 predictions path
S6 confusion pair path
train/val/test sample count
num_gloss
embedding_dim
preflight check result
S6 predictions 与 S7 embedding 的 sample_id 顺序对齐结果
```

### 13.2 Rank 分布结论

报告必须记录：

```text
train / val / test 中 rank=1/2/3/4/5/>5 的 count 和 ratio
Top-1 错但 Top-5 对样本中 rank=2/3/4/5 的分布
```

并客观判断：

```text
错误是否主要集中在 rank=2
Top-1 排序是否是主要瓶颈
```

### 13.3 Hard pair 列表

报告必须列出：

```text
test top 20 hard pairs
top 10 bidirectional hard pairs
top 10 unidirectional hard pairs
hard pairs 在 train / val / test 的 count 与 mean_true_rank 对比
```

每项包含：

```text
true_gloss
pred_gloss
count
top5_contains_true_ratio
mean_true_rank
```

### 13.4 Embedding 距离分析

报告必须列出：

```text
center distance 最小的前 20 个 gloss pairs
hard pair 中 center distance 最小的前 10 个
hard pair 中 confusion count 高但 center distance 不小的 pair
```

并说明：

```text
哪些 hard pairs 可能是 embedding 空间中真实接近
哪些 hard pairs 可能不是中心距离问题，而是样本质量或局部动作问题
```

### 13.5 错误样本 margin 分析

报告必须统计：

```text
Top-1 错误样本中 margin > 0 的比例
Top-1 错误样本中 margin < 0 的比例
Top-5 wrong 样本的平均 margin
Top-1 wrong but Top-5 correct 样本的平均 margin
Top-1 错误样本中 logit_margin_pred_minus_true 的均值和中位数
```

解释：

```text
margin > 0 多：embedding 更靠近错误类，说明 representation/hard pair 接近是主因。
margin < 0 多：embedding 更靠近真实类但分类头仍错，说明 classifier boundary / logits 排序可能是主因。
```

### 13.6 后续建议

根据结果给出建议：

```text
如果 hard pairs 的 center distance 很小且混淆集中，建议后续尝试 ArcFace / margin classifier / hard-pair loss。
如果 Top-1 错误多数 true rank=2，建议优先做 margin/ranking 优化。
如果 Top-5 wrong 样本集中在少数 gloss，建议回看这些 gloss 的 raw data 和 keypoint quality。
如果 confusion pair 多为单向，建议检查类别不均衡、某类原型过强或样本质量差异。
如果 margin < 0 的错误很多，建议检查分类头 logits、校准、归一化或 margin loss。
```

### 13.7 解释边界

报告必须写明：

```text
Hard pair analysis 只说明当前模型的错误结构，不直接证明某种训练方法一定有效。
PCA/UMAP 只用于可视化，不作为定量结论。
Center distance 基于 train class center，可能受 train signer 分布影响。
test split 只用于诊断，不用于调参或选择模型。
```

---

## 十四、验收标准

S7 完成需要满足：

```text
1. 成功读取 S6 predictions 和 confusion pair 文件
2. 成功加载 S5 best checkpoint
3. 模型全程 eval + frozen
4. 成功提取 train/val/test final_embedding
5. 生成 rank_bucket_summary.csv
6. 生成 hard_pair_list.csv
7. 生成 bidirectional hard pair 分析
8. 生成 class center distance matrix 和 nearest neighbors
9. 生成 hard pair center distance 表
10. 生成 test error sample center distance 表
11. 生成 top10 hard pair samples 表
12. 生成 hard_pair_split_comparison.csv
13. 生成 error_concentration_by_gloss.csv
14. 生成至少 8 张可视化图表
15. 生成 S7_hard_pair_analysis_report.md
16. 同步保存报告到 agent_report/S7_hard_pair_analysis_report.md
17. 不训练、不修改任何模型 checkpoint
```

---

## 十五、注意事项

1. S7 是诊断任务，不是训练任务。
2. 不要因为 test hard pair 结果直接修改模型或调参。
3. 不要重新计算与 S6 不同口径的 Top-k 结果。
4. 不要把 PCA/UMAP 可视化当作主要证据。
5. 对 hard pair 的判断必须结合 count、rank、center distance 和样本 margin。
6. 如果某些 hard pair 的 center distance 不近但混淆高，应优先回看数据质量，而不是直接上 margin loss。
7. 如果某些 pair 是语义相关但动作不一定相似，也要以 embedding 距离和样本可视化为准。
8. S7 只能读取 S5/S6 既有产物，不允许覆盖 S5 或 S6 的 checkpoint、metrics、predictions、figures 或 reports。
9. PCA 是默认可视化方法；UMAP 是可选增强，缺少依赖时不得导致任务失败。
