# S7 Hard Pair Analysis Report

## 1. 使用的输入

- S5 checkpoint: `S5_channel_attn_grl/checkpoints/S5_channel_attn_grl_best.pth` (epoch 16)
- S5 config: `S5_channel_attn_grl/configs/S5_channel_attn_grl.yaml`
- S6 predictions: `S6_topk_analysis/predictions/{train,val,test}_predictions_topk.csv`
- S6 confusion pairs: `S6_topk_analysis/results/test_top1_confusion_pairs.csv`
- S3 splits: `S3_train/splits/{train,val,test}.csv`
- num_gloss: 80, embedding_dim: 256
- Train samples: 24088, Val: 2908, Test: 2640

### Preflight Check

全部通过:
- S6 三个 predictions CSV 均存在
- S6 topk_summary_metrics.json 存在
- S6 test_top1_confusion_pairs.csv 存在
- S5 checkpoint 存在，label_to_idx=80, num_gloss=80, classifier.weight=[80, 256]
- S3 splits 存在
- S6 predictions 中 top5_pred_glosses 为合法 JSON list，长度=5
- top5_correct=1 时 gloss_name 在 top5_pred_glosses 中
- S6 predictions 与 S3 CSV sample_id 可对应
- S6 predictions 与 S7 embedding 的 sample_id 顺序严格对齐 (assert 通过)

---

## 2. Rank 分布结论

### 2.1 全局 rank 分布

| Split | Rank=1    | Rank=2    | Rank=3    | Rank=4    | Rank=5   | Rank>5   |
|-------|-----------|-----------|-----------|-----------|----------|----------|
| train | 21116 (87.66%) | 2090 (8.68%) | 442 (1.83%) | 148 (0.61%) | 71 (0.29%) | 221 (0.92%) |
| val   | 2158 (74.21%) | 407 (13.99%) | 120 (4.13%) | 57 (1.96%) | 36 (1.24%) | 130 (4.47%) |
| test  | 1924 (72.88%) | 355 (13.45%) | 108 (4.09%) | 59 (2.23%) | 32 (1.21%) | 162 (6.14%) |

### 2.2 Top-1 错但 Top-5 对样本的 rank 分布 (test)

| Rank | Count | Ratio |
|------|-------|-------|
| 2    | 355   | 64.1% |
| 3    | 108   | 19.5% |
| 4    | 59    | 10.7% |
| 5    | 32    | 5.8%  |

### 2.3 判断

- test split 上 64.1% 的 Top-1 错但 Top-5 对样本的正确类排在 rank=2
- 加上 rank=3 的 19.5%，共 83.6% 的正确类排在前 3 位
- 错误主要集中在 rank=2，说明模型已经非常接近正确预测
- Top-1 排序是当前主要瓶颈

---

## 3. Hard Pair 列表

### 3.1 Test Top 20 Hard Pairs

| True Gloss   | Pred Gloss  | Count | Top5 Contains True | Mean Rank |
|-------------|------------|-------|-------------------|-----------|
| wake        | awake      | 23    | 1.000             | 2.00      |
| mouse       | shhh       | 23    | 0.913             | 2.91      |
| pen         | pencil     | 23    | 1.000             | 2.00      |
| goose       | duck       | 21    | 1.000             | 2.24      |
| hear        | listen     | 19    | 1.000             | 2.00      |
| kiss        | kitty      | 18    | 1.000             | 2.78      |
| listen      | owl        | 14    | 0.000             | 23.07     |
| home        | kiss       | 13    | 1.000             | 2.00      |
| first       | gift       | 12    | 0.833             | 3.42      |
| bye         | alligator  | 11    | 0.636             | 4.45      |
| pizza       | look       | 11    | 1.000             | 3.45      |
| lips        | tooth      | 11    | 1.000             | 2.73      |
| who         | shhh       | 10    | 1.000             | 3.00      |
| taste       | mad        | 10    | 0.900             | 3.10      |
| drink       | nuts       | 10    | 0.900             | 2.80      |
| doll        | shhh       | 9     | 0.889             | 2.78      |
| hear        | ear        | 9     | 1.000             | 2.11      |
| lips        | mouth      | 9     | 1.000             | 2.00      |
| glasswindow | tooth      | 8     | 1.000             | 3.00      |
| duck        | bird       | 7     | 1.000             | 2.57      |

### 3.2 双向 vs 单向混淆

总共 58 个 hard pairs，去重后 51 个 unordered pairs，其中 7 个是双向的:

| Gloss A      | Gloss B     | A→B | B→A | Total | Dir Ratio | Bidirectional |
|-------------|------------|-----|-----|-------|-----------|---------------|
| awake       | wake       | 3   | 23  | 26    | 0.8846    | Yes           |
| pen         | pencil     | 23  | 3   | 26    | 0.8846    | Yes           |
| hear        | listen     | 19  | 5   | 24    | 0.7917    | Yes           |
| lips        | mouth      | 9   | 7   | 16    | 0.5625    | Yes           |
| glasswindow | tooth      | 8   | 7   | 15    | 0.5333    | Yes           |

以下为单向混淆 (44 个 pair):

| True Gloss  | Pred Gloss | Count | Directionality |
|------------|-----------|-------|----------------|
| mouse      | shhh      | 23    | 1.000 (单向)   |
| goose      | duck      | 21    | 1.000 (单向)   |
| kiss       | kitty     | 18    | 1.000 (单向)   |
| listen     | owl       | 14    | 1.000 (单向)   |
| home       | kiss      | 13    | 1.000 (单向)   |
| first      | gift      | 12    | 1.000 (单向)   |
| pizza      | look      | 11    | 1.000 (单向)   |
| bye        | alligator | 11    | 1.000 (单向)   |
| lips       | tooth     | 11    | 1.000 (单向)   |
| who        | shhh      | 10    | 1.000 (单向)   |

解释:
- 双向混淆 (lips/mouth, pen/pencil, awake/wake, glasswindow/tooth, hear/listen): 真实类间边界接近
- 单向混淆 (mouse→shhh, goose→duck, kiss→kitty, listen→owl): 可能是某类原型过强、类别不均衡、或某类检测质量差

### 3.3 Hard pairs 在 train/val/test 的 split 对比

train 上也存在同样的 confusion patterns，但规模较小。以 top 5 hard pairs 为例:

| Pair          | Train Count | Val Count | Test Count |
|--------------|------------|----------|-----------|
| wake→awake   | 7          | 2        | 23        |
| mouse→shhh   | 6          | 17       | 23        |
| pen→pencil   | 4          | 3        | 23        |
| goose→duck   | 7          | 9        | 21        |
| hear→listen  | 1          | 8        | 19        |

训练集上也存在这些混淆，但未见 signer val/test 上更为严重。

---

## 4. Embedding 距离分析

### 4.1 Center Distance 最小的前 20 个 gloss pairs

| Gloss A      | Gloss B      | Cosine Distance | Euclidean Dist |
|-------------|-------------|-----------------|----------------|
| wake        | awake       | 0.001847        | 0.9487         |
| lips        | mouth       | 0.021930        | 3.3415         |
| young       | old         | 0.036415        | 4.2396         |
| alligator   | bye         | 0.040630        | 4.3447         |
| bee         | bird        | 0.047553        | 4.8712         |
| cat         | mom         | 0.056965        | 5.1452         |
| nap         | sleepy      | 0.059610        | 4.9694         |
| napkin      | pajamas     | 0.062032        | 5.2511         |
| mad         | taste       | 0.065921        | 5.4884         |
| man         | who         | 0.066828        | 5.0404         |

### 4.2 Hard pair 中 Center Distance 最小的前 10 个

| True Gloss   | Pred Gloss  | Count | Cosine Dist | True NN Rank of Pred | Pred NN Rank of True |
|-------------|------------|-------|-------------|---------------------|---------------------|
| wake        | awake      | 23    | 0.001847    | 1                   | 1                   |
| lips        | mouth      | 9     | 0.021930    | 1                   | 1                   |
| pen         | pencil     | 23    | 0.072764    | 1                   | 1                   |
| goose       | duck       | 21    | 0.102248    | 1                   | 1                   |
| hear        | listen     | 19    | 0.119273    | 1                   | 1                   |
| hear        | ear        | 9     | 0.163631    | 2                   | 1                   |
| glasswindow | tooth      | 8     | 0.233561    | 1                   | 1                   |
| lips        | tooth      | 11    | 0.240023    | 2                   | 2                   |
| home        | kiss       | 13    | 0.353457    | 1                   | 2                   |

这些 pair 在 class center 距离上确实很近，说明 embedding 空间中真实接近。

### 4.3 Confusion count 高但 center distance 不小的 pair

| True Gloss | Pred Gloss | Count | Cosine Dist | 说明 |
|-----------|-----------|-------|-------------|------|
| mouse     | shhh      | 23    | 0.6194      | Count 高但 center 不近 |
| kiss      | kitty     | 18    | 0.7628      | Count 高但 center 远 |
| listen    | owl       | 14    | 1.0734      | Count 高但 center 最远 |
| pizza     | look      | 11    | 0.6696      | Count 高但 center 不近 |
| drink     | nuts      | 10    | 0.8560      | Count 高但 center 不近 |

这些 pair 可能不是中心距离问题，而是样本质量、个别 signer 或局部动作表达不稳定。

---

## 5. 错误样本 Margin 分析

### 5.1 Margin 统计 (test Top-1 错误样本, N=716)

| 指标 | 值 |
|------|-----|
| cosine_margin > 0 的样本数 (embedding 更靠近错误类) | 600 (83.8%) |
| cosine_margin < 0 的样本数 (embedding 更靠近真实类) | 116 (16.2%) |
| Top-5 仍错样本的平均 cosine_margin | 0.3934 |
| Top-1 错但 Top-5 对样本的平均 cosine_margin | 0.1134 |
| logit_margin_pred_minus_true mean | 3.6005 |
| logit_margin_pred_minus_true median | 2.6447 |

### 5.2 解释

- 83.8% 的 Top-1 错误样本在 embedding 空间中更靠近预测类中心而非真实类中心 (margin > 0)
- 这说明大部分 Top-1 错误是 embedding/hard pair 距离过近导致的，而非分类头排序失败
- Top-5 仍错样本的平均 margin (0.3934) 明显大于 Top-1 错但 Top-5 对样本 (0.1134)，说明 Top-5 错样本在 embedding 空间中离真实类更远
- margin < 0 的 116 个样本 (16.2%): embedding 更靠近真实类但分类头预测错误，这些可能更适合 margin classifier / logits calibration 解决
- logit_margin_pred_minus_true mean=3.60, median=2.65 较大，说明 classifier 对错误类的 logit 输出明显高于真实类

---

## 6. 错误集中度分析

Test split 上 Top-1 错误 716 个，按 gloss 集中度:

| Gloss  | Error Count | Error Share | Cum Share |
|--------|------------|-------------|-----------|
| goose  | 29         | 4.05%       | 4.05%     |
| hear   | 28         | 3.91%       | 7.96%     |
| lips   | 28         | 3.91%       | 11.87%    |
| mouse  | 27         | 3.77%       | 15.64%    |
| pen    | 27         | 3.77%       | 19.41%    |
| wake   | 25         | 3.49%       | 22.91%    |
| listen | 25         | 3.49%       | 26.40%    |
| kiss   | 20         | 2.79%       | 29.19%    |
| closet | 19         | 2.65%       | 31.84%    |
| awake  | 18         | 2.51%       | 34.36%    |

Top 5 glosses 占 19.4% Top-1 错误，Top 10 占 34.4%。错误没有过度集中在少数类别，而是分布在多个 gloss 上。

---

## 7. 解释边界

- Hard pair analysis 只说明当前 S5 模型的错误结构，不直接证明某种训练方法一定有效
- PCA 只用于可视化，不作为定量结论
- Center distance 基于 train class center，可能受 train signer 分布影响
- test split 只用于诊断，不用于调参或选择模型
- cosine_margin 基于 train class center，不等同于 classifier logits margin

---

## 8. 后续建议

基于 S7 结果:

1. **Top-1 错误 64.1% 为 rank=2**: 大多正确类排在第二候选位，优先做 margin/ranking 优化 (ArcFace / margin classifier / large-margin softmax)。

2. **83.8% 错误 margin > 0**: embedding 层面确实更靠近错误类，hard pairs 是主要矛盾。建议优先使用 center distance 很近的 hard pair (wake/awake, lips/mouth, pen/pencil, goose/duck, hear/listen) 作为 margin loss 的重点关注对。

3. **margin < 0 的 116 个样本 (16.2%)**: embedding 靠近真实类但分类头预测错误，说明 classifier boundary 可能不够锐利，直接适合 ArcFace / margin classifier。

4. **mouse→shhh, kiss→kitty, listen→owl**: center distance 不近但 confusion count 高，建议回看这些 pair 的 raw data 和 keypoint quality，而不是直接上 margin loss。

5. **单向混淆 (44/51 pairs)**: 大多数 confused pairs 是单向的。directionality_ratio = 1.0 的 pair 可能涉及类别不均衡或某类原型过强，需要检查样本质量差异。

6. **错误分散**: 错误没有集中在少数 gloss，说明 margin/ranking 改进应是全局性的，不应只针对个别 hard pair。

7. **listen→owl (mean rank=23.07, top5_contains=0.0)**: 最严重的 representation 问题，建议优先回看 listen 和 owl 的 raw video / keypoint sequence。
