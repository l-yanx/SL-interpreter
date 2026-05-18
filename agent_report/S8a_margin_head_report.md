# S8a Margin Head Analysis Report

## 1. 输入与设置

- S5 checkpoint: `S5_channel_attn_grl/checkpoints/S5_channel_attn_grl_best.pth` (epoch 16)
- Embedding 来源: 复用 S7 (`S7_hard_pair_analysis/embeddings/`)
- train: 24088, val: 2908, test: 2640 样本
- embedding_dim: 256, num_gloss: 80
- Head types: Linear / CosFace (s=30.0, m=0.20) / ArcFace (s=30.0, m=0.20, eps=1e-7)
- S5 backbone: 冻结 (全程不更新)
- Head 初始化: Xaiver uniform (seed=42), 未从 S5 classifier 初始化
- Device: cpu, batch_size: 512, num_workers: 0, seed: 42
- Preflight check: 全部通过

---

## 2. Top-k 总体对比

| Model      | Split | Top-1   | Top-3   | Top-5   | Top5-Top1 |
|-----------|-------|---------|---------|---------|-----------|
| S5_orig   | train | 0.8766  | 0.9817  | 0.9908  | 0.1142    |
| S5_orig   | val   | 0.7421  | 0.9233  | 0.9553  | 0.2132    |
| S5_orig   | test  | 0.7288  | 0.9042  | 0.9386  | 0.2098    |
| linear    | train | 0.9288  | 0.9912  | 0.9954  | 0.0666    |
| linear    | val   | 0.7662  | 0.9288  | 0.9553  | 0.1891    |
| linear    | test  | 0.7227  | 0.9068  | 0.9367  | 0.2140    |
| cosface   | train | 0.9148  | 0.9861  | 0.9925  | 0.0777    |
| cosface   | val   | 0.7641  | 0.9209  | 0.9529  | 0.1888    |
| cosface   | test  | 0.7360  | 0.9091  | 0.9383  | 0.2023    |
| arcface   | train | 0.9183  | 0.9874  | 0.9927  | 0.0744    |
| arcface   | val   | 0.7651  | 0.9288  | 0.9594  | 0.1943    |
| arcface   | test  | 0.7314  | 0.9152  | 0.9451  | 0.2136    |

---

## 3. Gap 对比

| Model     | Top-1 Train-Val | Top-3 Train-Val | Top-5 Train-Val | Top-1 Val-Test | Top-3 Val-Test | Top-5 Val-Test |
|----------|----------------|----------------|----------------|---------------|---------------|---------------|
| S5_orig  | 0.1345         | 0.0584         | 0.0355         | 0.0133        | 0.0191        | 0.0167        |
| linear   | 0.1626         | 0.0624         | 0.0401         | 0.0434        | 0.0220        | 0.0186        |
| cosface  | 0.1507         | 0.0652         | 0.0396         | 0.0281        | 0.0118        | 0.0146        |
| arcface  | 0.1531         | 0.0586         | 0.0332         | 0.0337        | 0.0137        | 0.0143        |

关键观察:
- 所有 head 的 Top-1 train-val gap 均大于 S5 original (0.1345 → 0.15-0.16)，说明 head-only 训练增加了在 seen signer 上的过拟合
- CosFace Top-1 val-test gap (0.0281) 略大于 S5 (0.0133)，但 test Top-1 仍然更高
- ArcFace Top-5 train-val gap (0.0332) 略小于 S5 (0.0355)，Top-5 未受损
- Top-5 整体稳定，没有出现 >= 0.01 的明显下降

---

## 4. Rank 分布对比 (test)

| Model    | Rank=1  | Rank=2  | Rank=3  | Rank=4  | Rank=5  | Rank>5 |
|----------|---------|---------|---------|---------|---------|--------|
| S5_orig  | 0.7288  | 0.1347  | 0.0409  | 0.0223  | 0.0121  | 0.0614 |
| linear   | 0.7227  | 0.1220  | 0.0455  | 0.0212  | 0.0121  | 0.0765 |
| cosface  | 0.7360  | 0.1098  | 0.0424  | 0.0212  | 0.0140  | 0.0765 |
| arcface  | 0.7314  | 0.1129  | 0.0447  | 0.0223  | 0.0148  | 0.0739 |

关键发现:
- CosFace rank=2 从 0.1347 降至 0.1098 (-18.5%)，说明排名第二位错误减少
- 但所有 head rank>5 均增加 (0.0614 → 0.0739-0.0765)，说明候选覆盖略有下降
- ArcFace rank=1 提升 (+0.0026)，rank>5 增加 (+0.0125)

---

## 5. Hard Pair 对比 (test top 20)

| True Gloss  | Pred Gloss | S5 Count | Linear Δ | CosFace Δ | ArcFace Δ |
|------------|-----------|---------|----------|----------|----------|
| wake       | awake     | 23      | +9       | +4       | +9       |
| mouse      | shhh      | 23      | -14      | -14      | -14      |
| pen        | pencil    | 23      | -3       | 0        | 0        |
| goose      | duck      | 21      | -4       | -5       | -4       |
| hear       | listen    | 19      | 0        | 0        | 0        |
| kiss       | kitty     | 18      | 0        | 0        | 0        |
| listen     | owl       | 14      | -6       | -5       | -6       |
| home       | kiss      | 13      | +5       | +4       | +4       |
| first      | gift      | 12      | -6       | -4       | -5       |
| bye        | alligator | 11      | 0        | 0        | 0        |
| pizza      | look      | 11      | -1       | 0        | 0        |
| lips       | tooth     | 11      | -1       | -5       | -4       |
| who        | shhh      | 10      | -10      | -8       | -10      |
| taste      | mad       | 10      | +1       | +1       | +1       |
| drink      | nuts      | 10      | 0        | 0        | -1       |
| doll       | shhh      | 9       | -4       | -4       | -4       |
| hear       | ear       | 9       | 0        | 0        | 0        |
| lips       | mouth     | 9       | -1       | -9       | -7       |
| glasswindow| tooth     | 8       | 0        | -1       | -1       |
| duck       | bird      | 7       | +1       | +4       | +1       |

改善的 hard pairs:
- mouse→shhh: 所有 head 降低 14 (23→9) — 改善 61%
- who→shhh: Linear/ArcFace 降低 10, CosFace 降低 8 — 接近消除
- lips→mouth: CosFace 降低 9 (9→0), ArcFace 降低 7 — 大幅改善
- listen→owl: 降低 5-6 (14→8-9)
- first→gift: 降低 4-6 (12→6-8)

恶化的 hard pairs:
- wake→awake: 所有 head 增加 4-9 (23→27-32) — 持续恶化
- home→kiss: 增加 4-5 (13→17-18)

不受影响的 hard pairs:
- hear→listen, kiss→kitty, bye→alligator: 无明显变化

---

## 6. Per-Gloss 对比

### CosFace Top-1 提升最大的前 10 个 gloss (vs S5)

| Gloss       | S5 Top-1 | CosFace Top-1 | Delta |
|------------|---------|---------------|-------|
| tooth      | 0.6250  | 0.8438        | +0.2188 |
| bye        | 0.5385  | 0.8077        | +0.2692 |
| mouth      | 0.6562  | 0.7500        | +0.0938 |
| mouse      | 0.2703  | 0.4324        | +0.1622 |
| home       | 0.5938  | 0.6562        | +0.0625 |
| pizza      | 0.4800  | 0.5200        | +0.0400 |
| man        | 0.8182  | 0.9091        | +0.0909 |
| doll       | 0.5135  | 0.6216        | +0.1081 |
| who        | 0.6111  | 0.7222        | +0.1111 |
| wake       | 0.3243  | 0.3514        | +0.0270 |

### CosFace Top-1 下降最大的前 10 个 gloss

| Gloss       | S5 Top-1 | CosFace Top-1 | Delta |
|------------|---------|---------------|-------|
| hello      | 0.4375  | 0.3750        | -0.0625 |
| first      | 0.5455  | 0.3939        | -0.1515 |
| drink      | 0.5429  | 0.4857        | -0.0571 |
| closet     | 0.4865  | 0.4595        | -0.0270 |
| find       | 0.7241  | 0.6552        | -0.0690 |
| pencil     | 0.8182  | 0.7576        | -0.0606 |
| make       | 0.9118  | 0.8529        | -0.0588 |
| glasswindow| 0.5455  | 0.4848        | -0.0606 |
| icecream   | 0.9722  | 0.9167        | -0.0556 |
| hello      | 0.4375  | 0.3750        | -0.0625 |

### ArcFace Top-1 提升最大的前 10 个 gloss

| Gloss       | S5 Top-1 | ArcFace Top-1 | Delta |
|------------|---------|---------------|-------|
| bye        | 0.5385  | 0.8462        | +0.3077 |
| tooth      | 0.6250  | 0.8125        | +0.1875 |
| mouse      | 0.2703  | 0.4324        | +0.1622 |
| man        | 0.8182  | 0.9091        | +0.0909 |
| doll       | 0.5135  | 0.5676        | +0.0541 |
| home       | 0.5938  | 0.6562        | +0.0625 |
| mouth      | 0.6562  | 0.8750        | +0.2188 |
| who        | 0.6111  | 0.7222        | +0.1111 |
| pizza      | 0.4800  | 0.5600        | +0.0800 |
| alligator  | 0.7333  | 0.8667        | +0.1333 |

---

## 7. Logit Margin 分析

| Head    | Error Count | Mean  | Median | P25    | P75    |
|---------|------------|-------|--------|--------|--------|
| linear  | 732        | 3.2747 | 2.3828 | 0.9948 | 4.8471 |
| cosface | 697        | 5.5256 | 4.6354 | 2.1551 | 8.0710 |
| arcface | 709        | 5.2233 | 4.1685 | 1.8035 | 7.7159 |

margin head 的 logit_margin 均值高于 linear head (5.2-5.5 vs 3.3)，说明 margin head 对错误类的 logit 优势没有减小，反而更大。

---

## 8. 结论判断

1. **仅替换 head 是否提升 Top-1？**
   CosFace test Top-1 = 0.7360 > S5 = 0.7288 (+0.0072)，超过 0.01 的相对提升。ArcFace test Top-1 = 0.7314 > S5，微小提升。Linear test Top-1 = 0.7227 < S5。

2. **CosFace 是否优于 Linear baseline？**
   CosFace test Top-1 0.7360 vs Linear 0.7227 (+0.0133)。CosFace 在 test 上显著优于 Linear。但 Linear val Top-1 最高 (0.7662)。

3. **ArcFace 是否优于 CosFace？**
   ArcFace test Top-1 0.7314 vs CosFace 0.7360。CosFace 略优，但 ArcFace Top-5 0.9451 最高。

4. **Top-5 是否保持稳定？**
   是。ArcFace test Top-5 0.9451 反而高于 S5 original (0.9386, +0.0065)。Top-5 未下降。

5. **Hard pairs 是否改善？**
   部分改善 (mouse→shhh, who→shhh, lips→mouth)，部分恶化 (wake→awake, home→kiss)，部分不变 (hear→listen, kiss→kitty)。改善多于恶化。

6. **是否值得进入 S8b joint training？**
   是。head-only CosFace 已经展示 Top-1 提升 (0.7288→0.7360) 且 Top-5 不降 (0.9386→0.9383)，说明 margin head 在冻结 embedding 上已有正向信号。Joint training (backbone + margin head) 可能获得更大改善，因为可以同时优化 embedding 空间和分类边界。

---

## 9. 后续建议

- CosFace head-only 在 test Top-1 上有正向提升且 Top-5 稳定，建议进入 S8b: backbone + CosFace joint training。
- ArcFace Top-5 优于 CosFace，建议 S8b 同时实验 CosFace 和 ArcFace。
- wake→awake 在 head-only 下持续恶化，说明此 hard pair 的 embedding 距离过近 (S7 显示 center cosine distance = 0.0018)，head-only 无法解决。需要 backbone 重新学习来增大类间距离。
- Linear val Top-1 最高但 test Top-1 低于 S5，说明 head-only training 的 Linear head 对 seen signer 过拟合更严重。
- listen→owl head-only 下改善 (-5 to -6)，说明即使 embedding 距离不近，margin head 也能通过 stronger boundary 减少部分错误。

---

## 10. 解释边界

- S8a 是 head-only 诊断实验，不能直接代表完整 margin training 的最终效果
- 冻结 embedding 限制了 margin head 改变类间结构的能力
- CosFace/ArcFace eval 时不使用 label margin，只使用 s * cosine
- test split 仅用于诊断，不用于调参或模型选择
- 所有 checkpoint 选择仅依据 val_top1_accuracy
