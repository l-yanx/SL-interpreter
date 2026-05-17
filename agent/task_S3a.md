# task_S3a.md

## 任务名称

S3a：基于 S3_base checkpoint 的 embedding PCA 可视化诊断

## 任务背景

S3 阶段已经完成 Small / Base / Large 三组 baseline backbone 训练。当前 S3 结果显示：

```text
S3_small: val acc = 0.7331, test acc = 0.7273
S3_base:  val acc = 0.7431, test acc = 0.7068
S3_large: val acc = 0.5808, test acc = 0.5939
```

S3a 选择 `S3_base` 作为诊断对象。原因是 `S3_base` 具有比 `S3_small` 更强的学习能力，同时表现出更明显的 train-val / val-test gap，适合作为后续分析过拟合、signer 结构残留和 embedding 结构变化的研究对象。

S3a 阶段不继续训练 backbone，也不引入 SRM、GRL、ArcFace、signer adversarial、contrastive loss 或 signer probe。S3a 只做 PCA 可视化诊断，用于观察 S3_base 学到的 embedding 在低维空间中更倾向于按 gloss 聚集，还是按 signer 聚集。

S3a 的核心问题是：

```text
S3_base 的特征空间主要由 gloss 结构主导，还是由 signer 结构主导？
```

S3a 的结果将用于辅助后续 S3b / SRM / GRL 的实验设计，但 S3a 本身不做任何模型结构修改。

---

## 一、输入依赖

### 1.1 使用 S3 产物

S3a 必须基于 S3 阶段已经生成的文件：

```text
S3_train/checkpoints/S3_base_best.pth
S3_train/results/S3_base_metrics.json
S3_train/splits/train.csv
S3_train/splits/val.csv
S3_train/splits/test.csv
S3_train/configs/S3_baseline.yaml
S3_train/src/models.py
S3_train/src/dataset.py
S3_train/src/utils.py
```

如果 S3 的实际文件名或路径不同，需要在报告中明确记录实际使用路径。

### 1.2 使用的数据来源

S3a 继续使用 S2b 阶段输出的归一化数据。样本划分必须复用 S3 已保存的 split 文件，不允许重新划分 train / val / test。

必须保证：

```text
S3a 使用的 train / val / test 样本与 S3_base 训练时完全一致。
```

### 1.3 模型与 label mapping

S3 checkpoint 不保存 `label_to_idx`。S3a 必须使用 S3 训练时相同的方式重建 label mapping：

```text
label_to_idx 只能从 S3_train/splits/train.csv 的 sign 字段构建
idx_to_label 由 label_to_idx 反向得到
num_gloss = len(label_to_idx)
```

然后使用 S3 代码重建模型：

```python
model = create_model("S3_base", num_classes=num_gloss)
model.load_state_dict(checkpoint["model_state_dict"])
```

禁止从 val / test split 构建 label mapping，也禁止重新排序或手工修改 label id。

---

## 二、任务目标

S3a 需要完成以下目标：

1. 加载 S3_base best checkpoint。
2. 冻结模型参数，只做前向推理。
3. 分别在 train / val / test split 上提取中间特征和最终 embedding。
4. 对不同层的 embedding 做 PCA 降维到 2D。
5. 每一层 embedding 分别按 gloss 和 signer 着色绘图。
6. 观察 S3_base 的特征空间主要按 gloss 成簇，还是按 signer 成簇。
7. 输出 PCA 图像、embedding 文件、PCA 统计信息和客观报告。

---

## 三、模型状态要求

S3a 不允许训练或更新模型。

加载 checkpoint 后必须执行：

```python
model.eval()
for p in model.parameters():
    p.requires_grad = False
```

S3a 中禁止出现：

```text
optimizer.step()
loss.backward()
model.train()
参数更新
重新训练 backbone
重新训练 classifier
signer classifier probe
```

---

## 四、需要提取的特征

S3 阶段模型 forward 已要求支持返回以下内容：

```text
cnn_output
transformer_output
final_embedding
logits
```

S3a 至少提取以下三类 embedding：

```text
1. cnn_output_pooled
2. transformer_output_pooled
3. final_embedding
```

### 4.1 cnn_output_pooled

`cnn_output` 是 Transformer 前的序列特征：

```text
cnn_output: [B, T, C_cnn]
```

需要使用 frame mask 做 masked temporal mean pooling：

```text
cnn_output_pooled: [B, C_cnn]
```

### 4.2 transformer_output_pooled

`transformer_output` 是 Transformer 后的序列特征：

```text
transformer_output: [B, T, C_tf]
```

需要使用 frame mask 做 masked temporal mean pooling：

```text
transformer_output_pooled: [B, C_tf]
```

### 4.3 final_embedding

`final_embedding` 是模型分类头前的最终视频级 embedding：

```text
final_embedding: [B, C_emb]
```

如果 S3_base 的 `final_embedding` 本身已经是 masked pooling 后结果，则直接使用，不需要再次 pooling。

---

## 五、mask 规则

S3a 使用和 S3 相同的 frame mask 规则：

```text
valid_mask: [64, 124]
frame_mask = valid_mask.any(axis=1)  # [64]
```

用于：

```text
cnn_output masked mean pooling
transformer_output masked mean pooling
```

如果某个样本所有帧都无效，需要跳过该样本，并在报告中记录：

```text
split 名称
sample_id
npz_path
原因：all frames invalid
```

正常情况下不应出现全无效样本。

---

## 六、PCA 处理方式

### 6.1 标准化

对每一种 embedding 单独做标准化：

```text
StandardScaler
PCA(n_components=2)
```

标准化和 PCA 拟合方式使用以下固定规则：

```text
只在 train split embedding 上 fit StandardScaler 和 PCA。
然后用同一个 scaler 和 PCA transform train / val / test。
```

不能分别对 train / val / test 单独 fit PCA，否则三个 split 的坐标系不可比较。

### 6.2 PCA 对象

需要分别为三种 embedding 拟合三个 PCA：

```text
cnn_output_pooled PCA
transformer_output_pooled PCA
final_embedding PCA
```

每个 PCA 都需要记录：

```text
explained_variance_ratio_[0]
explained_variance_ratio_[1]
explained_variance_ratio_sum
```

---

## 七、绘图要求

### 7.1 每层 embedding 至少生成六张图

每一类 embedding 都需要对 train / val / test 分别画图，并分别按 gloss 和 signer 着色。

对于 `cnn_output_pooled`：

```text
train: gloss coloring
train: signer coloring
val: gloss coloring
val: signer coloring
test: gloss coloring
test: signer coloring
```

`transformer_output_pooled` 和 `final_embedding` 同理。

因此至少生成：

```text
3 embedding layers × 3 splits × 2 color modes = 18 张 PCA 图
```

### 7.2 图像命名

图像保存到：

```text
S3a_pca/figures/
```

建议命名：

```text
cnn_output_pooled_train_pca_gloss.png
cnn_output_pooled_train_pca_signer.png
cnn_output_pooled_val_pca_gloss.png
cnn_output_pooled_val_pca_signer.png
cnn_output_pooled_test_pca_gloss.png
cnn_output_pooled_test_pca_signer.png

transformer_output_pooled_train_pca_gloss.png
transformer_output_pooled_train_pca_signer.png
transformer_output_pooled_val_pca_gloss.png
transformer_output_pooled_val_pca_signer.png
transformer_output_pooled_test_pca_gloss.png
transformer_output_pooled_test_pca_signer.png

final_embedding_train_pca_gloss.png
final_embedding_train_pca_signer.png
final_embedding_val_pca_gloss.png
final_embedding_val_pca_signer.png
final_embedding_test_pca_gloss.png
final_embedding_test_pca_signer.png
```

### 7.3 合并图

除了单图外，建议额外生成每层的 2×3 合并图：

```text
cnn_output_pooled_pca_grid.png
transformer_output_pooled_pca_grid.png
final_embedding_pca_grid.png
```

每个 grid 中：

```text
第一行：train / val / test 按 gloss 着色
第二行：train / val / test 按 signer 着色
```

如果类别太多导致图例遮挡，可以不在图中显示完整 legend，但必须在报告中说明。

---

## 八、可视化注意事项

### 8.1 gloss 着色

gloss 数量约 80 类，类别较多。绘图时允许：

```text
不显示完整 legend
使用小点
使用 alpha 透明度
```

但颜色映射必须在 train / val / test 中保持一致。

gloss 颜色映射必须基于全局 80 类 `idx_to_label` 或 `label_to_idx` 构建，不能每张图单独分配颜色。也就是说，同一个 gloss 在不同 embedding 层、不同 split、不同单图和 grid 图中必须使用同一种颜色。

### 8.2 signer 着色

signer 数量约 21 个，但每个 split 只包含对应 split 的 signer。

绘图时必须保证：

```text
相同 participant_id 在不同图中使用相同颜色
```

由于 train / val / test signer 交集为空，报告中需要说明：

```text
signer coloring 用于观察同一 split 内不同 signer 的分布结构；由于 split 间 signer 不重合，不能把 val/test 的某个颜色解释为 train 中同一个 signer。
```

### 8.3 PCA 解释限制

报告中必须写明：

```text
PCA 只展示最大线性方差方向上的二维投影。
PCA 中不成簇不能证明模型没有学到有效模式。
PCA 中 signer 不明显也不能证明 embedding 中不存在 signer 信息。
后续如果需要定量验证 signer 信息，需要进行 signer classifier probe。
```

---

## 九、输出目录结构

S3a 所有代码、特征、图像和报告放在项目根目录下：

```text
S3a_pca/
  README.md
  src/
    extract_embeddings.py
    run_pca.py
    plot_pca.py
    utils.py
  embeddings/
    cnn_output_pooled_train.npz
    cnn_output_pooled_val.npz
    cnn_output_pooled_test.npz
    transformer_output_pooled_train.npz
    transformer_output_pooled_val.npz
    transformer_output_pooled_test.npz
    final_embedding_train.npz
    final_embedding_val.npz
    final_embedding_test.npz
  results/
    pca_summary.json
    pca_coordinates.csv
  figures/
    cnn_output_pooled_train_pca_gloss.png
    cnn_output_pooled_train_pca_signer.png
    cnn_output_pooled_val_pca_gloss.png
    cnn_output_pooled_val_pca_signer.png
    cnn_output_pooled_test_pca_gloss.png
    cnn_output_pooled_test_pca_signer.png
    transformer_output_pooled_train_pca_gloss.png
    transformer_output_pooled_train_pca_signer.png
    transformer_output_pooled_val_pca_gloss.png
    transformer_output_pooled_val_pca_signer.png
    transformer_output_pooled_test_pca_gloss.png
    transformer_output_pooled_test_pca_signer.png
    final_embedding_train_pca_gloss.png
    final_embedding_train_pca_signer.png
    final_embedding_val_pca_gloss.png
    final_embedding_val_pca_signer.png
    final_embedding_test_pca_gloss.png
    final_embedding_test_pca_signer.png
    cnn_output_pooled_pca_grid.png
    transformer_output_pooled_pca_grid.png
    final_embedding_pca_grid.png
  reports/
    S3a_pca_report.md
```

任务完成后，还需要同步保存最终报告到：

```text
agent_report/S3a_pca_report.md
```

---

## 十、embedding 文件要求

每个 `.npz` 至少包含：

```text
embedding              # [N, C]
gloss_label            # [N]
gloss_name             # [N]
signer_id              # [N]
sample_id              # [N]
split                  # train / val / test
npz_path               # [N]
```

如果包含 PCA 坐标，也可以额外保存：

```text
pc1                    # [N]
pc2                    # [N]
```

`pca_coordinates.csv` 至少包含：

```text
embedding_type
split
sample_id
signer_id
gloss_name
gloss_label
pc1
pc2
```

---

## 十一、报告要求

报告路径：

```text
S3a_pca/reports/S3a_pca_report.md
agent_report/S3a_pca_report.md
```

报告必须客观记录以下内容。

### 11.1 使用的 S3_base checkpoint

```text
checkpoint path
checkpoint epoch
S3_base metrics path
S3_base 的 train / val / test accuracy
S3_base 的 train / val / test loss
```

checkpoint 中应能读取 epoch。train / val / test accuracy 和 loss 应从 `S3_train/results/S3_base_metrics.json` 读取；如果无法读取，需要记录为 unknown，并说明原因。

### 11.2 数据与 split

```text
train / val / test csv 路径
train / val / test 样本数量
train / val / test signer 数量
train / val / test gloss 数量
signer 交集检查结果
是否复用 S3 split
```

### 11.3 提取的 embedding

对每类 embedding 记录：

```text
embedding 名称
embedding shape
样本数量
是否使用 masked pooling
是否存在跳过样本
```

### 11.4 PCA 统计

对每类 embedding 记录：

```text
PC1 explained variance ratio
PC2 explained variance ratio
PC1 + PC2 explained variance ratio
```

### 11.5 PCA 图像索引

列出所有生成图像路径，包括：

```text
单图路径
grid 图路径
```

### 11.6 客观观察结论

报告中可以写客观观察，例如：

```text
final_embedding 在 train split 中按 gloss 着色是否有明显局部聚集
final_embedding 在 train split 中按 signer 着色是否有明显分离
val/test 中 gloss 结构是否弱于 train
cnn_output 到 transformer_output 再到 final_embedding，gloss 结构是否增强
cnn_output 到 transformer_output 再到 final_embedding，signer 结构是否增强
```

报告中不要写没有数据支撑的主观判断。

### 11.7 后续建议

S3a 报告最后需要给出下一步建议，但必须基于 PCA 观察结果，且要明确 PCA 的局限性。

可以使用以下格式：

```text
如果 PCA 中 signer 结构明显强于 gloss 结构，建议后续进行 S3b：GRL / signer adversarial baseline。
如果 PCA 中 gloss 结构明显强于 signer 结构，建议先保留 S3_base backbone，并进一步做 signer probe 定量验证。
如果 PCA 中 gloss 和 signer 都不明显，建议补充 signer probe、nearest-neighbor retrieval 或 UMAP 作为后续诊断。
```

---

## 十二、验收标准

S3a 完成需要满足：

```text
1. 成功加载 S3_base best checkpoint
2. 没有重新训练或更新模型参数
3. 完整复用 S3 train / val / test split
4. 成功提取 cnn_output_pooled、transformer_output_pooled、final_embedding
5. PCA 只在 train embedding 上 fit，并 transform train / val / test
6. 至少生成 18 张 PCA 单图
7. 至少生成 3 张 PCA grid 图
8. 保存 embedding npz 文件
9. 保存 pca_summary.json 和 pca_coordinates.csv
10. 生成 S3a_pca/reports/S3a_pca_report.md
11. 同步生成 agent_report/S3a_pca_report.md
12. 报告中明确说明 PCA 的解释限制
```

---

## 十三、注意事项

1. S3a 只做 PCA 可视化，不做 signer classifier probe。
2. 不允许重新划分数据。
3. 不允许重新训练模型。
4. 不允许使用 test split 参与 PCA fitting。
5. 不允许把 train / val / test 分别 fit PCA 后直接比较图像。
6. 不允许把 signer_id 作为模型输入。
7. 不允许在报告中把 PCA 不成簇解释为“模型一定学不到”。
8. 不允许在报告中把 PCA 中 signer 不明显解释为“embedding 中没有 signer 信息”。
9. 如果可视化结果不清楚，需要如实记录，并建议后续使用 signer probe 或其他诊断方法。
