# task_S3b.md

## 任务名称

S3b：基于 S3_base checkpoint 的 signer classifier probe 诊断

## 任务背景

S3a 已经完成 S3_base 的 embedding PCA 可视化诊断。PCA 结果显示，在前两个主成分空间中，S3_base 的 Transformer / Final Embedding 更明显地表现为 gloss 结构，而不是 signer 结构。

但是 PCA 只能观察最大线性方差方向，不能证明 embedding 中不存在 signer 信息。Signer 信息可能存在于低方差维度，或者以高维线性/非线性组合方式存在。

因此 S3b 的目标是：

```text
冻结 S3_base backbone，
在不同层 embedding 上训练轻量 signer classifier，
定量评估各层特征中 signer 信息的可读出程度。
```

S3b 是诊断任务，不修改原 S3_base backbone，不引入 SRM / GRL，不进行 gloss 分类训练。

---

## 一、核心问题

S3b 需要回答：

```text
S3_base 的不同层 embedding 中是否残留 signer 可判别信息？
如果存在，signer 信息主要出现在哪一层？
```

S3b 的结果只能说明 signer identity 是否能从 embedding 中被 probe 读出，不能直接证明 S3_base 在 gloss 分类时一定依赖 signer 信息。最终解释必须同时参考 S3/S3a 结果、probe baseline、probe accuracy 和数据分布。

具体关注三层：

```text
1. cnn_output_pooled
2. transformer_output_pooled
3. final_embedding
```

如果 signer classifier 在某层 accuracy 明显高于随机水平，说明该层 embedding 中存在可读出的 signer 信息。

当前 signer 数量约为 21 个，随机分类准确率约为：

```text
1 / 21 ≈ 4.76%
```

但由于 train / val / test signer 互不重叠，S3b 的 signer probe 不能直接使用 S3 的 signer-independent val/test 作为同一 signer 分类任务的验证集。必须重新构造 probe 专用的 signer classification split。

---

## 二、重要原则

S3b 是 probe 诊断，不是重新训练 backbone。

必须执行：

```python
backbone.eval()
for p in backbone.parameters():
    p.requires_grad = False
```

S3b 允许训练的只有新增的 signer classifier probe。

禁止：

```text
更新 S3_base backbone 参数
重新训练 gloss classifier
加入 GRL
加入 SRM
加入 ArcFace
加入 contrastive loss
使用 signer_id 作为 backbone 输入
改动 S3_train/ 中已有训练结果
```

---

## 三、输入依赖

### 3.1 使用 S3 产物

S3b 必须复用 S3 阶段的模型和数据文件：

```text
S3_train/checkpoints/S3_base_best.pth
S3_train/configs/S3_baseline.yaml
S3_train/src/models.py
S3_train/src/dataset.py
S3_train/src/utils.py
S3_train/splits/train.csv
S3_train/splits/val.csv
S3_train/splits/test.csv
```

如果实际路径不同，需要在报告中记录实际使用路径。

### 3.2 优先复用 S3a embedding

如果 S3a 已经生成以下 embedding 文件，S3b 应优先直接读取：

```text
S3a_pca/embeddings/cnn_output_pooled_train.npz
S3a_pca/embeddings/cnn_output_pooled_val.npz
S3a_pca/embeddings/cnn_output_pooled_test.npz
S3a_pca/embeddings/transformer_output_pooled_train.npz
S3a_pca/embeddings/transformer_output_pooled_val.npz
S3a_pca/embeddings/transformer_output_pooled_test.npz
S3a_pca/embeddings/final_embedding_train.npz
S3a_pca/embeddings/final_embedding_val.npz
S3a_pca/embeddings/final_embedding_test.npz
```

这些 `.npz` 至少应包含：

```text
embedding
signer_id
gloss_name
gloss_label
sample_id
split
```

`npz_path` 是可选字段。当前 S3a embedding 文件可能不包含 `npz_path`；如果 S3b 需要原始 `.npz` 路径，应通过 `sample_id` 和对应的 S3 split CSV 回连 `processed_path`，并在报告中记录回连方式。如果无法回连且任务不需要原始路径，可以继续使用 embedding 文件完成 probe，但必须在报告中说明 `npz_path` 缺失。

如果 S3a embedding 文件不存在，或缺少 `embedding / signer_id / gloss_name / gloss_label / sample_id / split` 任一必需字段，S3b 需要重新加载 S3_base checkpoint，冻结模型，并重新提取 embedding。重新提取时必须使用与 S3a 相同的 feature extraction 逻辑。

---

## 四、Probe 数据构造

### 4.1 为什么不能直接用 S3 的 val/test

S3 的 train / val / test 是 signer-independent split：

```text
train_signers ∩ val_signers = ∅
train_signers ∩ test_signers = ∅
val_signers ∩ test_signers = ∅
```

如果用 S3_train 训练 signer classifier，再用 S3_val/S3_test 验证，val/test 中的 signer 类别根本没有出现在训练 signer label space 中，无法评估同一 signer 分类任务。

因此 S3b 需要构造 **probe 专用 split**。

### 4.2 Probe split 来源

S3b 使用 S3 已经参与分析的全部可用样本：

```text
S3_train/splits/train.csv
S3_train/splits/val.csv
S3_train/splits/test.csv
```

将三者合并后，形成 probe 全量数据。

注意：这里合并只用于 signer probe 诊断，不用于重新训练 gloss backbone。

### 4.3 Probe split 方式

对每个 signer 内部，按样本随机划分：

```text
probe_train : probe_val : probe_test = 8 : 1 : 1
```

随机种子固定：

```text
seed = 42
```

要求：

```text
每个 signer 都必须在 probe_train / probe_val / probe_test 中出现
同一个样本只能属于一个 probe split
probe split 不改变 embedding 内容，只改变 probe classifier 的训练/验证/测试划分
```

为了避免 signer probe 结果被 gloss 分布差异误读，构造 split 后需要统计并在报告中记录：

```text
每个 signer 在 probe_train / probe_val / probe_test 中的样本数
每个 signer 在 probe_train / probe_val / probe_test 中覆盖的 gloss 数量
每个 probe split 的整体 gloss 分布
```

该统计不作为硬性重划分约束，但必须用于解释 probe 结果。

如果某个 signer 样本过少，无法 8:1:1 划分，需要记录并采用以下兜底策略：

```text
样本数 >= 10：正常 8:1:1
样本数 3~9：至少保证 train/val/test 各 1 个，其余放入 train
样本数 < 3：该 signer 从 probe 任务中剔除，并在报告中记录
```

正常情况下不应出现样本数 < 3 的 signer。

### 4.4 Signer label mapping

Probe 的 signer label mapping 只能基于 probe_train 中出现的 signer 构建：

```text
signer_to_idx
idx_to_signer
num_signers
```

由于要求每个 signer 都在 probe_train 出现，probe_val / probe_test 不应出现未知 signer。如果出现未知 signer，需要报错并停止。

---

## 五、Probe 模型

### 5.1 输入

每个 probe classifier 的输入是固定 embedding：

```text
embedding: [N, C]
```

不同 embedding 的 C 可能不同：

```text
cnn_output_pooled: C = 256
transformer_output_pooled: C = 256
final_embedding: C = 256
```

实际维度以 `.npz` 文件或模型输出为准，不允许硬编码。

### 5.2 Classifier 结构

为了避免 probe 过强导致过度解读，S3b 至少训练两个 probe：

#### Probe A：Linear Probe

```text
Input C
  ↓
Linear(C, num_signers)
```

#### Probe B：MLP Probe

```text
Input C
  ↓
Linear(C, hidden_dim)
  ↓
GELU
  ↓
Dropout(0.2)
  ↓
Linear(hidden_dim, num_signers)
```

MLP hidden_dim 固定：

```text
hidden_dim = min(256, 2 * C)
```

S3b 的主要结论优先基于 Linear Probe。MLP Probe 作为补充，用于观察 signer 信息是否需要非线性读取。

---

## 六、训练设置

每个 embedding type 分别训练 signer classifier。

需要训练的组合：

```text
3 embedding types × 2 probe types = 6 个 probe 模型
```

统一训练设置：

```text
seed = 42
optimizer = AdamW
learning_rate = 1e-3
weight_decay = 1e-4
batch_size = 256
max_epochs = 100
early_stopping = True
early_stopping_metric = probe_val_accuracy
early_stopping_mode = max
early_stopping_patience = 15
scheduler = None
loss = CrossEntropyLoss
class_weight = None
gradient_clip_norm = 1.0
mixed_precision = False
```

如果显存不足，batch_size 可降为 128；实际 batch size 必须记录在报告中。

注意：由于 embedding 已经提前提取，probe 训练应非常快，不需要加载原始 `.npz` 序列。

---

## 七、评估指标

每个 probe 至少记录：

```text
probe_train loss
probe_val loss
probe_test loss
probe_train accuracy
probe_val accuracy
probe_test accuracy
best epoch
parameter count
random baseline accuracy = 1 / num_signers
majority baseline accuracy
normalized accuracy = probe_test_acc / random_baseline_acc
confusion matrix
per-signer accuracy
```

其中：

```text
random baseline accuracy = 1 / num_signers
majority baseline accuracy = probe_test 中最大 signer 类别占比
```

如果 probe_test_acc 明显高于 random baseline 和 majority baseline，说明该 embedding 中存在可读出的 signer 信息。

---

## 八、结果解释标准

S3b 只负责诊断，不直接给出“必须加 SRM”的结论。

可以按照以下标准解释：

### 8.1 signer 信息弱

```text
Linear Probe test acc 接近 random baseline / majority baseline
MLP Probe test acc 也不明显高
```

说明该层 embedding 中 signer 信息较弱。此时 SRM / GRL 的优先级降低。

### 8.2 signer 信息线性可读

```text
Linear Probe test acc 明显高于 random baseline 和 majority baseline
```

说明该层 embedding 中存在明显 signer 可判别信息，且线性可分。

### 8.3 signer 信息非线性可读

```text
Linear Probe test acc 不高
MLP Probe test acc 明显更高
```

说明 signer 信息可能不是线性结构，但仍可被非线性分类器读取。

### 8.4 插入位置参考

如果：

```text
cnn_output_pooled signer probe acc 高
transformer_output_pooled / final_embedding acc 低
```

说明 signer 信息主要存在于 CNN 局部特征阶段，Transformer 后被弱化。后续如果做 SRM，可优先考虑：

```text
1D-CNN 后，Transformer 前
```

如果：

```text
final_embedding signer probe acc 仍然高
```

说明最终分类 embedding 中仍含 signer 信息。后续可优先尝试：

```text
final_embedding → GRL → signer classifier
```

如果所有层 signer probe acc 都低，则说明 train-val gap 可能不是由 signer 可读信息主导，需要转向 hard pairs、gloss intra-class variance、检测质量、数据增强等方向。

---

## 九、输出目录结构

S3b 所有代码、split、日志、模型、结果、图像和报告放在项目根目录：

```text
S3b_signer_probe/
  README.md
  src/
    build_probe_split.py
    train_probe.py
    evaluate_probe.py
    plot_probe_results.py
    utils.py
  splits/
    probe_split_summary.json
    probe_train.csv
    probe_val.csv
    probe_test.csv
  checkpoints/
    cnn_output_pooled_linear_probe_best.pth
    cnn_output_pooled_mlp_probe_best.pth
    transformer_output_pooled_linear_probe_best.pth
    transformer_output_pooled_mlp_probe_best.pth
    final_embedding_linear_probe_best.pth
    final_embedding_mlp_probe_best.pth
  logs/
    cnn_output_pooled_linear_probe_log.csv
    cnn_output_pooled_mlp_probe_log.csv
    transformer_output_pooled_linear_probe_log.csv
    transformer_output_pooled_mlp_probe_log.csv
    final_embedding_linear_probe_log.csv
    final_embedding_mlp_probe_log.csv
  results/
    cnn_output_pooled_linear_probe_metrics.json
    cnn_output_pooled_mlp_probe_metrics.json
    transformer_output_pooled_linear_probe_metrics.json
    transformer_output_pooled_mlp_probe_metrics.json
    final_embedding_linear_probe_metrics.json
    final_embedding_mlp_probe_metrics.json
    signer_probe_comparison.csv
  figures/
    cnn_output_pooled_linear_probe_confusion_matrix.png
    cnn_output_pooled_mlp_probe_confusion_matrix.png
    transformer_output_pooled_linear_probe_confusion_matrix.png
    transformer_output_pooled_mlp_probe_confusion_matrix.png
    final_embedding_linear_probe_confusion_matrix.png
    final_embedding_mlp_probe_confusion_matrix.png
    signer_probe_accuracy_comparison.png
  reports/
    S3b_signer_probe_report.md
```

任务完成后，还需要同步保存最终报告到：

```text
agent_report/S3b_signer_probe_report.md
```

---

## 十、报告要求

报告必须客观记录以下内容。

### 10.1 使用的数据和 embedding

```text
是否复用 S3a embedding
embedding 文件路径
embedding 文件是否包含 npz_path
如果不包含 npz_path，是否通过 S3 split CSV 回连 processed_path，或说明未使用 npz_path
每类 embedding shape
每类 embedding 样本数
signer 数量
样本总数
```

### 10.2 Probe split

```text
seed
probe_train / probe_val / probe_test 样本数
probe_train / probe_val / probe_test signer 数量
每个 signer 在三个 split 中的样本数
每个 signer 在三个 split 中的 gloss 覆盖数
probe_train / probe_val / probe_test 的整体 gloss 分布
是否有 signer 被剔除
random baseline accuracy
majority baseline accuracy
```

### 10.3 Probe 模型与训练设置

```text
probe type: linear / mlp
input_dim
hidden_dim
num_signers
optimizer
learning rate
weight decay
batch size
max epochs
early stopping 设置
loss function
class weight 是否使用
设备
```

### 10.4 结果对比

用表格记录 6 个 probe 的结果：

```text
embedding_type
probe_type
train acc
val acc
test acc
train loss
val loss
test loss
best epoch
parameter count
random baseline
majority baseline
normalized test acc
checkpoint path
```

### 10.5 可视化文件索引

列出：

```text
每个 probe 的 confusion matrix 图像路径
signer_probe_accuracy_comparison.png
```

### 10.6 客观结论

报告中可以写：

```text
哪个 embedding 的 signer probe test accuracy 最高
Linear Probe 和 MLP Probe 是否存在明显差异
signer 信息是否在 CNN 层、Transformer 层或 final embedding 中更明显
是否存在从 CNN 到 Transformer 后 signer 信息降低的趋势
```

不要写没有数据支撑的主观判断。

### 10.7 后续建议

报告最后基于结果给出下一步建议：

```text
如果 final_embedding signer probe acc 明显高，建议 S3c 先做 final_embedding GRL baseline。
如果 cnn_output_pooled signer probe acc 高但 final_embedding 低，建议 SRM/GRL 优先插在 CNN 后、Transformer 前。
如果所有 probe acc 都接近 baseline，建议暂缓 SRM，转向 hard pairs / gloss variance / 数据质量分析。
```

---

## 十一、验收标准

S3b 完成需要满足：

```text
1. 没有更新 S3_base backbone 参数
2. 优先复用 S3a embedding，或重新提取并记录原因
3. 正确构造 probe_train / probe_val / probe_test
4. 每个 signer 在 probe_train 中都有样本
5. 训练完成 3 embedding types × 2 probe types = 6 个 signer classifier
6. 每个 probe 都有 checkpoint、log、metrics、confusion matrix
7. 生成 signer_probe_comparison.csv
8. 生成 signer_probe_accuracy_comparison.png
9. 生成 S3b_signer_probe/reports/S3b_signer_probe_report.md
10. 同步生成 agent_report/S3b_signer_probe_report.md
11. 报告中明确说明 probe 任务和原 S3 signer-independent gloss 任务的区别
12. 报告中记录每个 signer 在 probe split 中的 gloss 覆盖情况
13. 报告中明确说明 signer probe accuracy 的解释边界
14. 报告中明确给出后续是否需要 GRL / SRM 的诊断建议
```

---

## 十二、注意事项

1. S3b 是 signer classifier probe，不是 gloss classification。
2. S3b 的 probe split 是 signer 分类诊断 split，不等同于 S3 的 signer-independent split。
3. 不允许用 S3 val/test 作为未知 signer 分类验证集。
4. 不允许训练或微调 S3_base backbone。
5. 不允许加入 GRL；GRL 是后续 S3c/S4 的正式去 signer 实验。
6. 不允许把 signer probe 的高准确率直接解释为模型一定依赖 signer 做 gloss 分类；只能说明 embedding 中 signer 信息可读出。
7. 不允许把 signer probe 的低准确率解释为完全没有 signer 影响；只能说明该 probe 难以读出 signer 信息。
8. 结论必须同时参考 random baseline、majority baseline 和 probe_test accuracy。
