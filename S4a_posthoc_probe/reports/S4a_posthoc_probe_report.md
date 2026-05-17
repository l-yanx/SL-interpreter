# S4a Post-hoc Signer Linear Probe 报告

## 1. 任务目标

- 根据 `agent/task_S4a.md`，对 S4_CNN_GRL best checkpoint 进行 post-hoc signer linear probe。
- 定量验证 GRL 是否降低了 cnn_output_pooled 和 final_embedding 中的 signer 可读性。
- 与 S3b 的 linear probe baseline（cnn: 0.8212, final: 0.5052）按同口径对比。

## 2. 完成情况

- 已新增 S4a_posthoc_probe 全部代码（5 个源文件）。
- 已成功加载 S4_CNN_GRL best checkpoint（epoch 21），模型全程冻结。
- 已按 S3b probe split（21 signer）提取 cnn_output_pooled 和 final_embedding，保存 6 个 npz。
- 已训练 2 个 linear signer probe，超参与 S3b 一致。
- 已生成 2 张 confusion matrix 和 1 张 S4a vs S3b 对比图。
- 已保存 2 个 probe checkpoint、2 个训练 log CSV、4 个结果文件。
- S4 checkpoint signer head 验证通过（=17），probe signer count 验证通过（=21）。
- 所有验收标准 1-12 已满足。

## 3. 文件变更记录

### 新增文件

- `S4a_posthoc_probe/src/utils.py`
  - 功能：路径定义、LinearProbe 模型、set_seed、masked_mean_pool、evaluate_probe。
  - 解决问题：提供 S4a 共享工具函数。

- `S4a_posthoc_probe/src/extract_s4_embeddings.py`
  - 功能：加载冻结 S4 模型，提取 cnn_output_pooled 和 final_embedding，按 S3b probe split 保存为 6 个 npz。
  - 解决问题：为后验 probe 提供预提取的 embedding 数据。含 signer count 硬检查（模型 head=17、probe=21）。

- `S4a_posthoc_probe/src/train_linear_probe.py`
  - 功能：加载 embedding npz，训练 2 个 linear signer probe，评估并保存 checkpoint/log/metrics。
  - 解决问题：实现与 S3b 同口径的 linear signer probe 训练和评估。

- `S4a_posthoc_probe/src/evaluate_probe.py`
  - 功能：独立评估已训练 probe checkpoint 的脚本。
  - 解决问题：提供 probe 评估独立入口。

- `S4a_posthoc_probe/src/plot_probe_results.py`
  - 功能：生成 cnn/final probe 混淆矩阵和 S4a vs S3b 对比柱状图。
  - 解决问题：满足 task S4a 的可视化要求。

- `S4a_posthoc_probe/README.md`
  - 功能：S4a 使用说明。
  - 解决问题：文档化 S4a 实验。

- `S4a_posthoc_probe/embeddings/`（6 个 npz 文件）
- `S4a_posthoc_probe/checkpoints/`（2 个 .pth 文件）
- `S4a_posthoc_probe/logs/`（2 个 CSV 文件）
- `S4a_posthoc_probe/results/`（4 个结果文件）
- `S4a_posthoc_probe/figures/`（3 张图表）

### 修改文件

- 无。

### 删除文件

- 无。

## 4. 项目文件夹内容说明

- `S4a_posthoc_probe/src/`
  - 存放 5 个源文件：utils.py, extract_s4_embeddings.py, train_linear_probe.py, evaluate_probe.py, plot_probe_results.py。

- `S4a_posthoc_probe/embeddings/`
  - 存放 6 个预提取 embedding npz：cnn_output_pooled 和 final_embedding 各 3 个 probe split。

- `S4a_posthoc_probe/checkpoints/`
  - 存放 2 个 linear probe best checkpoint。

- `S4a_posthoc_probe/logs/`
  - 存放 2 个 probe 训练日志 CSV。

- `S4a_posthoc_probe/results/`
  - 存放 probe metrics JSON（2 个）、对比 JSON、对比 CSV。

- `S4a_posthoc_probe/figures/`
  - 存放 3 张可视化图表。

## 5. 自检与验证

| 检查项 | 是否执行 | 结果 | 说明 |
|---|---|---|---|
| Python 语法检查 | 是 | 通过 | `python3 -m py_compile` 全部 5 个 .py 文件 |
| import 检查 | 是 | 通过 | 所有模块可正常导入 |
| S4 checkpoint 加载 | 是 | 通过 | epoch=21, num_signers head=17 (验证通过) |
| probe split 存在性 | 是 | 通过 | S3b 3 个 CSV + summary JSON 均存在 |
| signer_to_idx 检查 | 是 | 通过 | probe signer count=21 (硬检查通过) |
| 模型 signer head 验证 | 是 | 通过 | num_signers=17，硬检查通过 |
| embedding 提取 | 是 | 通过 | 6 个 npz，总计 29636 样本 |
| probe 训练 | 是 | 通过 | 2 个 linear probe 均完成训练 |
| 可视化生成 | 是 | 通过 | 3 张图表均生成 |

## 6. 客观结果记录

### 6.1 使用的 S4 checkpoint

| 字段 | 值 |
|---|---|
| checkpoint path | `S4_cnn_grl/checkpoints/S4_cnn_grl_best.pth` |
| epoch | 21 |
| best_val_gloss_accuracy | 0.7211 |
| num_gloss | 80 |
| num_signers (model head) | 17 |
| cnn_channels | [128, 256, 256] |
| S4 train gloss acc | 0.8897 |
| S4 val gloss acc | 0.7211 |
| S4 test gloss acc | 0.7140 |

### 6.2 使用的 probe split

| 字段 | 值 |
|---|---|
| 复用 S3b probe split | 是 |
| probe_train path | `S3b_signer_probe/splits/probe_train.csv` |
| probe_val path | `S3b_signer_probe/splits/probe_val.csv` |
| probe_test path | `S3b_signer_probe/splits/probe_test.csv` |
| probe_train 样本数 | 23730 |
| probe_val 样本数 | 2953 |
| probe_test 样本数 | 2953 |
| probe 总样本数 | 29636 |
| num_signers (probe) | 21 |
| random baseline | 0.0476 |
| majority baseline | 0.0532 |

### 6.3 embedding 提取

| embedding | 维度 | probe_train | probe_val | probe_test | 总计 |
|---|---|---|---|---|---|
| cnn_output_pooled | 256 | 23730 | 2953 | 2953 | 29636 |
| final_embedding | 256 | 23730 | 2953 | 2953 | 29636 |

- 均使用 S4 模型相同的 frame mask masked temporal mean pooling。
- 无跳过样本。

### 6.4 probe 训练设置

| 参数 | 值 |
|---|---|
| probe type | linear |
| optimizer | AdamW |
| learning rate | 1e-3 |
| weight decay | 1e-4 |
| batch size | 256 |
| max epochs | 100 |
| early stopping patience | 15 |
| loss | CrossEntropyLoss |
| class weight | None |
| gradient clip norm | 1.0 |
| device | cuda |

### 6.5 probe 结果

| 指标 | cnn_output_pooled | final_embedding |
|---|---|---|
| train acc | 0.7767 | 0.4593 |
| val acc | 0.7541 | 0.4169 |
| test acc | **0.7443** | **0.3661** |
| train loss | 1.0961 | 2.2690 |
| val loss | 1.1417 | 2.2802 |
| test loss | 1.2151 | 2.3094 |
| best epoch | 100 | 98 |
| param count | 5376 + 21 = 5397 | 5376 + 21 = 5397 |
| random baseline | 0.0476 | 0.0476 |
| majority baseline | 0.0532 | 0.0532 |
| normalized test acc | 15.63 | 7.69 |
| S3b baseline test acc | 0.8212 | 0.5052 |
| delta vs S3b | **-0.0769** | **-0.1391** |

### 6.6 与 S3b 对比结论

```
S4 cnn_output_pooled linear probe test acc = 0.7443
  S3b baseline                           = 0.8212
  delta                                  = -0.0769
  → S4 CNN 层 signer 线性可读性明显低于 S3_base

S4 final_embedding linear probe test acc = 0.3661
  S3b baseline                           = 0.5052
  delta                                  = -0.1391
  → S4 final embedding 中 signer 线性可读性明显低于 S3_base
```

- CNN 层 signer 可读性下降 7.7 个百分点（相对下降 9.4%）。
- Final embedding 中 signer 可读性下降 13.9 个百分点（相对下降 27.5%）。
- Signer 可读性降低在 CNN 层和 final embedding 层均已发生，final embedding 下降幅度更大。

### 6.7 解释边界

- Post-hoc probe test acc 0.7443（cnn）和 0.3661（final）说明 embedding 中仍存在可读出的 signer 信息，但已明显低于 S3_base。
- Probe 结果不能单独证明 S4 test gloss accuracy 微升（+0.007）是由 signer 信息降低导致的因果关系。
- 需结合 S4 的 val accuracy 下降（-0.022）、train-val gap 缩小（-0.014）以及 PCA 可视化共同解释。

## 7. 未完成项

- 无。

## 8. 备注

- S4a 使用 S3b probe split（21 signer），而非 S4 checkpoint 的 17 signer label space。
- S4 模型在提取阶段全程冻结（eval mode, requires_grad=False）。
- 仅训练 linear probe，未训练 MLP。
- Probe 超参数与 S3b 完全一致。
- extract_s4_embeddings.py 含硬检查：S4 model signer head=17、probe signers=21，不符合则 raise RuntimeError。
- 未修改 S4 checkpoint。
- 未删除任何已有文件。
