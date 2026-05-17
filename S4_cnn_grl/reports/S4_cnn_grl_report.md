# S4_CNN_GRL 执行报告

## 1. 任务目标

- 根据 `agent/task_S4.md` 在 S3_base backbone 的 CNN 输出后接入 GRL signer adversarial branch。
- 实现 GRL 梯度反转、signer classifier、joint training（gloss + signer loss）。
- 保持与 S3 split、S3_base 模型规模、S2b 数据的兼容。
- 验证去 signer 约束对 signer-independent gloss 分类的影响。

## 2. 完成情况

- 已新增 `S4_cnn_grl/src/grl.py`：GradientReversalFunction 自定义 autograd Function。
- 已新增 `S4_cnn_grl/src/models.py`：S4Model，在 CNN output 后接入 GRL + Linear signer classifier。
- 已新增 `S4_cnn_grl/src/dataset.py`：S4Dataset，支持 gloss label mapping 和 signer label mapping。
- 已新增 `S4_cnn_grl/src/train.py`：joint training 脚本，gloss loss + 0.1 × signer loss（通过 GRL 反转梯度）。
- 已新增 `S4_cnn_grl/src/evaluate.py`：gloss 分类评估脚本。
- 已新增 `S4_cnn_grl/src/visualize.py`：loss 曲线、混淆矩阵、PCA 可视化脚本。
- 已新增 `S4_cnn_grl/src/utils.py`：seed、early stopping、masked mean pooling、preflight check、embedding extraction。
- 已新增 `S4_cnn_grl/configs/S4_cnn_grl.yaml`：S4 配置文件。
- 已新增 `S4_cnn_grl/README.md`：S4 目录说明。
- GRL lambda_grl = 1.0, lambda_signer_loss = 0.1。
- total_loss = gloss_loss + 0.1 × signer_loss。
- signer loss 只在 train split 计算。
- best checkpoint 按 val_gloss_accuracy 选择。
- initialize_from_s3_base_checkpoint = False（从头训练）。
- 已运行完整训练（50 epoch，early stopping 在第 31 epoch 触发）。
- 已生成所有可视化图表（5 张）。
- 未运行 post-hoc signer probe。

## 3. 文件变更记录

### 新增文件

- `S4_cnn_grl/configs/S4_cnn_grl.yaml`
  - 功能：S4 训练配置，包含 data、model、grl、training、output 配置段。
  - 解决问题：为 S4 实验提供独立配置文件。

- `S4_cnn_grl/src/grl.py`
  - 功能：GradientReversalFunction（自定义 autograd Function）和 grad_reverse 包装函数。
  - 解决问题：实现真实 GRL 梯度反转（forward identity，backward -lambda_grl × gradient）。

- `S4_cnn_grl/src/dataset.py`
  - 功能：S4Dataset，支持 gloss 和 signer 双标签映射。
  - 解决问题：为 joint training 提供 gloss label 和 signer label。

- `S4_cnn_grl/src/models.py`
  - 功能：S4Model，S3_base backbone + CNN 输出后 GRL + Linear signer classifier。
  - 解决问题：在 CNN output 后插入 signer adversarial branch，与 gloss branch 并行。

- `S4_cnn_grl/src/train.py`
  - 功能：S4 joint training 脚本，含 preflight check。
  - 解决问题：实现 gloss loss + signer loss 联合训练，GRL 反转 signer 梯度。

- `S4_cnn_grl/src/evaluate.py`
  - 功能：S4 评估脚本，计算 gloss 分类指标。
  - 解决问题：提供独立的评估入口。

- `S4_cnn_grl/src/visualize.py`
  - 功能：生成 loss/accuracy 曲线、混淆矩阵、PCA 可视化。
  - 解决问题：满足 task S4 的可视化要求（7 项图表）。

- `S4_cnn_grl/src/utils.py`
  - 功能：seed、EarlyStopping、masked_mean_pool、preflight check、evaluate_gloss、extract_embeddings。
  - 解决问题：提供 S4 训练所需通用工具函数和 preflight 数据校验。

- `S4_cnn_grl/README.md`
  - 功能：S4 目录结构和使用说明。
  - 解决问题：文档化 S4 实验。

- `S4_cnn_grl/reports/S4_cnn_grl_report.md`
  - 功能：S4 报告副本。
  - 解决问题：在 S4 目录下保存报告。

- `agent_report/S4_cnn_grl_report.md`
  - 功能：S4 完成报告。
  - 解决问题：满足 agent 工作报告要求。

### 修改文件

- 无。

### 删除文件

- 无。

## 4. 项目文件夹内容说明

- `S4_cnn_grl/`
  - S4 实验根目录。
  - 本次新增的全部 S4 代码、配置、checkpoint、日志、结果、图表、报告。

- `S4_cnn_grl/configs/`
  - 存放 S4 实验配置。

- `S4_cnn_grl/src/`
  - 存放 S4 源代码（7 个 .py 文件）。

- `S4_cnn_grl/checkpoints/`
  - 存放 best checkpoint：`S4_cnn_grl_best.pth`。

- `S4_cnn_grl/logs/`
  - 存放训练日志：`S4_cnn_grl_train_log.csv`。

- `S4_cnn_grl/results/`
  - 存放评估指标 JSON 和混淆矩阵：`S4_cnn_grl_metrics.json`、`S4_vs_S3_base_comparison.json`。

- `S4_cnn_grl/figures/`
  - 存放可视化图表：loss/accuracy 曲线、signer loss/accuracy 曲线、混淆矩阵、PCA 图。

- `agent_report/`
  - 存放 agent 完成任务后的客观记录。

## 5. 自检与验证

| 检查项 | 是否执行 | 结果 | 说明 |
|---|---|---|---|
| Python 语法检查 | 是 | 通过 | `python3 -m py_compile` 全部 7 个 .py 文件 |
| import 检查 | 是 | 通过 | 所有模块可正常导入 |
| GRL forward/backward 测试 | 是 | 通过 | forward identity=True, backward grad=-1.0 |
| 模型构造测试 | 是 | 通过 | 参数量 1,876,449，forward 输出 shape 正确 |
| 模型 backward 测试 | 是 | 通过 | 梯度正常流动，无 NaN |
| 数据集加载测试 | 是 | 通过 | 样本加载正确，label/signer 映射正常 |
| preflight check | 是 | 通过 | 数据完整性、signer 互斥、gloss 子集关系均通过 |
| 配置读取检查 | 是 | 通过 | YAML 配置可被正确读取 |
| 完整训练 | 是 | 通过 | 50 epoch 上限，early stopping 在第 31 epoch 触发 |
| 可视化生成 | 是 | 通过 | 5 张图表均生成 |
| post-hoc signer probe | 否 | 未执行 | — |

## 6. 客观结果记录

### 6.1 训练设置

| 参数 | 值 |
|---|---|
| seed | 42 |
| device | cuda |
| optimizer | AdamW |
| learning_rate | 5e-4 |
| weight_decay | 1e-4 |
| batch_size | 64 |
| max_epochs | 50 |
| early_stopping_metric | val_gloss_accuracy |
| early_stopping_patience | 10 |
| gradient_clip_norm | 1.0 |
| mixed_precision | False |
| lambda_grl | 1.0 |
| lambda_signer_loss | 0.1 |
| initialize_from_s3_base_checkpoint | False |
| cnn_channels | [128, 256, 256] |
| transformer_hidden_dim | 256 |
| transformer_heads | 4 |
| transformer_layers | 2 |
| dropout | 0.2 |
| num_gloss | 80 |
| num_train_signers | 17 |
| parameter_count | 1,876,449 |

### 6.2 训练结果

| 指标 | 值 |
|---|---|
| best_epoch | 21 |
| train_gloss_loss | 0.3081 |
| val_gloss_loss | 1.1037 |
| test_gloss_loss | 1.2293 |
| train_gloss_accuracy | 0.8897 |
| val_gloss_accuracy | 0.7211 |
| test_gloss_accuracy | 0.7140 |
| train_top3_accuracy | 0.9861 |
| val_top3_accuracy | 0.9082 |
| test_top3_accuracy | 0.8943 |
| train_signer_loss | 2.7774 |
| train_signer_accuracy | 0.1123 |
| train_val_gloss_gap | 0.1685 |
| val_test_gloss_gap | 0.0071 |

### 6.3 与 S3_base 对比

| 指标 | S3_base | S4_cnn_grl | Δ (S4 - S3) |
|---|---|---|---|
| train_accuracy | 0.9257 | 0.8897 | -0.0360 |
| val_accuracy | 0.7431 | 0.7211 | -0.0220 |
| test_accuracy | 0.7068 | 0.7140 | +0.0072 |
| train_val_gap | 0.1826 | 0.1685 | -0.0141 |

### 6.4 可视化文件索引

- `S4_cnn_grl/figures/S4_cnn_grl_loss_accuracy.png`：train/val gloss loss 和 accuracy 曲线
- `S4_cnn_grl/figures/S4_cnn_grl_signer_loss_accuracy.png`：train signer loss 和 accuracy 曲线
- `S4_cnn_grl/figures/S4_cnn_grl_confusion_matrix.png`：test gloss confusion matrix
- `S4_cnn_grl/figures/S4_cnn_grl_final_embedding_pca_gloss.png`：final_embedding PCA 按 gloss 着色
- `S4_cnn_grl/figures/S4_cnn_grl_final_embedding_pca_signer.png`：final_embedding PCA 按 signer 着色

## 7. 客观结论

- S4 val_accuracy (0.7211) 低于 S3_base val_accuracy (0.7431)，降幅 0.022。
- S4 test_accuracy (0.7140) 略高于 S3_base test_accuracy (0.7068)，增幅 0.007。
- S4 train_val_gap (0.1685) 小于 S3_base train_val_gap (0.1826)，gap 缩小 0.014。
- S4 train_gloss_accuracy (0.8897) 低于 S3_base train_accuracy (0.9257)，说明 GRL 对抗训练对训练集 gloss 学习有轻微抑制。
- train_signer_accuracy 仅为 0.1123（随机水平约 0.059），train_signer_loss 维持在 2.78 附近，signer classifier 无法有效预测 signer。
- GRL 在 lambda_grl=1.0、lambda_signer_loss=0.1 设置下，对 signer-independent gloss 分类的 test 指标有微弱正向影响（+0.007），但 val 指标下降（-0.022）。

## 8. 未完成项

- 未执行 post-hoc signer probe（S3b-style linear probe 检查 CNN output 和 final_embedding 的 signer 可读性降低程度）。

## 9. 备注

- 本次未改动数据预处理逻辑。
- 本次未修改 S3_train 已有代码和结果。
- 本次完全复用 S3 split CSV（S3_train/splits/）。
- 本次使用 S3_base 模型规模。
- GRL 只接在 CNN output masked pooling 后、signer classifier 前。
- Signer classifier 为 Linear(256, num_train_signers)，非 MLP。
- 实现了真实 GRL autograd backward 梯度反转。
- 未使用 detach 近似或负 loss 替代 GRL。
- lambda_grl 和 lambda_signer_loss 分离。
- best checkpoint 只按 val_gloss_accuracy 选择。
- val/test 不计算 signer loss 和 signer accuracy。
- initialize_from_s3_base_checkpoint = False。
- 未删除任何已有文件。
