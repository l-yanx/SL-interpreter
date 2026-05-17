# S3 Baseline Gloss Classification Report

## 1. 任务目标

- 根据 `task_S3.md` 使用 S2b 归一化数据训练 Small / Base / Large 三组 baseline backbone。
- 实现低质量样本过滤、按 signer 划分数据集、gloss 分类模型训练、评估和可视化。
- 为后续 S3a signer probe 和 SRM 插入选择合适的主 backbone。

## 2. 完成情况

- 已实现 `split.py`：读取 S2b CSV，过滤 low_quality 样本，按 signer 划分 17/2/2 数据集，输出 train/val/test CSV 和 split_summary.json。
- 已实现 `dataset.py`：GlossDataset 类，读取 S2b NPZ，reshape 为 [64, 372] 输入，构建 label mapping。
- 已实现 `models.py`：CNN + Transformer Encoder + Masked Temporal Mean Pooling + Linear Classifier，支持 Small / Base / Large 三个变体，支持返回中间特征（cnn_output、transformer_output、final_embedding）。
- 已实现 `train.py`：完整训练入口，AdamW + CrossEntropyLoss + gradient clip + early stopping + checkpoint。训练结束后自动输出完整评估指标（含 per-class accuracy、top-3/5 accuracy、train-val gap、val-test gap、confusion matrix）。
- 已实现 `evaluate.py`：独立评估入口，输出 accuracy、per-class accuracy、top-3/5 accuracy、confusion matrix。
- 已实现 `visualize.py`：可视化入口，loss/accuracy 曲线、confusion matrix、PCA/UMAP embedding（按 gloss 和 signer 着色）。gloss 着色图展示全部 80 类，不静默丢弃类别。
- 已实现 `evaluate.py`：评估入口，输出 accuracy、per-class accuracy、top-3/5 accuracy、confusion matrix。
- 已实现 `visualize.py`：可视化入口，loss/accuracy 曲线、confusion matrix、PCA/UMAP embedding（按 gloss 和 signer 着色）。
- 已实现 `utils.py`：seed 设置、EarlyStopping、evaluate_model、extract_embeddings。
- 已生成 train/val/test 划分文件（splits/）。
- 已编写 S3_baseline.yaml 配置文件，train.py / evaluate.py / visualize.py 均读取 YAML 作为默认参数，CLI 参数可覆盖。
- 未运行训练（按用户指示）。
- 未生成任何模型 checkpoint、训练日志、metrics、可视化图。

## 3. 文件变更记录

### 新增文件

- `S3_train/configs/S3_baseline.yaml`
  - 功能：S3 训练配置文件，包含 data、split、training、models、output 五部分配置。
  - 解决问题：为所有 S3 训练脚本提供统一参数入口。

- `S3_train/src/split.py`
  - 功能：读取 S2b CSV，过滤 low_quality 样本，按 signer 划分 train/val/test，输出 CSV 和 split_summary.json。
  - 解决问题：补充从 S2b 数据到 S3 划分文件的处理逻辑。

- `S3_train/src/dataset.py`
  - 功能：GlossDataset 类，读取 NPZ 文件，构造 [64, 372] 输入、frame_mask、label。
  - 解决问题：补充 S3 阶段的 dataset 加载逻辑。

- `S3_train/src/models.py`
  - 功能：GlossClassifier 模型（CNN + Transformer + Masked Pooling + Linear），含 Small / Base / Large 三个变体。
  - 解决问题：补充 S3 baseline backbone 的模型定义。

- `S3_train/src/train.py`
  - 功能：完整训练脚本，包含 data loading、training loop、early stopping、checkpointing、logging。
  - 解决问题：补充 S3 阶段的训练入口。

- `S3_train/src/evaluate.py`
  - 功能：评估脚本，计算 accuracy、per-class accuracy、top-k accuracy、confusion matrix。
  - 解决问题：补充 S3 阶段的评估入口。

- `S3_train/src/visualize.py`
  - 功能：可视化脚本，loss/accuracy 曲线、confusion matrix、PCA/UMAP embedding。
  - 解决问题：补充 S3 阶段的可视化入口。

- `S3_train/src/utils.py`
  - 功能：工具函数，set_seed、EarlyStopping、evaluate_model、extract_embeddings。
  - 解决问题：补充训练和评估共用的工具函数。

- `S3_train/README.md`
  - 功能：S3_train 目录的使用说明。
  - 解决问题：补充 S3 模块的使用文档。

- `S3_train/splits/train.csv`
  - 功能：训练集（过滤 low_quality 后按 signer 划分）。
  - 解决问题：为训练提供数据。

- `S3_train/splits/val.csv`
  - 功能：验证集。
  - 解决问题：为验证提供数据。

- `S3_train/splits/test.csv`
  - 功能：测试集。
  - 解决问题：为测试提供数据。

- `S3_train/splits/split_summary.json`
  - 功能：划分统计摘要。
  - 解决问题：记录划分参数和统计数据。

### 修改文件

- `S3_train/src/train.py`
  - 修改内容：训练结束后自动计算 per-class accuracy、top-3/5 accuracy、train-val gap、val-test gap、confusion matrix 并保存到 metrics JSON。main() 改为读取 S3_baseline.yaml 作为默认参数，CLI 参数可覆盖。
  - 解决问题：确保训练脚本产出完整评估指标，满足验收标准。配置文件与实际训练参数保持同步。
  - 影响范围：训练完成后自动输出的 S3_*_metrics.json 内容更完整。

- `S3_train/src/evaluate.py`
  - 修改内容：main() 改为读取 S3_baseline.yaml 获取默认 batch_size、num_workers、seed 等参数。
  - 解决问题：独立评估脚本与训练脚本使用同一配置文件。
  - 影响范围：evaluate 脚本的默认参数来源。

- `S3_train/src/visualize.py`
  - 修改内容：plot_embedding 默认展示全部类别（max_categories=None），不再静默丢弃到 30 类。gloss 着色图标题标注实际类别数。main() 改为读取 S3_baseline.yaml 获取参数默认值。
  - 解决问题：确保 80 类 gloss 的 embedding 可视化不丢失类别信息。配置文件与脚本参数同步。
  - 影响范围：embedding 可视化图的完整性和配置文件读取。

### 删除文件

- 无。

## 4. 项目文件夹内容说明

- `S3_train/`
  - S3 阶段所有产物根目录。
  - 本次新增全部 S3 代码、配置和划分文件。

- `S3_train/configs/`
  - 存放 S3 配置文件。
  - 本次新增 `S3_baseline.yaml`。

- `S3_train/src/`
  - 存放 S3 所有源代码。
  - 本次新增 `split.py`、`dataset.py`、`models.py`、`train.py`、`evaluate.py`、`visualize.py`、`utils.py`。

- `S3_train/splits/`
  - 存放按 signer 划分后的 train/val/test CSV 和 split_summary.json。
  - 本次通过 `split.py` 生成。

- `S3_train/checkpoints/`
  - 存放训练过程中保存的最佳模型 checkpoint。
  - 本次目录已创建，但尚未生成任何 checkpoint。

- `S3_train/logs/`
  - 存放训练日志 CSV。
  - 本次目录已创建，但尚未生成任何日志。

- `S3_train/results/`
  - 存放评估指标 JSON 和 confusion matrix npz。
  - 本次目录已创建，但尚未生成任何结果文件。

- `S3_train/figures/`
  - 存放 loss/accuracy 曲线、confusion matrix、embedding 可视化图。
  - 本次目录已创建，但尚未生成任何图像。

- `S3_train/reports/`
  - 存放 S3 阶段报告（即本文件）。

- `agent_report/`
  - 存放 agent 完成任务后的客观记录。

## 5. 自检与验证

| 检查项 | 是否执行 | 结果 | 说明 |
|---|---|---|---|
| Python 语法检查 | 是 | 通过 | `python -m py_compile` 对所有 .py 文件执行，全部通过 |
| import 检查 | 是 | 通过 | 成功 import 所有模块，GlossDataset 可正确读取数据，模型可正常创建 |
| 数据集加载检查 | 是 | 通过 | train dataset 加载 24088 样本，sample shape 正确 [(64, 372)] |
| 模型参数检查 | 是 | 通过 | S3_small: 480,080 / S3_base: 1,872,080 / S3_large: 8,074,320 参数 |
| 划分完整性检查 | 是 | 通过 | signer 交集为空，val/test 无缺失 gloss，80 gloss 均在 train 中 |
| label mapping 检查 | 是 | 通过 | 80 个 gloss 类别，mapping 正确 |
| 最小运行测试 | 否 | 未执行 | 用户指示暂不训练 |
| 完整训练 | 否 | 未执行 | 用户指示暂不训练 |

## 6. 客观结果记录

- 本次任务仅完成代码实现和数据集划分，未产生实验指标。

### 数据划分统计

| 指标 | 值 |
|---|---|
| S2b 原始样本数 | 31724 |
| low_quality=True 样本数 | 2088 |
| 过滤后可用样本数 | 29636 |
| 过滤后 signer 数量 | 21 |
| 过滤后 gloss 数量 | 80 |
| train signer | 17 |
| val signer | 2 |
| test signer | 2 |
| train 样本数 | 24088 |
| val 样本数 | 2908 |
| test 样本数 | 2640 |
| 实际样本比例 | 24088:2908:2640 (≈8.14:0.98:0.89) |
| signer 交集 | 空（通过） |
| val 缺失 gloss | 无 |
| test 缺失 gloss | 无 |

### 模型参数

| 模型 | 参数数量 |
|---|---|
| S3_small | 480,080 |
| S3_base | 1,872,080 |
| S3_large | 8,074,320 |

## 7. 未完成项

- 未运行训练（用户指示：写完后先不要训练）。
- 未生成任何 checkpoint、日志、metrics、可视化图像。
- 未生成 S3_model_comparison.csv。
- 未验证 GPU 环境下的运行情况。
- 未执行模型对比分析。

## 8. 备注

- 本次未改动数据预处理逻辑，直接使用 S2b 输出数据。
- 本次保留 S2b 原有字段映射（sequence_id → sample_id，participant_id → signer_id，sign → gloss_label，processed_path → npz_path）。
- 本次所有模型使用完全一致的训练配置（学习率、优化器、early stopping 等）。
- 本次划分使用的 seed=42，划分比例 17/2/2。
- 模型 forward 支持 `return_features=True` 返回中间特征，为后续 S3a signer probe 提供使用接口。
- S3 baseline 仅使用 sequence 作为模型输入，不使用 valid_mask、observed_support_mask 等作为模型输入。
- 本次未删除任何已有文件。
- 本次未使用 SRM、GRL、ArcFace、signer adversarial loss 等额外机制。
- 所有脚本通过 `python S3_train/src/<script>.py [args]` 从项目根目录运行。
