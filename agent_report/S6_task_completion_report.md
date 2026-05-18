# 完成任务报告

## 1. 任务目标

根据 `task_S6.md` 完成 S6 Top-k 过拟合与候选排序诊断任务：
- 加载 S5 best checkpoint，冻结模型
- 在 train/val/test 上计算 Top-1/Top-3/Top-5 accuracy
- 导出逐样本预测表
- Per-gloss Top-k 分析
- Confusion pair 与 Top-5 覆盖分析
- 导出错误样本表
- 生成 8 张可视化图表
- 撰写分析报告
- 不训练、不修改模型

## 2. 完成情况

- 已创建 S6_topk_analysis/ 完整目录结构
- 已实现 evaluate_topk.py：加载 S5 checkpoint，冻结模型，逐样本 Top-k 预测导出
- 已实现 analyze_per_gloss.py：per-gloss Top-k 指标统计
- 已实现 analyze_confusions.py：confusion pair 分析、错误样本导出
- 已实现 visualize_topk.py：8 张图表生成
- 已实现 utils.py：preflight check
- Preflight check 全部通过
- 重计算的 Top-1/Top-3/Top-5 指标与 S5 metrics.json 一致
- 已生成 train/val/test predictions_topk.csv (共 29636 行)
- 已生成 per_gloss_topk_metrics.csv (240 行)
- 已生成 confusion pairs 表 (251 pairs)
- 已生成错误样本表 (554 + 162)
- 已生成 8 张可视化图表
- 已撰写 S6_topk_analysis_report.md
- 已同步报告到 agent_report/

## 3. 文件变更记录

### 新增文件

- `S6_topk_analysis/`
  - README.md: S6 目录说明
  - configs/S6_topk_analysis.yaml: S6 配置文件
  - src/utils.py: preflight check 等工具函数
  - src/evaluate_topk.py: 主评估脚本，加载 S5 checkpoint，逐样本 Top-k 预测导出
  - src/analyze_per_gloss.py: per-gloss Top-k 分析
  - src/analyze_confusions.py: confusion pair 分析与错误样本导出
  - src/visualize_topk.py: 8 张可视化图表生成
  - predictions/: train/val/test_predictions_topk.csv
  - results/: 10 个结果文件 (json/csv)
  - figures/: 8 张 PNG 图表
  - reports/S6_topk_analysis_report.md: 完整分析报告

- `agent_report/S6_topk_analysis_report.md`
  - 功能: 同步保存的最终报告

### 修改文件

- 无。

### 删除文件

- 无。

## 4. 项目文件夹内容说明

- `S6_topk_analysis/`: 本次新增，包含 S6 全部代码、配置、预测结果、分析结果、图表和报告
- `agent_report/`: 存放 agent 完成任务后的客观记录，本次新增 S6 报告

## 5. 自检与验证

| 检查项 | 是否执行 | 结果 | 说明 |
|---|---|---|---|
| Python 语法检查 | 是 | 通过 | `python3 -m py_compile` 全部通过 |
| import 检查 | 是 | 通过 | 运行时无 import 错误 |
| preflight check | 是 | 通过 | 15 项检查全部通过 |
| S5 指标交叉验证 | 是 | 通过 | S6 重算指标与 S5 metrics.json 完全一致 |
| 逐样本预测导出 | 是 | 通过 | train 24088, val 2908, test 2640 |
| Per-gloss 分析 | 是 | 通过 | 240 行 (80 gloss × 3 splits) |
| Confusion pair 分析 | 是 | 通过 | 251 pairs, top 20 导出 |
| 错误样本导出 | 是 | 通过 | top1_wrong_top5_correct: 554, top5_wrong: 162 |
| 可视化生成 | 是 | 通过 | 8 张图表全部生成 |
| 报告撰写 | 是 | 通过 | 含全部必需章节 |
| 报告同步 | 是 | 通过 | agent_report/S6_topk_analysis_report.md |
| 模型未修改 | 是 | 通过 | 全程 eval + frozen，无训练操作 |

## 6. 客观结果记录

核心指标:

| Split | Top-1 | Top-3 | Top-5 | Top5-Top1 |
|-------|-------|-------|-------|-----------|
| train | 0.8766 | 0.9817 | 0.9908 | 0.1142 |
| val   | 0.7421 | 0.9233 | 0.9553 | 0.2132 |
| test  | 0.7288 | 0.9042 | 0.9386 | 0.2098 |

Gap:

| Metric | Train-Val Gap | Val-Test Gap |
|--------|--------------|-------------|
| Top-1  | 0.1345       | 0.0133      |
| Top-3  | 0.0584       | 0.0191      |
| Top-5  | 0.0355       | 0.0167      |

Test 上: 554/716 = 77.4% 的 Top-1 错误在 Top-5 中已覆盖正确类。

输出文件路径:
- 预测表: `S6_topk_analysis/predictions/`
- 结果表: `S6_topk_analysis/results/`
- 图表: `S6_topk_analysis/figures/`
- 报告: `S6_topk_analysis/reports/S6_topk_analysis_report.md`

## 7. 未完成项

- 无。

## 8. 备注

- 本次仅使用 S5_channel_attn_grl best checkpoint，未训练任何模型
- 使用 SL_interuption conda 环境运行 (torch 2.11.0, CPU 模式)
- S5 checkpoint 的 label_to_idx/signer_to_idx 从 checkpoint 中直接读取
- S5Dataset 使用 CSV 中的 processed_path 作为权威 npz 路径
- rank_of_true_gloss 基于全部 80 类 logits 排序，1-based
- 未删除任何已有文件
- 未修改 S3/S4/S5 任何产物
