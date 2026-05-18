# 完成任务报告

## 1. 任务目标

根据 `task_S7.md` 完成 S7 Hard Pair 与 Ranking 诊断任务：
- 读取 S6 Top-k predictions 和 confusion pairs
- 加载 S5 checkpoint，提取 final_embedding
- Rank 分布分析 (rank=1/2/3/4/5/>5)
- Hard pair 定义与统计 (多来源合并去重)
- 单向/双向混淆分析
- Class center 距离计算与 nearest neighbor 分析
- Hard pair center distance 分析
- 错误样本到类中心的 margin 分析
- Hard pair split 对比 (train/val/test)
- 错误集中度分析
- Top 10 hard pair 样本导出
- 8 张可视化图表生成
- 撰写分析报告
- 不训练、不修改模型

## 2. 完成情况

- 已创建 S7_hard_pair_analysis/ 完整目录结构
- 已实现 extract_embeddings.py：提取 final_embedding，S6 sample_id 严格对齐
- 已实现 analyze_rank_distribution.py：rank bucket 统计
- 已实现 analyze_hard_pairs.py：hard pair 多来源合并、双向分析、split 对比、错误集中度
- 已实现 analyze_embedding_distance.py：class center、距离矩阵、hard pair center distance、error margin、top10 样本导出
- 已实现 visualize_hard_pairs.py：8 张图表
- 已实现 utils.py：preflight check (17 项)
- Preflight check 全部通过
- Embedding 提取顺序与 S6 predictions 严格对齐 (assert 通过)
- 58 个 hard pairs 已识别，51 个 unordered pairs (7 双向)
- 716 个 test Top-1 错误样本的 margin 数据已导出
- 8 张可视化图表已生成
- 已撰写 S7_hard_pair_analysis_report.md
- 已同步报告到 agent_report/

## 3. 文件变更记录

### 新增文件

- `S7_hard_pair_analysis/`
  - README.md: S7 目录说明
  - configs/S7_hard_pair_analysis.yaml: S7 配置文件
  - src/utils.py: preflight check (17 项)
  - src/extract_embeddings.py: final_embedding 提取
  - src/analyze_rank_distribution.py: rank bucket 分析
  - src/analyze_hard_pairs.py: hard pair 定义、双向分析、split 对比、错误集中度
  - src/analyze_embedding_distance.py: 类中心、距离矩阵、error margin、logits
  - src/visualize_hard_pairs.py: 8 张可视化图表
  - embeddings/: 3 个 npz (train/val/test)
  - results/: 12 个结果文件
  - figures/: 8 张 PNG 图表
  - reports/S7_hard_pair_analysis_report.md: 完整分析报告

- `agent_report/S7_hard_pair_analysis_report.md`
  - 功能: 同步保存的最终报告

### 修改文件

- 无。

### 删除文件

- 无。

## 4. 项目文件夹内容说明

- `S7_hard_pair_analysis/`: 本次新增，包含 S7 全部代码、embedding、分析结果、图表和报告
- `agent_report/`: 本次新增 S7 报告和任务完成报告

## 5. 自检与验证

| 检查项 | 是否执行 | 结果 | 说明 |
|---|---|---|---|
| Python 语法检查 | 是 | 通过 | 5 个源文件全部通过 |
| import 检查 | 是 | 通过 | 运行时无 import 错误 |
| preflight check | 是 | 通过 | 17 项检查全部通过 |
| S6 predictions 读取 | 是 | 通过 | 3 个 CSV 文件全部加载 |
| S5 checkpoint 加载 | 是 | 通过 | 模型 frozen, eval 模式 |
| Embedding 顺序对齐 | 是 | 通过 | 3 个 split 的 assert 均通过 |
| Top-5 JSON 合法性 | 是 | 通过 | top5_pred_glosses/probs 均为合法 JSON |
| top5_correct 一致性 | 是 | 通过 | top5_correct=1 时 gloss 在 Top-5 中 |
| 可视化生成 | 是 | 通过 | 8 张图表全部生成 |
| 报告撰写 | 是 | 通过 | 含全部必需章节 |
| 报告同步 | 是 | 通过 | agent_report/S7_hard_pair_analysis_report.md |
| 模型未修改 | 是 | 通过 | 全程 eval + frozen |

## 6. 客观结果记录

核心发现:

Rank 分布 (test):
- rank=1: 1924 (72.9%), rank=2: 355 (13.4%), rank=3: 108 (4.1%), rank=4: 59 (2.2%), rank=5: 32 (1.2%), rank>5: 162 (6.1%)
- Top-1 错但 Top-5 对样本中: rank=2 占 64.1%

Hard pairs:
- 58 个 hard pairs, 51 个 unordered, 7 个双向
- 主要双向: awake↔wake, pen↔pencil, hear↔listen, lips↔mouth, glasswindow↔tooth
- 主要单向: mouse→shhh, goose→duck, kiss→kitty, listen→owl

Embedding margin (test Top-1 错误, N=716):
- margin > 0 (embedding 更靠近错误类): 600 (83.8%)
- margin < 0 (embedding 更靠近真实类但分类头错误): 116 (16.2%)
- logit_margin_pred_minus_true mean: 3.6005, median: 2.6447

错误集中度: Top 5 glosses 占 19.4% 错误, Top 10 占 34.4%

输出文件:
- Embeddings: `S7_hard_pair_analysis/embeddings/`
- 结果: `S7_hard_pair_analysis/results/` (12 个文件)
- 图表: `S7_hard_pair_analysis/figures/` (8 张)
- 报告: `S7_hard_pair_analysis/reports/S7_hard_pair_analysis_report.md`

## 7. 未完成项

- 未运行 UMAP 可视化 (仅使用 PCA，task 允许)
- 未在 GPU 上运行 (CPU 运行通过)

## 8. 备注

- 本次仅使用 S5 best checkpoint, 未训练任何模型
- S6 predictions 作为 Top-k 统计的唯一权威来源
- Embedding 提取顺序与 S6 predictions 行顺序严格对齐
- 使用 SL_interuption conda 环境 (torch 2.11.0, CPU 模式)
- Logits 直接从 checkpoint classifier.weight/bias 计算，不重新 forward
- 未删除任何已有文件
- 未修改 S3/S4/S5/S6 任何产物
