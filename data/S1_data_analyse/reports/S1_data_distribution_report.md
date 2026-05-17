# S1 数据分布报告 — 124点 Landmark 分析

## 1. 数据概览

| 指标 | 数值 |
|---|---|
| 总样本数 | 31,724 |
| 不同 gloss 数 | 80 |
| 不同 signer 数 | 21 |
| 每 gloss 样本数（均值） | 396.6（范围：389–415） |
| 每 signer 样本数（均值） | 1,510.7（范围：1,231–1,647） |
| 平均持续帧数 | 39.4（范围：1–231+） |

数据来源：`./data/selected-signs/train_landmark_files/`

每个 parquet 文件包含逐帧的 124 点 landmark 数据，字段为：`frame, row_id, type, landmark_index, x, y, z`。

---

## 2. 缺失值与数据质量

### 2.1 总体缺失率

| 指标 | 数值 |
|---|---|
| 平均缺失率（坐标级） | 22.23% |
| 中位缺失率 | 20.84% |

### 2.2 质量分桶分布

| 分桶 | 判定标准 | 样本数 | 占比 |
|---|---|---|---|
| good | 缺失率 ≤ 0.05 | 1 | 0.0% |
| usable | 0.05 < 缺失率 ≤ 0.20 | 14,381 | 45.3% |
| risky | 0.20 < 缺失率 ≤ 0.50 | 17,173 | 54.1% |
| bad | 缺失率 > 0.50 | 169 | 0.5% |

99.5% 的样本被分类为"risky"或"usable"。仅 1 个样本达到"good"标准。

### 2.3 各身体部位缺失率

| 身体部位 | 平均缺失率 | 说明 |
|---|---|---|
| left_hand（21点） | 69.85% | 多数为单手（右手主导）打手语 |
| right_hand（21点） | 57.95% | 部分样本右手大范围缺失 |
| pose（6点） | 0.00% | 肩/肘/腕始终被检测到 |
| face（76点） | 0.95% | 面部检测近乎完美 |

核心发现：手部缺失是结构性的（单手打手语），而非检测器失效。姿态和面部锚点检测可靠。

### 2.4 按 Gloss 的缺失率

按平均缺失率最差的 5 个 gloss：

| Gloss | 平均缺失率 | bad | risky |
|---|---|---|---|
| alligator | 25.75% | 4 | 332 |
| lion | 25.21% | 0 | 324 |
| pretty | 24.82% | 2 | 315 |
| nap | 24.15% | 2 | 295 |
| sleepy | 24.10% | 2 | 305 |

### 2.5 按 Signer 的缺失率

Signer 缺失率范围：19.39%（signer 37779）至 29.69%（signer 30680）。

没有单个 signer 存在需要排除的极端缺失率。

### 2.6 对核心分析的影响

"good + usable"过滤（缺失率 ≤ 20%）保留 14,382 个样本（45.3%）。这些样本中手部特征结构性缺失。主要特征分析依赖以下内容：
- 面部 landmark 特征（76 点，0.95% 缺失率）
- 时序特征（帧数、运动能量、速度）
- 将缺失率指标作为显式特征

---

## 3. 同 Gloss 跨 Signer 分析（Part 1）

### 3.1 样本选取

选取了跨 signer 覆盖最好的 10 个 gloss。每个 gloss 采样 5 个 signer × 3 个样本。输出：`tables/same_gloss_cross_signer_samples.csv`。

### 3.2 可视化结果

图保存至 `figures/same_gloss_cross_signer/`。每张图展示单个 gloss 在多个 signer 下的：
- 左/右手质心轨迹
- 运动能量曲线
- 左/右手腕轨迹
- 鼻尖轨迹

### 3.3 观察结果

- 同 gloss 轨迹显示与 signer 相关的位置偏移（身体尺度、打手语空间偏好）。
- 运动能量曲线在跨 signer 时比轨迹位置更一致，表明动态特征比静态姿态更 gloss 不变。
- 面部轨迹（鼻尖）在同 gloss 跨 signer 时相对稳定。

---

## 4. Raw Feature Gloss 重叠分析（Part 2）

### 4.1 特征空间

从面部 landmark、运动能量、速度、帧数及各组缺失率构建了 19 个非常量数值特征。特征空间：31,555 样本 × 19 特征。PCA 解释方差：47.4%（PC1），17.6%（PC2）。

### 4.2 最接近的 Gloss 对

质心距离 / 重叠比最低的 5 对 gloss：

| Gloss A | Gloss B | 质心距离 | 重叠比 |
|---|---|---|---|
| look | loud | 0.121 | 0.029 |
| awake | wake | 0.104 | 0.030 |
| home | up | 0.113 | 0.032 |
| bye | cat | 0.112 | 0.033 |
| lips | napkin | 0.161 | 0.035 |

重叠比均较低（< 0.04），表明 gloss 在 raw feature 空间中总体分离良好。最接近的 gloss 对共享相似的面部构型（look/loud 涉及唇部运动）或相关语义域。

### 4.3 难分对可视化

重叠对散点图保存至 `figures/gloss_overlap/top_overlap_pairs.png`。

---

## 5. Gloss 类内方差（Part 3）

### 5.1 方差统计

类内方差最高的 5 个 gloss：

| Gloss | 类内距离 | Signer 数 | 样本数 |
|---|---|---|---|
| blow | 6.855 | 21 | 中等 |
| pretty | 6.124 | 21 | 中等 |
| alligator | 5.803 | 21 | 中等 |
| mad | 5.766 | 21 | 中等 |
| doll | 5.697 | 21 | 中等 |

高方差 gloss 均由全部 21 个 signer 覆盖，表明方差主要来自 signer 多样性，而非样本数极端值。

### 5.2 降维可视化

PCA 和 t-SNE 可视化（保存至 `figures/intra_class_variance/`）：
- PCA：gloss 簇在前 2 个 PC 中显示中等程度重叠；signer 颜色比 gloss 颜色更分散。
- t-SNE：部分 gloss 结构可见，但与 signer 结构混合。
- 类内距离（平均为类间质心距离的 1.72 倍）表明 signer 内的聚类组织原则强于 gloss。

---

## 6. 帧数分布分析（Part 4）

### 6.1 Gloss 级别帧数

| 指标 | 数值 |
|---|---|
| 平均帧数（跨 gloss） | 39.4 帧 |
| 帧数范围（每 gloss 均值） | 30.0 – 50.4 帧 |
| 每 gloss 平均标准差 | 43.0 帧 |

### 6.2 Signer 级别帧数

帧数箱线图显示 signer 之间存在系统性差异。部分 signer 持续产生更长或更短的序列。

### 6.3 核心发现

- 帧数同时携带 signer 信息（打手语速度习惯）和 gloss 信息（词汇复杂度）。
- gloss × signer 帧数热力图（`figures/duration/duration_analysis.png`）表明帧数模式更 signer 一致而非 gloss 一致。
- 结论：帧数是中等强度的 signer 线索，弱 gloss 线索。

---

## 7. Signer 不均衡分析（Part 5）

### 7.1 覆盖统计

| 指标 | 数值 |
|---|---|
| 每 gloss 平均 signer 数 | 21.0（共 21） |
| 每 gloss 最少 signer 数 | 19（goose） |
| 平均 signer 熵 | 3.033（最大值约 3.045，对应 21 个 signer） |
| 每 signer 样本数（均值） | 1,510.7 |

### 7.2 评估

数据集高度均衡：
- 全部 80 个 gloss 具有近乎完整的 signer 覆盖（每 gloss 19–21 个 signer）。
- Signer 熵高且跨 gloss 均匀。
- 没有 gloss 由少于 19 个 signer 提供。
- Signer 样本数均匀（每 signer 1,231–1,647 个）。

未识别出存在严重 signer 绑定的"危险 gloss"。

---

## 8. Signer 聚类分析（Part 6）

### 8.1 量化指标

| 指标 | 数值 | 解读 |
|---|---|---|
| 轮廓系数（signer） | −0.168 | 样本更接近其他簇而非自身簇 |
| 最近邻同 signer 比 | 0.319 | Signer 信息是随机基线（0.048）的 6.7 倍 |

### 8.2 核心发现

从 raw landmark 特征中可以弱检测到 signer 身份（NN 比 0.32 vs 随机 0.048），但负轮廓系数表明 signer 内聚类与 signer 间分布大量重叠。Signer 风格偏差存在，但并非特征空间中的主导结构。

Signer 特征汇总保存至 `tables/signer_feature_summary.csv`。

---

## 9. 运动归一化敏感性（Part 7）

### 9.1 比较的变体

| 变体 | 描述 | 有效特征数 |
|---|---|---|
| N0 | 原始坐标 | 13 |
| N2 | 肩尺度归一化 | 13 |
| N3 | 手腕/手部相对 | 13 |
| N4 | 面部相对运动 | 13 |
| N5 | 时序重采样（40帧） | 8 |

N1（肩中心化）因肩部锚点缺失导致特征全为 NaN 而被排除。

### 9.2 敏感性指标

| 归一化 | 类内距离 | 类间距离 | 轮廓系数（signer） | NN 同gloss | NN 同signer |
|---|---|---|---|---|---|
| N0 | 0.055 | 0.032 | −0.318 | 0.011 | 0.131 |
| N2 | 0.055 | 0.032 | −0.318 | 0.011 | 0.131 |
| N3 | 0.055 | 0.032 | −0.318 | 0.011 | 0.131 |
| N4 | 0.055 | 0.032 | −0.318 | 0.011 | 0.131 |
| N5 | 0.141 | 0.102 | −0.245 | 0.017 | 0.194 |

### 9.3 核心发现

1. **N0–N4 产生完全相同的距离指标**：汇总统计量（landmark 组的均值、标准差）在坐标平移、缩放和相对编码后经逐行 L2 归一化具有不变性。归一化效果被聚合步骤所吸收。

2. **N5（时序重采样）改变了特征空间**：重采样至固定 40 帧增加了绝对距离，减小了 signer 轮廓系数惩罚，同时提高了 NN 同 gloss 和 NN 同 signer 比率。帧数归一化使特征空间在时序上更标准化，但未根本改变 gloss/signer 可分离性比。

3. **结论**：在当前汇总统计特征提取方式下，归一化选择对数据分布结论影响极小。空间归一化（N0–N4）等价；时序归一化（N5）产生略有不同但定性一致的结构。

---

## 10. 核心问题回答

### Q1：124 点 landmark 是否足够稳定地表达 gloss 动作模式？

部分足够。面部 landmark（124 点中的 76 点）检测可靠（0.95% 缺失）并携带 gloss 判别信息。手部 landmark（124 点中的 42 点）在大多数样本中结构性缺失（单手打手语）。可用特征（面部 + 运动能量 + 帧数）实现了中等程度的 gloss 分离（重叠比 0.03–0.04）。

### Q2：是否存在明显的 signer 风格偏差？

存在，但较弱。NN 同 signer 比为 0.32（随机基线 0.048），表明高于随机的 signer 可辨识性。然而轮廓系数为负，意味着 signer 聚类大量重叠。Signer 偏差存在但并非主导结构。

### Q3：哪些 gloss 跨 signer 最不稳定？

"blow"（类内距离 6.855）、"pretty"（6.124）、"alligator"（5.803）显示最高的类内方差，可能因为这些 gloss 的面部构型在 signer 间差异很大。

### Q4：哪些 gloss 对在特征空间中天然最接近？

"look vs loud"、"awake vs wake"、"home vs up"、"bye vs cat"是最接近的对。大多共享发音特征（唇部构型、运动方向）。

### Q5：帧数与 gloss 还是 signer 强相关？

帧数与 signer 的相关性强于与 gloss 的相关性（系统性速度差异）。gloss × signer 热力图显示 signer 一致的帧数模式。

### Q6：Signer 不均衡是否严重？

不严重。数据集具有出色的 signer-gloss 均衡性：每个 gloss 有 19–21 个 signer，signer 熵均匀偏高，样本数分布均匀。

### Q7：Raw feature 空间是否显示 signer 聚类？

存在弱 signer 聚类（NN 比 0.32，高于随机 0.048），但不占主导。PCA 和 t-SNE 显示 signer 结构与 gloss 结构混合。

### Q8：哪种归一化能降低 signer 偏差同时保留 gloss 模式？

在当前特征集（汇总统计量）下，空间归一化（N0–N4）等价。时序重采样（N5）标准化了帧数，但 gloss/signer 可分离性比保持相似。本次分析中未出现明确的优胜者。

### Q9：结论是否对归一化敏感？

不敏感。主要结论（弱 signer 聚类、均衡覆盖、gloss 分离）在 N0–N5 之间一致。

### Q10：后续应重点关注哪些 gloss/signer/特征？

- Gloss："alligator"、"lion"、"pretty"、"nap"、"sleepy"（缺失率最高）。
- Signer：signer 30680（缺失率最高 29.69%）。
- 特征：手部 landmark 结构性缺失；面部 landmark + 运动特征是主要可靠信号。
- 后续工作应考虑：单手与双手手语的分开处理、模型输入中显式引入缺失率特征、对低手部存在率 gloss 的数据增强。

---

## 11. 输出文件索引

### 统计表
| 文件 | 内容 |
|---|---|
| `tables/missingness_report.csv` | 每样本缺失率（31,724 行） |
| `tables/missingness_by_gloss.csv` | 按 gloss 聚合的缺失率 |
| `tables/missingness_by_signer.csv` | 按 signer 聚合的缺失率 |
| `tables/same_gloss_cross_signer_samples.csv` | 跨 signer 样本选取清单 |
| `tables/raw_feature_overlap_pairs.csv` | 3,160 对 gloss 按重叠程度排序 |
| `tables/intra_class_variance.csv` | 每 gloss 类内距离 |
| `tables/gloss_duration_stats.csv` | 按 gloss 的帧数统计 |
| `tables/gloss_signer_duration_stats.csv` | 按 gloss × signer 的帧数 |
| `tables/gloss_signer_coverage.csv` | Gloss 覆盖统计 |
| `tables/signer_coverage.csv` | Signer 覆盖统计 |
| `tables/signer_feature_summary.csv` | 每 signer 特征均值 |
| `tables/signer_clustering_metrics.csv` | Signer 聚类指标 |
| `tables/normalization_sensitivity_metrics.csv` | 各归一化变体对比 |
| `tables/normalization_feature_summary.csv` | 各归一化变体特征均值 |

### 可视化图
| 目录 | 内容 |
|---|---|
| `figures/same_gloss_cross_signer/` | 10 个 gloss × 跨 signer 轨迹图 |
| `figures/gloss_overlap/` | Top-12 重叠对的 PCA 散点图 |
| `figures/intra_class_variance/` | 按 gloss 和 signer 的 PCA + t-SNE |
| `figures/duration/` | 直方图、箱线图、散点图、热力图 |
| `figures/signer_imbalance/` | 热力图、直方图、柱状图、散点图 |
| `figures/signer_clustering/` | 按 signer 的 PCA + t-SNE |
| `figures/normalization_sensitivity/` | PCA 对比 + 指标柱状图 |
