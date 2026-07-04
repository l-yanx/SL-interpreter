# 基于骨架关键点与域对抗学习的孤立手语词识别系统课程报告

作者：课程项目整理  
日期：2026-07-03  
项目仓库：`/home/lyx/SL_Interpreter`

## 摘要

本项目实现了一个面向孤立手语词的端到端识别系统：输入单段手语视频，系统通过 MediaPipe Holistic 提取人体、双手与面部关键点，经过缺失值感知的时序预处理和肩部锚点空间归一化，最终由 S5 `ChannelAttn_GRL` 模型输出 Top-k 词汇候选，并通过 Flask API 与 Web UI 提供演示入口。项目使用 WLASL 风格的词级美国手语识别任务作为研究对象，当前训练集合覆盖 80 个 gloss、21 名 signer、29,636 个过滤后样本，并采用 signer-independent 划分来评估跨人泛化能力。

方法上，系统选择骨架关键点而非 RGB 直接建模，以降低背景、服饰和拍摄条件对模型的影响。核心模型由 1D-CNN 局部时序编码器、Transformer 全局序列编码器、通道注意力模块和梯度反转层（Gradient Reversal Layer, GRL）组成。实验显示，S5 模型在未见 signer 的 test split 上达到 Top-1 72.88%、Top-3 90.42%、Top-5 93.86%，相较 S3 base 的 test Top-1 70.68% 提升 2.20 个百分点，并将 train-val gap 从 18.26 个百分点降低到 13.45 个百分点。进一步的 Top-k 诊断表明，77.4% 的 test Top-1 错误样本已经在 Top-5 中包含正确类别，说明后续主要瓶颈是 hard pair 排序与分类边界，而不是候选表示完全缺失。

关键词：孤立手语识别；WLASL；MediaPipe Holistic；关键点序列；Transformer；梯度反转；通道注意力；Top-k 分析

## 1. 引言

手语识别（Sign Language Recognition, SLR）旨在将视觉手势映射为词汇、短语或自然语言文本。与普通动作识别相比，手语识别更依赖精细手形、手部轨迹、身体姿态和面部/口型线索。词级手语识别（word-level SLR）通常被视作连续手语翻译前的基础问题：模型需要在有限词表内识别每段视频对应的 gloss。

WLASL 数据集的提出推动了大规模词级 ASL 识别研究。Li 等人在 WLASL 工作中指出，词级 ASL 数据需要覆盖大量词汇和 signer，并比较了外观模型与姿态模型的表现；这为本项目选择 WLASL 子集、采用 signer-independent 评估提供了直接依据 [1]。本项目不是完整连续句子翻译系统，而是一个“单视频到孤立词候选”的识别器。系统边界如下：

- 输入：一段包含单个手语词的短视频。
- 输出：Top-k gloss 候选、置信度和关键点质量指标。
- 词表：当前模型覆盖训练时固定的 80 个 gloss。
- 泛化目标：训练、验证、测试 signer 互斥，关注跨人泛化而非同人随机划分。

图 1 展示了项目的端到端流程。

![图1 端到端孤立手语识别流程](figures/pipeline_overview.png)

## 2. 相关工作

### 2.1 词级手语识别与 WLASL

WLASL 是本项目最强相关的数据与任务参考。该数据集面向 word-level ASL recognition，包含超过 2,000 个词和超过 100 名 signer，并提供 I3D、pose-based 方法和 Pose-TGCN 等基线 [1]。本项目虽然只取 80 个 gloss，但沿用了 WLASL 的核心挑战：不同 signer 的动作风格、速度、幅度、身体比例和拍摄质量会导致明显域偏移。

早期视频动作识别常使用 I3D 这类 3D 卷积网络学习 RGB 时空特征 [2]。I3D 能直接利用外观信息，但对背景、服饰、摄像机视角和数据规模更敏感。与之相比，骨架/关键点方法牺牲部分纹理细节，换取更轻量的输入和更清晰的几何归纳偏置。Tunga 等人进一步将 GCN 与 BERT/Transformer 式时间建模结合，用姿态序列处理 WLASL 词级识别，说明“空间结构建模 + 时间序列建模”是手语识别中的有效方向 [3]。本项目采用 1D-CNN + Transformer 的折中结构：不显式构建图卷积拓扑，但保留关键点序列的时间建模能力。

### 2.2 MediaPipe 与关键点输入

项目使用 MediaPipe Holistic 提取关键点。MediaPipe 本身是跨平台感知管线框架，强调可复用感知组件、原型到部署的一致性和实时应用 [4]。BlazePose GHUM Holistic 进一步面向单目 RGB 的实时 3D 人体关键点估计，能够同时服务身体、手部和整体姿态跟踪 [5]。这些工作支持本项目以普通视频作为输入，而不依赖深度相机或专用动作捕捉设备。

需要注意的是，MediaPipe Holistic 在手部 ROI、遮挡和非理想手部朝向上仍可能失败。Moryossef 的研究专门分析了 Holistic hand ROI 对下游手语处理的影响 [6]。因此，本项目没有把缺失关键点简单置零后直接训练，而是保留 `valid_mask`、`observed_support_mask` 和 `gap_interpolated_mask`，将检测质量作为训练和推理诊断的一部分。

### 2.3 序列模型、通道注意力与域对抗

Transformer 通过自注意力机制建模序列中远距离依赖，已成为序列建模的基础架构 [7]。手语词的判别不仅依赖局部动作速度，也依赖整个动作片段中的起止轨迹、手形变化和身体位置。因此，本项目在 1D-CNN 局部编码之后使用 Transformer encoder 聚合全局时序上下文。

通道注意力部分参考 Squeeze-and-Excitation Networks 的思想：通过全局描述向量学习每个通道的重要性，实现特征通道重标定 [8]。本项目的 `ChannelAttention` 是 SE 风格的轻量 MLP gate，仅用于 signer 对抗分支，而不直接门控 gloss 主分支。

跨 signer 泛化可被视为一种域泛化/域适应问题：gloss 是主任务标签，signer identity 是不希望主表示过度依赖的域因素。Ganin 等人提出的 Domain-Adversarial Training 使用 GRL 让特征同时服务主任务并抑制域可分性 [9]。本项目借鉴这一思想，在 CNN pooled feature 后加入 signer classifier，并通过 GRL 反向更新主干，使表示对 signer 信息更不敏感。

### 2.4 Margin head 与 hard pair 排序

Top-k 分析显示，很多错误不是正确类别完全不可达，而是正确类别排在第 2 到第 5 位。CosFace 和 ArcFace 在人脸识别中通过归一化特征与角度/余弦 margin 增大类间间隔、压缩类内距离 [10,11]。虽然这些方法最初面向人脸识别，但它们与本项目的 hard pair 问题高度相关：wake/awake、pen/pencil、hear/listen 等类别在 embedding 空间中非常接近，需要更强的分类边界。

## 3. 数据集与预处理

### 3.1 数据规模与划分

当前项目使用固定的 signer-independent 划分：

| Split | 样本数 | signer 数 | gloss 数 |
|---|---:|---:|---:|
| Train | 24,088 | 17 | 80 |
| Val | 2,908 | 2 | 80 |
| Test | 2,640 | 2 | 80 |

原始样本总数为 31,724，经过低质量过滤后保留 29,636 个样本。训练、验证、测试 signer 两两不重叠，因此验证和测试结果更接近跨人泛化能力，而不是同一 signer 的随机复现能力。

### 3.2 关键点表示

训练数据最终保存为 `[64, 124, 3]` 的关键点序列，并在模型输入时展平为 `[64, 372]`。124 个关键点来自 MediaPipe 的身体、双手和面部相关 landmark。项目在不同阶段保留了 mask：

- `valid_mask`：最终可用于建模的关键点。
- `observed_support_mask`：由原始检测器观测支持的点。
- `gap_interpolated_mask`：短缺失段插值得到的点。
- `shoulder_keep_mask`：肩部归一化中被保留用于估计锚点的帧。

图 2 展示了关键点缺失率统计。手部关键点缺失明显高于 pose/face，这与单手手语、遮挡、运动模糊和 Holistic 手部 ROI 失败有关。

![图2 landmark group missing rate](figures/landmark_group_missing_rate.png)

### 3.3 S2a：时序预处理

S2a 模块实现了固定长度时序标准化：

1. 裁剪开头和结尾的空帧。
2. 对短 NaN gap 做线性插值，默认 `max_interp_gap=5`。
3. 根据 motion energy 裁剪低运动片段。
4. 将序列重采样到 `target_len=64`。
5. 对剩余非法值填 0，并通过 mask 保留无效事实。

这一处理解决了不同视频长度、开头等待动作、结尾静止动作和检测短暂丢失的问题。图 3 展示了重采样前后的序列长度分布变化。

![图3 序列长度重采样前后对比](figures/sequence_duration_before_after_resampling.png)

### 3.4 S2b：肩部锚点空间归一化

S2b 模块实现 robust shoulder-anchor normalization。其目标是消除 signer 身高、离镜头远近、站位平移和整体尺度差异。处理方式为：

- 使用左右肩关键点估计肩部中心作为平移锚点。
- 使用肩宽估计尺度。
- 通过 MAD 阈值剔除异常肩宽帧。
- 仅对 `valid_mask==1` 的点执行归一化，无效点保持 `[0,0,0]`。

全量 31,724 个样本中，anchor valid 率和 normalization applied 率均为 100%。归一化后，`nn_same_gloss_ratio` 从 0.0822 提升到 0.1144，`nn_same_signer_ratio` 从 0.6874 降低到 0.6258，说明同类 gloss 的局部邻近性提高，同时 signer 风格影响有所减弱。图 4 展示了 N0/S2a only 与 N1/S2b normalized 的指标对比。

![图4 肩部锚点归一化指标对比](figures/normalization_comparison_metrics.png)

图 5 是预处理后按 gloss 着色的 t-SNE 可视化，用于观察不同词汇在低维空间中的可分性。该图只作为辅助诊断，不能单独替代定量指标。

![图5 预处理后按 gloss 着色的 t-SNE](figures/preprocessed_tsne_by_sign.png)

## 4. 模型方法

### 4.1 S5 `ChannelAttn_GRL` 总体结构

S5 模型定义在 `isolated_word_recognition/src/models.py`，配置位于 `isolated_word_recognition/configs/s5_channel_attn_grl.yaml`。输入为 `[B,64,372]`，输出包括 gloss logits、signer logits、CNN 输出、Transformer 输出、最终 embedding 和 channel gate。

![图6 S5 ChannelAttn-GRL 模型结构](figures/s5_architecture.png)

模型主要结构如下：

| 模块 | 配置 | 作用 |
|---|---|---|
| 1D-CNN | channels `[128,256,256]`, kernel size 5 | 提取局部时间模式 |
| Transformer encoder | hidden 256, heads 4, layers 2, FFN 512 | 建模全局时间依赖 |
| Gloss classifier | Linear(256, 80) | 输出 80 类 gloss logits |
| Channel attention | SE-style MLP, reduction 4 | 为 signer 分支生成通道 gate |
| GRL signer branch | Linear(256, 17), lambda 1.0 | 抑制训练 signer 信息 |

训练目标为：

```text
L = L_gloss + lambda_signer_loss * L_signer
```

其中 `lambda_signer_loss=0.1`。GRL 在反向传播时将 signer loss 对特征的梯度乘以负系数，使主干特征朝“不利于 signer 分类”的方向更新。

### 4.2 设计动机

该模型试图同时满足两个目标：

- 对 gloss 保持判别性：手形、运动轨迹、身体位置等信息必须足以区分 80 个词。
- 对 signer 降低依赖：避免模型把某个 signer 的速度、幅度、身体比例或姿态风格当作 gloss 捷径。

直接对最终 embedding 强行去 signer 可能损害 gloss 表示。因此项目将 signer adversarial branch 接在 CNN pooled feature 上，且 channel attention 只作用于 signer 分支。这样 gloss 主分支仍使用完整 CNN 输出进入 Transformer，降低对主任务的破坏。

## 5. 实验设置与结果

### 5.1 训练设置

S5 训练使用 AdamW，学习率 `5e-4`，weight decay `1e-4`，batch size `64`，最多 50 epoch，early stopping patience 为 10。最佳 epoch 为 16，模型参数量为 1,909,537。训练时使用 17 个 train signer 的 signer label，验证和测试 signer 与训练 signer 互斥。

### 5.2 S3/S4/S5 对比

| 模型 | Train Top-1 | Val Top-1 | Test Top-1 | Train-Val gap | 参数量 |
|---|---:|---:|---:|---:|---:|
| S3 base | 0.9257 | 0.7431 | 0.7068 | 0.1826 | 1,876,449 |
| S4 CNN-GRL | 0.8897 | 0.7211 | 0.7140 | 0.1685 | 1,876,449 |
| S5 ChannelAttn-GRL | 0.8766 | 0.7421 | 0.7288 | 0.1345 | 1,909,537 |

S5 的 test Top-1 比 S3 base 提升 2.20 个百分点，比 S4 提升 1.48 个百分点；同时 train-val gap 明显降低。这说明通道注意力 signer 分支对跨人泛化有正向作用，且比普通 GRL 更稳定。

图 7 汇总了核心指标。

![图7 模型识别率与泛化 gap 对比](figures/model_metrics_comparison.png)

### 5.3 Top-k 诊断

| Split | Top-1 | Top-3 | Top-5 | Top5-Top1 |
|---|---:|---:|---:|---:|
| Train | 0.8766 | 0.9817 | 0.9908 | 0.1142 |
| Val | 0.7421 | 0.9233 | 0.9553 | 0.2132 |
| Test | 0.7288 | 0.9042 | 0.9386 | 0.2098 |

Test split 中共有 716 个 Top-1 错误，其中 554 个样本的正确 gloss 已在 Top-5 中，占 Top-1 错误的 77.4%。这意味着当前系统大多数错误并非“完全不知道正确类”，而是“正确类已进入候选集但排序不够靠前”。

典型 hard pairs 包括：

| True gloss | Pred gloss | 错误数 | Top-5 含正确类比例 |
|---|---|---:|---:|
| wake | awake | 23 | 1.0000 |
| mouse | shhh | 23 | 0.9130 |
| pen | pencil | 23 | 1.0000 |
| goose | duck | 21 | 1.0000 |
| hear | listen | 19 | 1.0000 |

这些混淆对多为语义/视觉相近词，或者手形与运动轨迹高度相似的词。`listen -> owl` 是少数 Top-5 仍然较差的异常类别，说明其问题更可能来自表示缺失、数据质量或强语义/动作混淆。

### 5.4 Channel gate 与 signer 信息分析

S5 的 channel gate 从 epoch 1 的 mean 0.5022 逐渐下降到 best epoch 的 0.0211，最终接近关闭。这一现象说明模型在当前 `lambda_signer_loss=0.1` 设置下，倾向于通过 gate 抑制 signer 分支输入，而不是强力重构 CNN 特征来去除 signer 信息。

Post-hoc signer probe 结果也支持这一解释：

| 表示 | S3 base | S4 CNN-GRL | S5 ChannelAttn-GRL |
|---|---:|---:|---:|
| CNN pooled signer probe | 0.8212 | 0.7443 | 0.7765 |
| Final embedding signer probe | 0.5052 | 0.3661 | 0.5036 |

S5 的 CNN 层 signer 信息相较 S3 有轻度减少，但最终 embedding 的 signer 可读性几乎未变。因此，S5 更像是一种保护 gloss 表示的软正则化，而不是彻底的 signer-invariant representation learner。

### 5.5 Margin head 诊断

冻结 S5 embedding 后，项目额外比较了 Linear、CosFace、ArcFace head：

| Head | Test Top-1 | Test Top-3 | Test Top-5 |
|---|---:|---:|---:|
| S5 original | 0.7288 | 0.9042 | 0.9386 |
| Linear | 0.7227 | 0.9068 | 0.9367 |
| CosFace | 0.7360 | 0.9091 | 0.9383 |
| ArcFace | 0.7314 | 0.9152 | 0.9451 |

CosFace head-only 将 test Top-1 提升到 0.7360，ArcFace 获得最高 Top-5 0.9451。由于 backbone 冻结，该结果不能代表完整 margin training 的最终上限，但它证明 hard pair 排序问题确实可以通过更强分类边界得到缓解。

## 6. 推理系统与工程实现

项目提供了完整的单视频推理链路：

```text
video -> MediaPipe landmarks -> S2a temporal preprocess
      -> S2b shoulder normalization -> S5 predictor -> JSON result
```

关键文件包括：

| 文件 | 功能 |
|---|---|
| `inference/mediapipe_extractor.py` | 从视频提取关键点 |
| `inference/video_pipeline.py` | 串联 MediaPipe、S2a、S2b |
| `inference/s5_predictor.py` | 加载 S5 checkpoint 并输出 Top-k |
| `inference/infer_s5_video.py` | CLI 推理入口 |
| `api/app.py` | Flask API，提供 `/api/translate` |
| `ui/index.html`, `ui/demo.html`, `ui/technology.html` | Web 演示页面 |

API 输入为上传视频文件，支持 `.mp4/.mov/.avi/.mkv/.webm`，输出结构包括：

```json
{
  "status": "ok",
  "label": "hello",
  "confidence": 0.8731,
  "candidates": [
    {"label": "hello", "score": 0.8731}
  ],
  "model": "S5_channel_attn_grl",
  "quality": {
    "pose_valid_ratio": 0.91,
    "left_hand_valid_ratio": 0.76,
    "right_hand_valid_ratio": 0.69,
    "low_quality": false
  }
}
```

工程上比较重要的一点是：推理管线复用训练阶段的 S2a/S2b 函数，而不是重写一套近似逻辑。这减少了训练-推理预处理不一致的风险。

## 7. 讨论

### 7.1 项目优势

第一，项目具有清晰的数据闭环。从原始视频到关键点、从缺失处理到归一化、从训练到 API 推理，所有阶段都保留了质量指标和中间文件，便于诊断错误来源。

第二，signer-independent 划分比随机样本划分更严格。由于 val/test signer 未在 train 中出现，模型性能更能反映真实部署中的跨人泛化。

第三，Top-k 和 hard pair 分析使后续优化方向更明确。Test Top-5 已达到 93.86%，说明候选覆盖较好；进一步提升 Top-1 的重点应放在排序、margin loss、hard pair mining 或对相似手势的细粒度建模。

### 7.2 主要限制

第一，当前系统是孤立词识别，不是连续手语翻译。它不处理句子级语法、时序分割、词间过渡、非手动语法标记和自然语言生成。

第二，词表固定为 80 个 gloss。对于训练集外词汇，模型只能在已知 80 类中给出最相近候选，不能真正识别开放词汇。

第三，MediaPipe 检测质量仍是系统上限之一。手部缺失率较高时，模型可能依赖身体/面部或轨迹弱线索，从而加重 hard pair 混淆。

第四，S5 的 GRL 分支存在 gate 饱和现象。它提升了 test accuracy，但没有显著降低 final embedding 中的 signer 可读性。若目标是更强的 signer invariance，需要重新设计对抗位置、gate 正则项或使用更稳定的域泛化策略。

### 7.3 后续工作

后续可以优先推进以下方向：

1. Joint margin training：将 CosFace/ArcFace 从 head-only 诊断扩展为 backbone 联合训练。
2. Hard pair mining：针对 wake/awake、pen/pencil、hear/listen 等构造 pair-aware loss。
3. 更强的骨架结构建模：引入 GCN/ST-GCN 或手部拓扑约束，显式利用关键点连接关系。
4. 质量感知推理：根据 hand valid ratio、low quality flag 调整置信度或提示用户重录。
5. 连续手语扩展：加入动作片段检测、CTC/seq2seq 解码和语言模型，逐步从孤立词走向短句识别。

## 8. 结论

本项目完成了一个结构完整、可训练、可评估、可演示的孤立手语词识别系统。项目以 WLASL 词级识别为任务背景，采用 MediaPipe 关键点输入、缺失感知预处理、肩部空间归一化和 S5 `ChannelAttn_GRL` 模型，在 signer-independent test split 上取得 72.88% Top-1 和 93.86% Top-5。实验表明，通道注意力 + GRL 能在保护 gloss 表示的同时改善跨人泛化，但其 signer suppression 并不彻底。Top-k 与 hard pair 分析进一步指出，系统下一阶段的核心问题是相似词排序和分类边界，而不是整体候选覆盖能力。

从课程项目角度看，该项目的价值不仅在于最终准确率，也在于它覆盖了手语识别系统中的关键工程与研究环节：数据质量分析、时序/空间标准化、模型结构设计、跨 signer 评估、错误诊断和 API/UI 部署。这些环节共同构成了一个可继续迭代的手语识别研究原型。

## 参考文献

[1] Dongxu Li, Cristian Rodriguez Opazo, Xin Yu, Hongdong Li. *Word-level Deep Sign Language Recognition from Video: A New Large-scale Dataset and Methods Comparison*. arXiv:1910.11006, 2019. https://arxiv.org/abs/1910.11006

[2] Joao Carreira, Andrew Zisserman. *Quo Vadis, Action Recognition? A New Model and the Kinetics Dataset*. arXiv:1705.07750, 2017. https://arxiv.org/abs/1705.07750

[3] Anirudh Tunga, Sai Vidyaranya Nuthalapati, Juan Wachs. *Pose-based Sign Language Recognition using GCN and BERT*. arXiv:2012.00781, 2020. https://arxiv.org/abs/2012.00781

[4] Camillo Lugaresi et al. *MediaPipe: A Framework for Building Perception Pipelines*. arXiv:1906.08172, 2019. https://arxiv.org/abs/1906.08172

[5] Ivan Grishchenko et al. *BlazePose GHUM Holistic: Real-time 3D Human Landmarks and Pose Estimation*. arXiv:2206.11678, 2022. https://arxiv.org/abs/2206.11678

[6] Amit Moryossef. *Optimizing Hand Region Detection in MediaPipe Holistic Full-Body Pose Estimation to Improve Accuracy and Avoid Downstream Errors*. arXiv:2405.03545, 2024. https://arxiv.org/abs/2405.03545

[7] Ashish Vaswani et al. *Attention Is All You Need*. NeurIPS, 2017. https://papers.nips.cc/paper/7181-attention-is-all-you-need

[8] Jie Hu, Li Shen, Samuel Albanie, Gang Sun, Enhua Wu. *Squeeze-and-Excitation Networks*. arXiv:1709.01507, 2017. https://arxiv.org/abs/1709.01507

[9] Yaroslav Ganin et al. *Domain-Adversarial Training of Neural Networks*. arXiv:1505.07818, 2015. https://arxiv.org/abs/1505.07818

[10] Hao Wang et al. *CosFace: Large Margin Cosine Loss for Deep Face Recognition*. arXiv:1801.09414, 2018. https://arxiv.org/abs/1801.09414

[11] Jiankang Deng et al. *ArcFace: Additive Angular Margin Loss for Deep Face Recognition*. arXiv:1801.07698, 2018. https://arxiv.org/abs/1801.07698
