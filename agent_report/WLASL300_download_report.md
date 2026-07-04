# WLASL300 数据集下载与预处理报告

## 执行概述

按照 WLASL 仓库（https://github.com/dxli94/WLASL）的流程，对 WLASL300 子集执行了视频下载、裁剪和预处理。最终成功获得 1786 个裁剪后的孤立词视频，失败 3331 个实例。

## 执行步骤

### 1. 克隆 WLASL 仓库
- 仓库：https://github.com/dxli94/WLASL
- 使用其中的 `start_kit/WLASL_v0.3.json` 作为数据元信息

### 2. 提取 WLASL300 子集
- WLASL_v0.3.json 包含 2000 个 gloss，共 21083 个实例
- 按实例数降序排列，取前 300 个 gloss 构成 WLASL300
- WLASL300 共 5117 个实例（train: 3549, val: 900, test: 668）
- 其中 YouTube 来源 1604 个，非 YouTube 来源 3513 个

### 3. 下载原始视频（Phase 1a: 非 YouTube）
- 使用 Python `urllib` 多线程（8 workers）下载
- 成功下载 1786 个非 YouTube 视频（保存至 `raw_videos/`）
- 失败 1727 个（HTTP 404/403/502、SSL 证书错误、EOF 等）

### 4. 下载原始视频（Phase 1b: YouTube）
- 使用 `yt-dlp` 多线程（4 workers）下载
- **结果：0 个成功，1604 个全部失败**
- 失败原因：YouTube 反爬虫机制拦截
  - "Sign in to confirm you're not a bot"
  - "Private video"
  - "Video unavailable"
  - 无浏览器 cookies 的情况下 yt-dlp 无法下载

### 5. 视频预处理（Phase 2）
- 非 YouTube 视频：直接复制 mp4 到 `videos/` 目录
- 对于 `.swf` / `.mkv` 格式，使用 ffmpeg 转换为 `.mp4`
- YouTube 视频裁剪：因源视频全部下载失败，跳过
- 1786 个视频全部处理成功，0 个新失败

### 6. 保存元数据（Phase 3）
- 标签映射：`metadata/labels.csv`（300 类，索引 0-299）
- video_id 映射：`metadata/video_id_mapping.csv`（5117 行，含标签、split、来源）
- 训练/验证/测试集划分：`metadata/train.txt`, `val.txt`, `test.txt`
- 失败记录：`missing_or_failed.csv`（3331 条，含 video_id、gloss、url、失败原因）

## 最终统计

| 指标 | 数值 |
|------|------|
| WLASL300 总实例数 | 5117 |
| 成功下载/预处理 | 1786 (34.9%) |
| 失败/缺失 | 3331 (65.1%) |
| 类别数 | 300 |
| 输出视频大小 | 约 859 MB |
| 非 YouTube 下载成功率 | 1786/3513 (50.8%) |
| YouTube 下载成功率 | 0/1604 (0%) |

### 按来源统计失败原因

| 失败原因 | 大致数量 |
|----------|---------|
| YouTube 反爬拦截（bot detection）| ~1400 |
| YouTube 视频不可用/私密 | ~200 |
| HTTP 404 Not Found | ~1200 |
| HTTP 403 Forbidden | ~400 |
| SSL 证书错误（aslsignbank） | ~100 |
| 其他（502/timeout/EOF） | ~30 |

## 输出目录结构

```
data_WLASL300/
├── videos/                      # 裁剪后的孤立词视频 (1786 个 .mp4)
├── raw_videos/                  # 下载的原始视频 (1841 个)
├── metadata/
│   ├── WLASL300_v0.3.json      # WLASL300 子集 JSON
│   ├── labels.csv               # 标签索引映射 (300 类)
│   ├── video_id_mapping.csv     # video_id -> (gloss, label_idx, split, source)
│   ├── train.txt                # 训练集 video_id 列表 (3549 行)
│   ├── val.txt                  # 验证集 video_id 列表 (900 行)
│   └── test.txt                 # 测试集 video_id 列表 (668 行)
├── missing_or_failed.csv        # 失败记录 (3331 条)
├── download_wlasl300.py         # 下载脚本
├── preprocess_wlasl300.py       # 预处理脚本
└── agent_report/
    └── WLASL300_download_report.md  # 本报告
```

## 新增或修改的文件

### 新增
| 文件 | 说明 |
|------|------|
| `data_WLASL300/` (整个目录) | WLASL300 数据集主目录 |
| `data_WLASL300/videos/*.mp4` | 1786 个裁剪后视频 |
| `data_WLASL300/raw_videos/*` | 1841 个原始下载视频 |
| `data_WLASL300/metadata/*` | 标签、映射、划分文件 |
| `data_WLASL300/missing_or_failed.csv` | 失败记录 |
| `data_WLASL300/download_wlasl300.py` | 下载脚本 |
| `data_WLASL300/preprocess_wlasl300.py` | 预处理脚本 |
| `WLASL_repo/` | 克隆的 WLASL 官方仓库（含 JSON 元数据） |

### 修改
- 无（未修改项目已有文件）

## 已知问题与建议

1. **YouTube 视频全部缺失**：由于 YouTube 在 2026 年对自动化下载实施了严格的反爬虫策略，所有 1604 个 YouTube 来源视频均无法下载。如需获取这些视频，需要：
   - 使用浏览器 cookies 配置 yt-dlp（`--cookies-from-browser`）
   - 或联系 WLASL 作者申请预处理的完整数据集

2. **非 YouTube 链接约 49% 失效**：大量 ASLPro（SWF 文件）、SigningSavvy（403）、aslsignbank（SSL 错误）等来源的链接已失效

3. **数据集偏差**：当前 1786 个可用视频主要来自 aslu、signschool、handspeak、asldeafined、spreadthesign 等少数仍在线的来源，可能存在来源偏差
