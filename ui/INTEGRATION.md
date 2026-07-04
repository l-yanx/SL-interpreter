# 手语翻译系统前后端对接说明 (V2)

本文档用于把当前前端原型接入真实的孤立手语翻译后端。当前项目包含三个页面：

- `index.html`：产品首页
- `technology.html`：技术路线说明页
- `demo.html`：上传 / 摄像头 / 识别结果 Demo 工作台

真正需要对接后端的是 `demo.html`。

## 1. 本地启动方式

```bash
# terminal 1 — 启动后端 API
python3 api/app.py

# terminal 2 — 启动前端静态服务
python3 -m http.server 5173 -d ui
```

服务地址：

```text
Frontend: http://localhost:5173/index.html
Backend:  http://localhost:8000
Health:   http://localhost:8000/api/health
```

## 2. API 规格

### GET /api/health

用于检查后端是否启动。

Response:

```json
{
  "status": "ok",
  "model": "S5_channel_attn_grl"
}
```

### POST /api/translate

Request:

```http
POST /api/translate
Content-Type: multipart/form-data
```

Form fields:

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `file` | File | 是 | 用户上传的视频文件 |
| `mode` | string | 否 | `upload` 或 `camera`，默认 `upload` |
| `top_k` | integer | 否 | 默认 5，范围 1–10 |

Success response (200):

```json
{
  "status": "ok",
  "label": "hello",
  "confidence": 0.8731,
  "latencyMs": 1280,
  "candidates": [
    {"label": "hello", "score": 0.8731},
    {"label": "thanks", "score": 0.0524}
  ],
  "model": "S5_channel_attn_grl",
  "quality": {
    "num_frames_raw": 72,
    "num_frames_after_preprocess": 64,
    "pose_valid_ratio": 0.91,
    "left_hand_valid_ratio": 0.76,
    "right_hand_valid_ratio": 0.69,
    "low_quality": false
  },
  "intermediate": {
    "processed_npz": "outputs/step1_inference/sample/processed.npz"
  }
}
```

Error responses:

| HTTP 状态码 | 场景 |
| --- | --- |
| 400 | 缺少文件、文件类型不支持、top_k 非法 |
| 422 | MediaPipe 无法提取有效 landmarks，或预处理 shape 不符合 (64, 124, 3) |
| 500 | checkpoint、模型加载或未知服务端错误 |

## 3. CLI 到前端字段映射

| CLI JSON 字段 | 前端字段 | 说明 |
| --- | --- | --- |
| `predicted_class` | `label` | 最终识别词条 |
| `confidence` | `confidence` | 0–1 置信度 |
| `top_k[].class` | `candidates[].label` | Top-K 候选词条 |
| `top_k[].confidence` | `candidates[].score` | Top-K 候选置信度 |
| `quality` | `quality` | 骨架点提取质量信息 |

## 4. V2 限制

1. V2 优先支持上传视频（mp4, mov, avi, mkv, webm）。
2. 摄像头实时流和截帧上传不属于 V2。
3. 图片文件如果 CLI 尚未支持，应由 API 返回 400，不在前端伪造结果。
4. 模型首次加载可能较慢（加载 checkpoint + 初始化模型）；可在后续版本做 predictor 单例缓存。

## 5. 前端交互点

`demo.html` 已完成：

- 上传视频文件（含拖拽）
- 保存真实 `File` 对象，通过 `FormData` 上传
- async `runInference()` 调用 `POST /api/translate`
- 展示 label、confidence、latency、Top-K 候选、quality
- 错误状态展示（后端不可用、骨架点提取失败等）
- 复制最新识别结果
- 摄像头模式保留 UI 但返回明确降级提示

## 6. 对接检查清单

- 上传文件后，前端保存真实 `File` 对象
- 点击运行识别时，请求命中 `/api/translate`
- 后端返回 JSON，`confidence` 为 0–1 小数
- `candidates` 至少返回 1 个候选项
- 后端错误时返回合理 HTTP 状态码和错误信息
- 跨端口开发已通过 Flask-CORS 处理
