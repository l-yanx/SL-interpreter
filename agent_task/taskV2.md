# STEP2 前端接入真实 S5 推理任务计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` to implement this plan task-by-task. Also use `karpathy-guidelines`: state assumptions, make surgical changes, avoid speculative features, and verify every step before moving on.

**Goal:** 把当前静态 `ui/demo.html` 的模拟推理替换为真实上传识别流程：前端上传视频或图片，后端调用已跑通的 CLI 推理链路，页面展示模型返回的类别、置信度、Top-K、耗时和质量信息。

**Architecture:** V2 只新增一个薄 Web API 层和最小前端 fetch 对接。后端 API 复用 `inference.video_pipeline.process_video_for_s5` 和 `inference.s5_predictor.S5Predictor`，不要重写 MediaPipe、预处理或 S5 推理逻辑；前端继续使用现有三份静态 HTML，主要修改 `ui/demo.html` 的状态管理和 `runInference()`。

**Tech Stack:** Python, Flask or FastAPI, MediaPipe, OpenCV, NumPy, PyTorch, vanilla HTML/CSS/JavaScript.

---

## 当前已知事实

- CLI 已经跑通端到端流程：

```text
video -> MediaPipe -> S2a/S2b preprocessing -> S5Model inference -> JSON result
```

- CLI 入口：`inference/infer_s5_video.py`
- 可复用视频处理函数：`inference/video_pipeline.py` 的 `process_video_for_s5`
- 可复用模型推理类：`inference/s5_predictor.py` 的 `S5Predictor`
- 当前前端页面：

```text
ui/index.html          # 产品首页
ui/technology.html     # 技术路线说明页
ui/demo.html           # 上传 / 摄像头 / 识别结果 Demo 工作台
ui/INTEGRATION.md      # 旧版前后端对接说明
```

- 真正需要接入后端的是 `ui/demo.html`。
- `ui/demo.html` 当前使用内联 `runInference()` + `setTimeout()` 返回模拟结果。
- 当前 `setFile(file)` 只保存了文件名，没有保存真实 `File` 对象。
- 当前 `sampleButton` 只设置 `selectedSource = 'demo-sign-hello.mp4'`，没有真实样本文件。

## 非目标

- 不训练新模型。
- 不更换 S5 模型结构。
- 不改 MediaPipe、S2a、S2b 或 S5 的核心算法。
- 不把 PyTorch、checkpoint 或推理逻辑放到前端。
- 不在 V2 实现 WebSocket 实时流式识别。
- 不重构 `ui/index.html` 和 `ui/technology.html` 的视觉设计。
- 不一次性引入复杂前端框架；现有 vanilla HTML/JS 足够完成 V2。

## 交付物

实现后建议新增或修改以下文件。若项目已有更合适的 Web 入口，可沿用，但职责必须保持清晰：

```text
api/
  app.py                    # Web API 入口，提供 /api/health 和 /api/translate
  __init__.py

ui/
  demo.html                 # 保存真实 File 对象，fetch 调用 /api/translate，展示真实结果
  INTEGRATION.md            # 更新为真实 V2 接口说明和启动方式

tests/
  test_api_translate.py     # 使用 monkeypatch/fake predictor 验证 API 响应，不依赖真实 checkpoint
```

如果选择 FastAPI，文件职责不变；测试可使用 `fastapi.testclient.TestClient`。如果选择 Flask，测试可使用 Flask test client。优先选择当前环境里最容易安装和运行的方案。

## API 规格

### `GET /api/health`

用于前端或人工检查后端是否启动。

Response:

```json
{
  "status": "ok",
  "model": "S5_channel_attn_grl"
}
```

### `POST /api/translate`

Request:

```http
POST /api/translate
Content-Type: multipart/form-data
```

Form fields:

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `file` | File | 是 | 用户上传的视频或图片。V2 优先保证视频可用；图片如当前 CLI 不支持，应返回清晰错误 |
| `mode` | string | 否 | `upload` 或 `camera`，V2 默认 `upload` |
| `top_k` | integer | 否 | 默认 5 |

Success response:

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

Error response:

```json
{
  "status": "error",
  "message": "missing file"
}
```

HTTP status rules:

```text
200: 推理成功
400: 缺少文件、文件类型不支持、top_k 非法
422: MediaPipe 无法提取有效 landmarks，或预处理 shape 不符合 (64, 124, 3)
500: checkpoint、模型加载或未知服务端错误
```

## Task 1: 新增最小 Web API

**Files:**
- Create: `api/__init__.py`
- Create: `api/app.py`
- Test: `tests/test_api_translate.py`

- [ ] **Step 1: 确认 Web 框架可用**

Run:

```bash
python3 - <<'PY'
import importlib.util
print("flask", importlib.util.find_spec("flask") is not None)
print("fastapi", importlib.util.find_spec("fastapi") is not None)
PY
```

Expected: 至少一个框架可用。如果两个都不可用，安装 Flask 作为最小依赖：

```bash
python3 -m pip install flask flask-cors
```

- [ ] **Step 2: 创建 API 入口**

Use Flask if available. `api/app.py` must expose `create_app()` and a runnable module entry:

```python
from __future__ import annotations

import tempfile
import time
from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS

from inference.s5_predictor import S5Predictor
from inference.video_pipeline import process_video_for_s5


ALLOWED_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def create_app() -> Flask:
    app = Flask(__name__)
    CORS(app)

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "model": "S5_channel_attn_grl"})

    @app.post("/api/translate")
    def translate():
        started = time.perf_counter()
        upload = request.files.get("file")
        if upload is None or upload.filename == "":
            return jsonify({"status": "error", "message": "missing file"}), 400

        suffix = Path(upload.filename).suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            return jsonify({
                "status": "error",
                "message": f"unsupported file type: {suffix or 'unknown'}"
            }), 400

        try:
            top_k = int(request.form.get("top_k", "5"))
        except ValueError:
            return jsonify({"status": "error", "message": "top_k must be an integer"}), 400
        if top_k < 1 or top_k > 10:
            return jsonify({"status": "error", "message": "top_k must be between 1 and 10"}), 400

        with tempfile.TemporaryDirectory(prefix="sl_upload_") as tmp:
            video_path = Path(tmp) / f"upload{suffix}"
            upload.save(video_path)

            try:
                pipeline_out = process_video_for_s5(
                    video_path=video_path,
                    work_dir="outputs/api_inference",
                    keep_intermediate=False,
                )
                prediction = S5Predictor(device="cpu").predict_npz(
                    pipeline_out.processed_npz,
                    top_k=top_k,
                )
            except RuntimeError as exc:
                return jsonify({"status": "error", "message": str(exc)}), 422
            except ValueError as exc:
                return jsonify({"status": "error", "message": str(exc)}), 422
            except FileNotFoundError as exc:
                return jsonify({"status": "error", "message": str(exc)}), 500

        latency_ms = int((time.perf_counter() - started) * 1000)
        return jsonify({
            "status": "ok",
            "label": prediction.predicted_class,
            "confidence": prediction.confidence,
            "latencyMs": latency_ms,
            "candidates": [
                {"label": item["class"], "score": item["confidence"]}
                for item in prediction.top_k
            ],
            "model": "S5_channel_attn_grl",
            "quality": pipeline_out.quality,
            "intermediate": {
                "processed_npz": str(pipeline_out.processed_npz),
            },
        })

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
```

- [ ] **Step 3: 添加 API 单元测试**

`tests/test_api_translate.py` should not load the real checkpoint. Use monkeypatch fake outputs:

```python
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from api.app import create_app


@dataclass
class FakePipelineOutput:
    raw_npz: Path
    processed_npz: Path
    quality: dict


@dataclass
class FakePrediction:
    predicted_class: str
    confidence: float
    top_k: list[dict]
    logits_shape: tuple[int, ...] = (1, 3)


class FakePredictor:
    def __init__(self, *args, **kwargs):
        pass

    def predict_npz(self, npz_path, top_k=5):
        return FakePrediction(
            predicted_class="hello",
            confidence=0.9,
            top_k=[
                {"class": "hello", "confidence": 0.9},
                {"class": "thanks", "confidence": 0.08},
            ],
        )


def test_translate_returns_normalized_api_response(monkeypatch):
    def fake_process_video_for_s5(video_path, work_dir, keep_intermediate=False):
        return FakePipelineOutput(
            raw_npz=Path("raw.npz"),
            processed_npz=Path("processed.npz"),
            quality={"low_quality": False, "num_frames_after_preprocess": 64},
        )

    monkeypatch.setattr("api.app.process_video_for_s5", fake_process_video_for_s5)
    monkeypatch.setattr("api.app.S5Predictor", FakePredictor)

    app = create_app()
    client = app.test_client()
    response = client.post(
        "/api/translate",
        data={"file": (BytesIO(b"fake video"), "sample.mp4"), "top_k": "2"},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert data["label"] == "hello"
    assert data["confidence"] == 0.9
    assert data["candidates"][0] == {"label": "hello", "score": 0.9}
    assert data["quality"]["num_frames_after_preprocess"] == 64


def test_translate_requires_file():
    app = create_app()
    client = app.test_client()
    response = client.post("/api/translate", data={})
    assert response.status_code == 400
    assert response.get_json()["message"] == "missing file"


def test_translate_rejects_unsupported_file_type():
    app = create_app()
    client = app.test_client()
    response = client.post(
        "/api/translate",
        data={"file": (BytesIO(b"fake"), "sample.txt")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert "unsupported file type" in response.get_json()["message"]
```

- [ ] **Step 4: 运行 API 测试**

Run:

```bash
python3 -m pytest tests/test_api_translate.py -v --override-ini="addopts="
```

Expected: all tests pass.

## Task 2: 修改 `ui/demo.html` 使用真实 API

**Files:**
- Modify: `ui/demo.html`

- [ ] **Step 1: 保存真实上传文件对象**

Add state near existing state variables:

```js
let selectedFile = null;
```

Update `setFile(file)`:

```js
function setFile(file) {
  selectedFile = file;
  selectedSource = file.name;
  fileName.textContent = file.name;
  fileDetail.textContent = `${Math.max(1, Math.round(file.size / 1024))} KB · ${file.type || 'unknown type'}`;
  fileMeta.classList.add('active');
  logInput.textContent = `已选择 ${file.name}`;
  systemStatus.textContent = 'sample loaded';
}
```

Update clear action:

```js
clearFile.addEventListener('click', () => {
  selectedFile = null;
  selectedSource = '';
  fileInput.value = '';
  fileMeta.classList.remove('active');
  logInput.textContent = '未选择样本';
  systemStatus.textContent = 'ready';
});
```

- [ ] **Step 2: 把模拟 `runInference()` 替换成 async fetch**

Replace the existing `runInference()` with:

```js
async function runInference() {
  if (!selectedFile) {
    systemStatus.textContent = 'sample required';
    resultSub.textContent = activeMode === 'camera'
      ? 'V2 暂不支持实时摄像头流，请先上传一段视频样本。'
      : '请先上传视频文件。';
    return;
  }

  runButton.disabled = true;
  systemStatus.textContent = 'processing';
  prediction.textContent = '识别中';
  resultSub.textContent = '正在提取 MediaPipe 骨架点并运行 S5 模型。';
  confidence.textContent = '—';
  latency.textContent = 'latency running';
  bar.style.width = '38%';
  logOutput.textContent = '上传样本并等待后端推理';

  try {
    const formData = new FormData();
    formData.append('file', selectedFile);
    formData.append('mode', activeMode);
    formData.append('top_k', '5');

    const response = await fetch('http://localhost:8000/api/translate', {
      method: 'POST',
      body: formData
    });
    const data = await response.json();

    if (!response.ok || data.status !== 'ok') {
      throw new Error(data.message || `HTTP ${response.status}`);
    }

    const percent = Math.round((data.confidence || 0) * 100);
    bar.style.width = `${percent}%`;
    prediction.textContent = data.label || '—';
    confidence.textContent = `${percent}%`;
    latency.textContent = `latency ${data.latencyMs || '—'}ms`;
    resultSub.textContent = `来自 ${selectedSource} 的真实模型识别结果。`;
    systemStatus.textContent = 'result ready';
    latestResult = `识别结果：${data.label || '—'}，置信度 ${percent}%`;

    renderCandidates((data.candidates || []).map((item) => ({
      label: item.label,
      score: Math.round((item.score || 0) * 100)
    })));

    const quality = data.quality || {};
    logOutput.textContent = `${data.label || '—'} · confidence ${percent}% · frames ${quality.num_frames_after_preprocess || '—'}`;
  } catch (error) {
    bar.style.width = '0%';
    systemStatus.textContent = 'error';
    prediction.textContent = '识别失败';
    confidence.textContent = '—';
    latency.textContent = 'latency —';
    resultSub.textContent = '后端接口不可用或样本无法完成骨架点提取。';
    logOutput.textContent = error.message;
  } finally {
    runButton.disabled = false;
  }
}
```

- [ ] **Step 3: 调整演示样本按钮，避免假装已有真实文件**

Since no real demo file is present in `ui/`, change `sampleButton` to only guide users upload a local video:

```js
sampleButton.addEventListener('click', () => {
  fileInput.click();
});
```

Do not keep the old behavior that sets `selectedSource = 'demo-sign-hello.mp4'` without a real `File`.

- [ ] **Step 4: 摄像头模式保持明确降级**

Keep camera UI, but V2 should not send fake camera data. Update `cameraButton` handler:

```js
cameraButton.addEventListener('click', () => {
  selectedFile = null;
  selectedSource = 'camera stream';
  systemStatus.textContent = 'camera standby';
  logInput.textContent = 'V2 暂不支持实时摄像头流，请上传短视频样本';
  resultSub.textContent = '摄像头实时识别将在后续版本接入；当前请使用上传文件。';
});
```

- [ ] **Step 5: 手动检查前端静态页面仍能打开**

Run a static server:

```bash
python3 -m http.server 5173 -d ui
```

Expected: Open `http://localhost:5173/demo.html`, upload a video, click run. Browser sends `POST http://localhost:8000/api/translate`.

## Task 3: 更新对接文档

**Files:**
- Modify: `ui/INTEGRATION.md`

- [ ] **Step 1: 更新启动方式**

Document exact local commands:

```bash
# terminal 1
python3 api/app.py

# terminal 2
python3 -m http.server 5173 -d ui
```

Expected addresses:

```text
Frontend: http://localhost:5173/demo.html
Backend:  http://localhost:8000
Health:   http://localhost:8000/api/health
```

- [ ] **Step 2: 更新字段映射**

Document the mapping from CLI JSON to UI JSON:

```text
predicted_class -> label
confidence -> confidence
top_k[].class -> candidates[].label
top_k[].confidence -> candidates[].score
quality -> quality
```

- [ ] **Step 3: 写清楚 V2 限制**

Document:

```text
1. V2 优先支持上传视频。
2. 摄像头实时流和截帧上传不属于 V2。
3. 图片文件如果 CLI 尚未支持，应由 API 返回 400，不在前端伪造结果。
4. 模型首次加载可能较慢；可在后续版本做 predictor 单例缓存。
```

## Task 4: 端到端验证

**Files:**
- Verify: `api/app.py`
- Verify: `ui/demo.html`
- Verify: `inference/infer_s5_video.py`

- [ ] **Step 1: 后端健康检查**

Run:

```bash
python3 api/app.py
```

In another terminal:

```bash
curl http://localhost:8000/api/health
```

Expected:

```json
{"model":"S5_channel_attn_grl","status":"ok"}
```

- [ ] **Step 2: API 上传验证**

Run with a known-good sample video that already passes CLI:

```bash
curl -X POST http://localhost:8000/api/translate \
  -F "file=@path/to/sample.mp4" \
  -F "top_k=5"
```

Expected: valid JSON with `status: ok`, `label`, `confidence`, `candidates`, `latencyMs`, and `quality`.

- [ ] **Step 3: 前端手动验证**

Run:

```bash
python3 -m http.server 5173 -d ui
```

Open:

```text
http://localhost:5173/demo.html
```

Expected:

```text
1. 上传视频后文件名和大小显示正确。
2. 点击“运行识别”时按钮禁用，状态显示 processing。
3. 成功后页面显示真实 label、confidence、latency、Top-K。
4. 失败后页面显示后端错误信息，不再显示模拟“你好 92%”。
5. “复制结果”复制最新真实识别结果。
```

- [ ] **Step 4: 回归验证 CLI 未被破坏**

Run:

```bash
python3 inference/infer_s5_video.py \
  --video path/to/sample.mp4 \
  --device cpu \
  --top-k 5
```

Expected: still returns valid CLI JSON.

## Acceptance Criteria

- [ ] `GET /api/health` returns `status: ok`.
- [ ] `POST /api/translate` accepts a real uploaded video and returns normalized UI-friendly JSON.
- [ ] API tests pass without loading the real checkpoint.
- [ ] `ui/demo.html` no longer uses `setTimeout()` to fabricate recognition results.
- [ ] `ui/demo.html` stores and uploads the real `File` object.
- [ ] Unsupported files and failed MediaPipe extraction show clear errors.
- [ ] Existing CLI behavior remains unchanged.
- [ ] `ui/INTEGRATION.md` documents V2 startup, endpoint schema, field mapping, and limitations.

## Suggested Verification Commands

```bash
python3 -m pytest tests/test_api_translate.py -v --override-ini="addopts="
python3 -m compileall api inference
python3 api/app.py
curl http://localhost:8000/api/health
curl -X POST http://localhost:8000/api/translate -F "file=@path/to/sample.mp4" -F "top_k=5"
python3 -m http.server 5173 -d ui
```

## Implementation Notes

- Keep API code thin. It should validate upload, save a temp file, call the existing inference modules, normalize response fields, and return JSON.
- If model load time is too slow, first get the simple per-request implementation working. Add cached predictor only after the basic API and tests pass.
- If CORS blocks the browser, enable CORS on the API during local development.
- If the frontend and backend are served from the same host later, replace hard-coded `http://localhost:8000/api/translate` with a relative URL or a small `API_BASE_URL` constant.
- Preserve unrelated UI styling. Only change behavior needed for real inference.
