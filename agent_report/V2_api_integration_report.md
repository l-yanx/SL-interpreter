# V2 前后端接入报告

> 日期: 2026-05-23 | 分支: main | commit: c63f266

## 目标

将 `ui/demo.html` 的静态模拟推理替换为真实上传识别流程：前端上传视频，后端调用 CLI 推理链路，页面展示模型返回的类别、置信度、Top-K 和质量信息。

## 变更文件

| 文件 | 操作 | 说明 |
| --- | --- | --- |
| `api/__init__.py` | 新建 | 包标记 |
| `api/app.py` | 新建 | Flask Web API 入口，提供 /api/health 和 /api/translate |
| `tests/test_api_translate.py` | 新建 | 4 个 API 测试，不依赖真实 checkpoint |
| `ui/demo.html` | 修改 | 替换模拟推理为真实 fetch，保存 File 对象 |
| `ui/INTEGRATION.md` | 修改 | V2 接口文档、字段映射、限制说明 |

未修改的文件: `inference/`、`isolated_word_recognition/`、`ui/index.html`、`ui/technology.html`

## 实现细节

### API 层 (`api/app.py`)

- **GET /api/health** — 返回 `{"status": "ok", "model": "S5_channel_attn_grl"}`
- **POST /api/translate** — 接收 multipart/form-data (file, mode, top_k)，调用 `process_video_for_s5` + `S5Predictor.predict_npz`，返回标准 JSON
- 参数校验在重依赖导入之前：缺少文件/不支持类型 400，top_k 非法 400
- 推理失败：RuntimeError/ValueError → 422, FileNotFoundError → 500
- CORS 已开启 (flask-cors)
- 推理依赖 (`S5Predictor`, `process_video_for_s5`) 延迟导入，使 API 层可在无 torch 环境下 import 和测试

### 前端 (`ui/demo.html`)

改动点：

1. `selectedFile` — 保存真实 `File` 对象（此前只保存文件名）
2. `setFile(file)` — 同时设置 `selectedFile`
3. `clearFile` — 清除时重置 `selectedFile = null`
4. `runInference()` — 从 `setTimeout` 模拟改为 `async fetch` 调用 `/api/translate`
5. `sampleButton` — 改为触发 `fileInput.click()`（此前假装有 demo-sign-hello.mp4）
6. `cameraButton` — 清除 selectedFile，展示降级提示

保留不变：UI 样式、复制结果、拖拽上传、其他两个页面

### 测试 (`tests/test_api_translate.py`)

4 个测试全部通过（无需 torch/checkpoint）：

- `test_translate_returns_normalized_api_response` — 验证正常响应结构
- `test_translate_requires_file` — 缺少文件返回 400
- `test_translate_rejects_unsupported_file_type` — 不支持类型返回 400
- `test_health_returns_ok` — 健康检查正常

测试通过 `sys.modules` 注入假模块 (`inference.s5_predictor`, `inference.video_pipeline`) 绕过真实依赖。

## 验证结果

```
$ python3 -m pytest tests/test_api_translate.py -v
test_translate_returns_normalized_api_response PASSED
test_translate_requires_file PASSED
test_translate_rejects_unsupported_file_type PASSED
test_health_returns_ok PASSED

4 passed
```

```
$ python3 -m compileall api/
COMPILE OK
```

```
$ python3 -c "from api.app import create_app; create_app()"
App created successfully  (无 torch 环境可 import)
```

## 已知限制

1. 仅支持视频文件（mp4/mov/avi/mkv/webm），图片不支持
2. 摄像头实时流不在 V2 范围
3. 模型每次请求重新实例化 S5Predictor（加载 checkpoint），首次推理可能较慢；后续版本可加单例缓存
4. 前端硬编码 `http://localhost:8000/api/translate`，同源部署时需改为相对路径

## 启动方式

```bash
# terminal 1
python3 api/app.py

# terminal 2
python3 -m http.server 5173 -d ui
```

访问: `http://localhost:5173/demo.html`
