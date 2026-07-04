import sys
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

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


def _inject_fake_inference_modules():
    """Inject fake inference modules so tests don't need torch or real checkpoints."""
    fake_video_pipeline = ModuleType("inference.video_pipeline")
    fake_video_pipeline.process_video_for_s5 = Mock(return_value=FakePipelineOutput(
        raw_npz=Path("raw.npz"),
        processed_npz=Path("processed.npz"),
        quality={"low_quality": False, "num_frames_after_preprocess": 64},
    ))

    fake_s5_predictor = ModuleType("inference.s5_predictor")
    fake_s5_predictor.S5Predictor = FakePredictor

    sys.modules["inference.video_pipeline"] = fake_video_pipeline
    sys.modules["inference.s5_predictor"] = fake_s5_predictor


def test_translate_returns_normalized_api_response():
    _inject_fake_inference_modules()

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


def test_health_returns_ok():
    app = create_app()
    client = app.test_client()
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert "model" in data


def test_root_serves_index_page():
    app = create_app()
    client = app.test_client()
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.content_type
    assert b"<h1>" in response.data
