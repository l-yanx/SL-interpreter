from __future__ import annotations

import tempfile
import time
from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS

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

        # --- validation (before heavy imports) ---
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

        # --- heavy imports (only triggered when validation passes) ---
        from inference.s5_predictor import S5Predictor
        from inference.video_pipeline import process_video_for_s5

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
