"""Unit tests for S5Predictor: softmax, top-k ordering, label mapping, error handling."""

import sys
import os
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import torch
import pytest

# Ensure repo root is on path
_repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_repo_root))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_fake_checkpoint(save_dir: str) -> str:
    """Create a minimal real checkpoint file for testing."""
    from isolated_word_recognition.src.models import S5Model

    model = S5Model(
        input_dim=372, cnn_channels=[32, 64, 64],
        kernel_size=5, transformer_hidden_dim=64,
        transformer_heads=2, transformer_layers=1,
        transformer_ffn_dim=128, dropout=0.1,
        num_gloss=3, num_signers=2,
    )
    ckpt = {
        "model_state_dict": model.state_dict(),
        "config": {
            "input_dim": 372, "cnn_channels": [32, 64, 64],
            "kernel_size": 5, "transformer_hidden_dim": 64,
            "transformer_heads": 2, "transformer_layers": 1,
            "transformer_ffn_dim": 128, "dropout": 0.1,
        },
        "label_to_idx": {"hello": 0, "thanks": 1, "yes": 2},
        "signer_to_idx": {"1000": 0, "2000": 1},
    }
    path = os.path.join(save_dir, "fake_checkpoint.pth")
    torch.save(ckpt, path)
    return path


def _make_fake_config(save_dir: str) -> str:
    """Create a minimal YAML config for testing."""
    content = """
data:
  train_csv: "tests/fixtures/fake_train.csv"
"""
    path = os.path.join(save_dir, "fake_config.yaml")
    with open(path, "w") as f:
        f.write(content)
    return path


def _make_fake_train_csv(save_dir: str) -> None:
    """Create a minimal train.csv."""
    fixtures_dir = Path(save_dir) / "fixtures"
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    csv_path = fixtures_dir / "fake_train.csv"
    csv_path.write_text("sign,participant_id,sequence_id,processed_path\nhello,1000,1,/tmp/x.npz\nthanks,2000,2,/tmp/y.npz\nyes,1000,3,/tmp/z.npz\n")


def _make_temp_npz(save_dir: str, shape=(64, 124, 3)) -> str:
    """Create a temporary .npz with random valid data."""
    rng = np.random.RandomState(42)
    sequence = rng.randn(*shape).astype(np.float32)
    valid_mask = np.ones((shape[0], shape[1]), dtype=np.uint8)
    valid_mask[60:, :] = 0  # last 4 frames invalid to test frame_mask
    path = os.path.join(save_dir, "test_sample.npz")
    np.savez_compressed(path, sequence=sequence, valid_mask=valid_mask)
    return path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestS5Predictor:
    """Tests that use a real (small) checkpoint and temp .npz files."""

    @pytest.fixture
    def predictor(self, tmp_path):
        """Create an S5Predictor with a real small checkpoint."""
        d = str(tmp_path)
        _make_fake_train_csv(d)
        ckpt_path = _make_fake_checkpoint(d)
        config_path = _make_fake_config(d)
        from inference.s5_predictor import S5Predictor
        return S5Predictor(checkpoint_path=ckpt_path, config_path=config_path, device="cpu")

    def test_prediction_has_required_fields(self, predictor, tmp_path):
        npz = _make_temp_npz(str(tmp_path))
        pred = predictor.predict_npz(npz, top_k=3)
        assert isinstance(pred.predicted_class, str)
        assert isinstance(pred.confidence, float)
        assert 0.0 <= pred.confidence <= 1.0
        assert len(pred.top_k) == 3
        assert pred.logits_shape == (1, 3)

    def test_top_k_descending_order(self, predictor, tmp_path):
        npz = _make_temp_npz(str(tmp_path))
        pred = predictor.predict_npz(npz, top_k=3)
        confs = [item["confidence"] for item in pred.top_k]
        for i in range(len(confs) - 1):
            assert confs[i] >= confs[i + 1], f"top_k not sorted: {confs}"

    def test_confidence_is_softmax_probability(self, predictor, tmp_path):
        """Confidence must be a softmax probability, not a raw logit."""
        npz = _make_temp_npz(str(tmp_path))
        pred = predictor.predict_npz(npz, top_k=3)
        # Softmax probabilities sum to 1 across all classes (the top_k subset sum <= 1)
        assert 0.0 < pred.confidence <= 1.0
        for item in pred.top_k:
            assert 0.0 <= item["confidence"] <= 1.0
        assert sum(item["confidence"] for item in pred.top_k) <= 1.0 + 1e-5

    def test_top_k_returns_correct_labels(self, predictor, tmp_path):
        npz = _make_temp_npz(str(tmp_path))
        pred = predictor.predict_npz(npz, top_k=3)
        valid_labels = {"hello", "thanks", "yes"}
        for item in pred.top_k:
            assert item["class"] in valid_labels, f"Unexpected class: {item['class']}"

    def test_wrong_shape_raises_value_error(self, predictor, tmp_path):
        d = str(tmp_path)
        # Wrong sequence shape: (32, 50, 3)
        bad_npz = os.path.join(d, "bad.npz")
        seq = np.random.randn(32, 50, 3).astype(np.float32)
        vmask = np.ones((32, 50), dtype=np.uint8)
        np.savez_compressed(bad_npz, sequence=seq, valid_mask=vmask)
        with pytest.raises(ValueError, match="Expected sequence shape"):
            predictor.predict_npz(bad_npz, top_k=3)


class TestS5PredictorWithMockModel:
    """Tests that mock S5Model.forward to return controlled logits."""

    @patch("inference.s5_predictor.S5Model")
    @patch("inference.s5_predictor.torch.load")
    @patch("inference.s5_predictor.yaml.safe_load")
    def test_top_k_descending_from_controlled_logits(self, mock_yaml, mock_load, mock_model, tmp_path):
        """Verify top_k is correctly sorted when logits are explicitly set."""
        from inference.s5_predictor import S5Predictor

        # Setup mock model to return controlled logits
        fake_model = MagicMock()
        fake_model.return_value = fake_model  # __init__ returns self
        # Actually we need a proper forward...
        # Let's use a different approach: mock the loaded model's forward

        # Create a real tiny model and patch its forward
        import torch.nn as nn

        class TinyModel(nn.Module):
            def forward(self, x, frame_mask=None, lambda_grl=1.0):
                logits = torch.tensor([[10.0, 1.0, 5.0]])  # class 0 highest, then 2, then 1
                return {"gloss_logits": logits}

        mock_model_instance = TinyModel()
        mock_model.return_value = mock_model_instance

        # Setup mock checkpoint
        mock_load.return_value = {
            "model_state_dict": {},
            "config": {"input_dim": 372, "num_gloss": 3},
            "label_to_idx": {"a": 0, "b": 1, "c": 2},
            "signer_to_idx": {"1": 0},
        }
        mock_yaml.return_value = {"data": {"train_csv": "tests/fixtures/fake_train.csv"}}

        d = str(tmp_path)
        _make_fake_train_csv(d)
        _make_fake_config(d)
        # Create an empty file so Path.exists() check passes
        fake_ckpt = os.path.join(d, "fake.pth")
        Path(fake_ckpt).touch()

        predictor = S5Predictor(
            checkpoint_path=fake_ckpt,
            config_path=os.path.join(d, "fake_config.yaml"),
            device="cpu",
        )
        # Replace the mock model with our controlled one
        predictor.model = TinyModel()

        npz = _make_temp_npz(d)
        pred = predictor.predict_npz(npz, top_k=3)

        assert pred.predicted_class == "a"  # highest logit 10.0 → class 0 → "a"
        assert pred.top_k[0]["class"] == "a"
        assert pred.top_k[1]["class"] == "c"
        assert pred.top_k[2]["class"] == "b"
        # Verify descending
        assert pred.top_k[0]["confidence"] > pred.top_k[1]["confidence"]
        assert pred.top_k[1]["confidence"] > pred.top_k[2]["confidence"]

    @patch("inference.s5_predictor.S5Model")
    @patch("inference.s5_predictor.torch.load")
    @patch("inference.s5_predictor.yaml.safe_load")
    def test_confidence_is_softmax_not_logit(self, mock_yaml, mock_load, mock_model, tmp_path):
        """Confidence must be softmax(logit), not raw logit."""
        from inference.s5_predictor import S5Predictor
        import torch.nn as nn

        class TinyModel(nn.Module):
            def forward(self, x, frame_mask=None, lambda_grl=1.0):
                logits = torch.tensor([[2.0, 1.0, 0.0]])
                return {"gloss_logits": logits}

        mock_model_instance = TinyModel()
        mock_model.return_value = mock_model_instance

        mock_load.return_value = {
            "model_state_dict": {},
            "config": {"input_dim": 372, "num_gloss": 3},
            "label_to_idx": {"x": 0, "y": 1, "z": 2},
            "signer_to_idx": {"1": 0},
        }
        mock_yaml.return_value = {"data": {"train_csv": "tests/fixtures/fake_train.csv"}}

        d = str(tmp_path)
        _make_fake_train_csv(d)
        _make_fake_config(d)
        fake_ckpt = os.path.join(d, "fake.pth")
        Path(fake_ckpt).touch()

        predictor = S5Predictor(
            checkpoint_path=fake_ckpt,
            config_path=os.path.join(d, "fake_config.yaml"),
            device="cpu",
        )
        predictor.model = TinyModel()

        npz = _make_temp_npz(d)
        pred = predictor.predict_npz(npz, top_k=3)

        # Manual softmax for verification
        logits = np.array([2.0, 1.0, 0.0])
        exp = np.exp(logits - logits.max())
        expected_probs = exp / exp.sum()

        assert abs(pred.confidence - expected_probs[0]) < 1e-5
        # Verify total top_k sum is 1.0 (softmax over all classes)
        total = sum(item["confidence"] for item in pred.top_k)
        assert abs(total - 1.0) < 1e-5
