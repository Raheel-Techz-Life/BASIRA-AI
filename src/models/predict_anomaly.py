"""Inference for the IXI-trained, normal-only anomaly detector.

Mirrors src/models/predict.py's shape, but for a fundamentally different
model: this one only ever learned what a NORMAL brain's feature
distribution looks like (src/models/train_anomaly.py) and was never shown
a tumor image. Its output is "does this look unlike the normal brains I've
seen," not a tumor-type classification — keep that distinction in any UI
text that surfaces this.
"""
from pathlib import Path

import joblib
from PIL import Image

from src.data.feature_extraction import FEATURE_NAMES, extract_features
from src.data.preprocessing import preprocess_image
from src.utils.config import MODELS_DIR

ANOMALY_MODEL_PATH = MODELS_DIR / "anomaly_detector.joblib"
ANOMALY_SCALER_PATH = MODELS_DIR / "anomaly_scaler.joblib"


class AnomalyDetectorUnavailable(RuntimeError):
    pass


def load_anomaly_model():
    if not ANOMALY_MODEL_PATH.exists() or not ANOMALY_SCALER_PATH.exists():
        raise AnomalyDetectorUnavailable(
            "The IXI-trained anomaly detector has not been trained yet. "
            "Run `python -m src.models.train_anomaly` first."
        )
    model = joblib.load(ANOMALY_MODEL_PATH)
    scaler = joblib.load(ANOMALY_SCALER_PATH)
    return model, scaler


def predict_anomaly(image_path: Path, model, scaler) -> dict:
    img = Image.open(image_path).convert("L")
    processed = preprocess_image(img)
    feats = extract_features(processed)
    x = scaler.transform([[feats[name] for name in FEATURE_NAMES]])

    raw_score = float(model.score_samples(x)[0])  # higher = more "normal"-like
    is_anomalous = bool(model.predict(x)[0] == -1)

    return {
        "is_anomalous": is_anomalous,
        "normality_score": raw_score,
        "features": feats,
    }
