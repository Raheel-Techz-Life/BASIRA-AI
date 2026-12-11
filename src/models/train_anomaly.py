"""Trains a one-class anomaly detector on IXI normal-brain-only features.

This is a deliberately SEPARATE model from the Kaggle-trained Random Forest
(src/models/train.py). It answers a different, narrower question:

    Random Forest (train.py):   "which of these 4 known tumor types is this?"
                                 — trained on LABELED tumor + no-tumor images.

    Anomaly detector (this file): "does this look like the normal brains I
                                 was shown, or does it look unusual?"
                                 — trained ONLY on normal brains (IXI). It
                                 has never seen a single tumor image, so it
                                 cannot know what a tumor looks like — it can
                                 only flag deviation from "normal."

We use scikit-learn's IsolationForest: it isolates points by repeatedly
splitting on random features at random thresholds: points that are easy to
isolate in very few splits (i.e. with few/short random cuts) are far from
the dense "normal" cluster and score as anomalous. No tumor data is used or
needed to train it, by construction — it only ever learns what the IXI
feature distribution looks like.

Honest limitation, stated here and in docs/limitations.md: this model has
NOT been evaluated against labeled tumor/no-tumor images in this run,
because reproducing that evaluation requires the (separately licensed,
not shipped with this repo) Kaggle Brain Tumor MRI dataset. Run
`evaluate_against_labeled_dataset()` once that dataset is present locally
before citing any accuracy number for this model in the demo.
"""
import json

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.data.feature_extraction import FEATURE_NAMES, extract_features
from src.data.ixi_loader import iter_ixi_slices
from src.data.preprocessing import preprocess_image
from src.utils.config import BRAIN_TUMOR_MRI_DIR, IXI_RAW_DIR, MODELS_DIR, RANDOM_SEED

ANOMALY_MODEL_PATH = MODELS_DIR / "anomaly_detector.joblib"
ANOMALY_SCALER_PATH = MODELS_DIR / "anomaly_scaler.joblib"
ANOMALY_METADATA_PATH = MODELS_DIR / "anomaly_model_metadata.json"


def extract_ixi_feature_matrix(ixi_dir=IXI_RAW_DIR, slices_per_volume: int = 3) -> np.ndarray:
    rows = []
    for img in iter_ixi_slices(ixi_dir, slices_per_volume=slices_per_volume):
        processed = preprocess_image(img)
        feats = extract_features(processed)
        rows.append([feats[name] for name in FEATURE_NAMES])
    if not rows:
        raise RuntimeError(
            f"No usable slices found under {ixi_dir}. Has the IXI tar been "
            "downloaded and extracted there?"
        )
    return np.array(rows, dtype=np.float32)


def train_anomaly_detector(ixi_dir=IXI_RAW_DIR, contamination: str | float = "auto") -> dict:
    X = extract_ixi_feature_matrix(ixi_dir)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=RANDOM_SEED,
    )
    model.fit(X_scaled)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, ANOMALY_MODEL_PATH)
    joblib.dump(scaler, ANOMALY_SCALER_PATH)

    metadata = {
        "model_name": "isolation_forest_ixi_normal_only",
        "feature_names": FEATURE_NAMES,
        "training_source": "IXI (normal-brain-only T1 volumes, no tumor cases)",
        "n_training_slices": int(X.shape[0]),
        "contamination": contamination,
        "scikit_learn_version": sklearn.__version__,
        "evaluated_against_labeled_tumor_data": False,
        "NOTE": (
            "Trained ONLY on normal brains. Has never seen a tumor image. "
            "Flags deviation from the IXI normal-feature distribution, not a "
            "diagnosis of any specific tumor type — see this file's module "
            "docstring and docs/limitations.md before presenting a result "
            "from this model as a validated detector."
        ),
    }
    with open(ANOMALY_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def evaluate_against_labeled_dataset(split: str = "Testing") -> dict:
    """Optional, separate step: score real labeled Kaggle images against the
    trained anomaly detector, to see whether tumor classes get flagged as
    anomalous more often than `notumor`. Requires
    data/raw/brain_tumor_mri/<split>/ to exist locally (not shipped in this
    repo — see docs/dataset_feasibility.md). Not run automatically by
    train_anomaly_detector() because that dataset is not guaranteed present.
    """
    if not ANOMALY_MODEL_PATH.exists():
        raise RuntimeError("Train the anomaly detector first: train_anomaly_detector().")
    if not BRAIN_TUMOR_MRI_DIR.exists():
        raise RuntimeError(
            f"{BRAIN_TUMOR_MRI_DIR} not found — place the Kaggle Brain Tumor "
            "MRI Dataset there before running this evaluation."
        )

    model = joblib.load(ANOMALY_MODEL_PATH)
    scaler = joblib.load(ANOMALY_SCALER_PATH)

    from PIL import Image

    results = {}
    split_dir = BRAIN_TUMOR_MRI_DIR / split
    for class_dir in sorted(split_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        flagged = 0
        total = 0
        for img_path in class_dir.iterdir():
            try:
                img = Image.open(img_path).convert("L")
            except Exception:  # noqa: BLE001
                continue
            processed = preprocess_image(img)
            feats = extract_features(processed)
            x = scaler.transform([[feats[name] for name in FEATURE_NAMES]])
            is_anomalous = model.predict(x)[0] == -1
            flagged += int(is_anomalous)
            total += 1
        if total:
            results[class_dir.name] = {"flagged_as_anomalous": flagged, "total": total,
                                         "fraction_flagged": flagged / total}
    return results


if __name__ == "__main__":
    meta = train_anomaly_detector()
    print(json.dumps(meta, indent=2))
