"""Train and compare traditional-ML baselines on the educational
existing-tumor-detection task (NOT the future-risk task — see
docs/dataset_feasibility.md).

Usage:
    python -m src.models.train              # with training-only augmentation (default)
    python -m src.models.train --no-augment # original behaviour, for comparison
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data.augmentation import augment_image
from src.data.dataset import build_manifest, save_manifest
from src.data.feature_extraction import FEATURE_NAMES, extract_features
from src.data.preprocessing import load_and_preprocess
from src.evaluation.metrics import compute_metrics, format_metrics_summary
from src.models.baseline import MajorityClassBaseline
from src.utils.config import (
    BRAIN_TUMOR_CLASSES,
    DATA_MANIFESTS,
    DATA_PROCESSED,
    EXPERIMENTS_RESULTS,
    MODELS_DIR,
    RANDOM_SEED,
)
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def extract_feature_matrix(
    manifest: pd.DataFrame, augment: bool = False, n_variants: int = 2
) -> pd.DataFrame:
    """Load every valid image in the manifest and extract its feature vector.

    When `augment` is True, each image also contributes `n_variants` extra
    rows built from augmented copies of itself (see src/data/augmentation.py).
    Intended for the Training split only — never pass augment=True for
    validation or Testing data, since augmented near-duplicates of an
    evaluation image leaking into evaluation would inflate reported metrics.
    """
    valid = manifest[manifest["is_valid"]].reset_index(drop=True)
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for i, row in valid.iterrows():
        image = load_and_preprocess(row["path"])
        feats = extract_features(image)
        feats["label"] = row["label"]
        feats["path"] = row["path"]
        feats["is_augmented"] = False
        rows.append(feats)

        if augment:
            for variant in augment_image(image, rng, n_variants=n_variants):
                v_feats = extract_features(variant)
                v_feats["label"] = row["label"]
                v_feats["path"] = row["path"]
                v_feats["is_augmented"] = True
                rows.append(v_feats)

        if (i + 1) % 500 == 0:
            logger.info("Extracted features for %d/%d images", i + 1, len(valid))
    return pd.DataFrame(rows)


def _fit_and_select(X_train, y_train, X_val, y_val):
    """Fit all candidates on (X_train, y_train), score on (X_val, y_val).

    Returns (results_dict, candidates_dict, best_name).
    """
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)

    candidates = {
        "majority_baseline": MajorityClassBaseline(),
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=RANDOM_SEED),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED),
        "svm_rbf": SVC(kernel="rbf", probability=True, random_state=RANDOM_SEED),
    }

    results = {}
    for name, model in candidates.items():
        model.fit(X_train_s if name != "majority_baseline" else X_train, y_train)
        preds = model.predict(X_val_s if name != "majority_baseline" else X_val)
        metrics = compute_metrics(y_val, preds, BRAIN_TUMOR_CLASSES)
        results[name] = metrics
        logger.info("[%s] val macro_f1=%.3f acc=%.3f", name, metrics["macro_f1"], metrics["accuracy"])

    best_name = max(
        (n for n in results if n != "majority_baseline"),
        key=lambda n: results[n]["macro_f1"],
    )
    return results, candidates, scaler, best_name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Disable training-only augmentation (original, pre-augmentation behaviour).",
    )
    parser.add_argument("--augment-variants", type=int, default=2)
    args = parser.parse_args()

    logger.info("Building manifests...")
    train_manifest = build_manifest("Training")
    test_manifest = build_manifest("Testing")
    save_manifest(train_manifest, DATA_MANIFESTS / "training_manifest.csv")
    save_manifest(test_manifest, DATA_MANIFESTS / "testing_manifest.csv")

    # Split at the image level BEFORE augmentation, so augmented variants of
    # a training image can never leak into the validation split.
    valid_train = train_manifest[train_manifest["is_valid"]].reset_index(drop=True)
    train_rows, val_rows = train_test_split(
        valid_train,
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=valid_train["label"],
    )

    logger.info("Extracting features (Training, with augmentation)...")
    train_features_full = extract_feature_matrix(
        train_rows.reset_index(drop=True), augment=True, n_variants=args.augment_variants
    )
    train_features_aug = train_features_full
    train_features_noaug = train_features_full[~train_features_full["is_augmented"]].reset_index(drop=True)

    logger.info("Extracting features (Validation)...")
    val_features = extract_feature_matrix(val_rows.reset_index(drop=True), augment=False)
    logger.info("Extracting features (Testing)...")
    test_features = extract_feature_matrix(test_manifest, augment=False)

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    train_features_aug.to_csv(DATA_PROCESSED / "train_features_augmented.csv", index=False)
    train_features_noaug.to_csv(DATA_PROCESSED / "train_features.csv", index=False)
    val_features.to_csv(DATA_PROCESSED / "val_features.csv", index=False)
    test_features.to_csv(DATA_PROCESSED / "test_features.csv", index=False)

    # .to_numpy(dtype=...) forces plain numpy arrays: pandas 3.x backs string
    # columns with PyArrow by default, and sklearn's fancy-indexing in
    # train_test_split does not support ArrowStringArray.
    def to_xy(df):
        return (
            df[FEATURE_NAMES].to_numpy(dtype=np.float64),
            df["label"].to_numpy(dtype=object),
        )

    X_val, y_val = to_xy(val_features)
    X_test, y_test = to_xy(test_features)

    logger.info("=== Training WITHOUT augmentation (%d images) ===", len(train_features_noaug))
    X_train_noaug, y_train_noaug = to_xy(train_features_noaug)
    results_noaug, candidates_noaug, scaler_noaug, best_noaug = _fit_and_select(
        X_train_noaug, y_train_noaug, X_val, y_val
    )

    logger.info("=== Training WITH augmentation (%d images, %dx variants) ===",
                len(train_features_aug), args.augment_variants)
    X_train_aug, y_train_aug = to_xy(train_features_aug)
    results_aug, candidates_aug, scaler_aug, best_aug = _fit_and_select(
        X_train_aug, y_train_aug, X_val, y_val
    )

    augmentation_comparison = {
        "without_augmentation": {
            "n_train_images": int(len(train_features_noaug)),
            "best_model": best_noaug,
            "val_macro_f1": results_noaug[best_noaug]["macro_f1"],
            "val_accuracy": results_noaug[best_noaug]["accuracy"],
        },
        "with_augmentation": {
            "n_train_images": int(len(train_features_aug)),
            "augment_variants_per_image": args.augment_variants,
            "best_model": best_aug,
            "val_macro_f1": results_aug[best_aug]["macro_f1"],
            "val_accuracy": results_aug[best_aug]["accuracy"],
        },
    }
    logger.info(
        "Augmentation effect on val macro_f1: %.4f -> %.4f",
        results_noaug[best_noaug]["macro_f1"],
        results_aug[best_aug]["macro_f1"],
    )

    # Use whichever configuration the validation split actually prefers —
    # never hardcode "augmented is better", decide from the measured numbers.
    use_augmented = (not args.no_augment) and (
        results_aug[best_aug]["macro_f1"] >= results_noaug[best_noaug]["macro_f1"]
    )
    if use_augmented:
        chosen_label = "with_augmentation"
        results, candidates, scaler, best_name = results_aug, candidates_aug, scaler_aug, best_aug
    else:
        chosen_label = "without_augmentation"
        results, candidates, scaler, best_name = results_noaug, candidates_noaug, scaler_noaug, best_noaug
    logger.info("Selected configuration for deployment: %s (%s)", chosen_label, best_name)

    best_model = candidates[best_name]
    X_test_s = scaler.transform(X_test)
    test_preds = best_model.predict(X_test_s)
    test_metrics = compute_metrics(y_test, test_preds, BRAIN_TUMOR_CLASSES)

    print("\n=== Validation results, WITHOUT augmentation (all candidates) ===")
    for name, m in results_noaug.items():
        print(f"\n[{name}]")
        print(format_metrics_summary(m))

    print("\n=== Validation results, WITH augmentation (all candidates) ===")
    for name, m in results_aug.items():
        print(f"\n[{name}]")
        print(format_metrics_summary(m))

    print(f"\n=== Held-out Testing split results ({chosen_label}: {best_name}) ===")
    print(format_metrics_summary(test_metrics))

    EXPERIMENTS_RESULTS.mkdir(parents=True, exist_ok=True)
    with open(EXPERIMENTS_RESULTS / "validation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(EXPERIMENTS_RESULTS / "validation_results_no_augmentation.json", "w") as f:
        json.dump(results_noaug, f, indent=2)
    with open(EXPERIMENTS_RESULTS / "validation_results_with_augmentation.json", "w") as f:
        json.dump(results_aug, f, indent=2)
    with open(EXPERIMENTS_RESULTS / "augmentation_comparison.json", "w") as f:
        json.dump(augmentation_comparison, f, indent=2)
    with open(EXPERIMENTS_RESULTS / "test_results.json", "w") as f:
        json.dump({"model": best_name, "configuration": chosen_label, **test_metrics}, f, indent=2)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODELS_DIR / "tumor_classifier.joblib")
    joblib.dump(scaler, MODELS_DIR / "feature_scaler.joblib")
    with open(MODELS_DIR / "model_metadata.json", "w") as f:
        json.dump(
            {
                "model_name": best_name,
                "training_configuration": chosen_label,
                "feature_names": FEATURE_NAMES,
                "classes": BRAIN_TUMOR_CLASSES,
                "task": "educational_existing_tumor_classification",
                "NOT": "future_tumor_risk_prediction",
                "scikit_learn_version": sklearn.__version__,
            },
            f,
            indent=2,
        )
    logger.info("Saved model artifacts to %s", MODELS_DIR)


if __name__ == "__main__":
    main()
