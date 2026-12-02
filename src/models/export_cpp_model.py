"""Export the trained scikit-learn RandomForest + StandardScaler to a plain
text format the C++ inference port (cpp/) can read without any JSON/ML
library dependency.

This exists because "port to C++" for a Random Forest means porting
INFERENCE, not training: the trees are already fit by scikit-learn here, in
Python, on the real dataset; the C++ program only re-implements prediction
(walking the same trees) and the shared preprocessing/feature-extraction
math, and is verified against this Python pipeline's own outputs (see
cpp/README.md and tests/test_cpp_parity.py). Re-implementing CART training
in C++ under this deadline would not be verifiable in the time available
and is explicitly out of scope.

Usage:
    python -m src.models.export_cpp_model
"""
import json

import joblib
import numpy as np

from src.data.feature_extraction import FEATURE_NAMES
from src.utils.config import BRAIN_TUMOR_CLASSES, MODELS_DIR, PROJECT_ROOT

CPP_MODEL_DIR = PROJECT_ROOT / "cpp" / "model"


def export_tree(tree) -> dict:
    t = tree.tree_
    return {
        "feature": t.feature.tolist(),
        "threshold": t.threshold.tolist(),
        "children_left": t.children_left.tolist(),
        "children_right": t.children_right.tolist(),
        # value[node][0][class] = weighted sample count per class at that node
        "value": [row[0].tolist() for row in t.value],
    }


def main():
    model = joblib.load(MODELS_DIR / "tumor_classifier.joblib")
    scaler = joblib.load(MODELS_DIR / "feature_scaler.joblib")
    with open(MODELS_DIR / "model_metadata.json") as f:
        metadata = json.load(f)

    if metadata["model_name"] != "random_forest":
        raise SystemExit(
            f"Deployed model is '{metadata['model_name']}', not random_forest. "
            "The C++ port only implements Random Forest inference; re-run "
            "src.models.train so random_forest is selected, or extend "
            "cpp/ to support this model type before exporting."
        )

    CPP_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    export = {
        "feature_names": FEATURE_NAMES,
        "classes": list(model.classes_),
        "n_estimators": len(model.estimators_),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "trees": [export_tree(est) for est in model.estimators_],
    }

    out_path = CPP_MODEL_DIR / "random_forest_model.json"
    with open(out_path, "w") as f:
        json.dump(export, f)

    print(f"Exported {len(model.estimators_)} trees, {len(FEATURE_NAMES)} features, "
          f"{len(model.classes_)} classes -> {out_path}")

    # Also dump a handful of real validation images' feature vectors + the
    # Python model's predictions, so the C++ port can be checked for
    # numerical parity against ground truth from THIS run, not invented
    # expected values.
    import pandas as pd
    from src.utils.config import DATA_PROCESSED

    val_path = DATA_PROCESSED / "val_features.csv"
    if val_path.exists():
        val_df = pd.read_csv(val_path).head(25)
        X = val_df[FEATURE_NAMES].to_numpy(dtype=np.float64)
        X_s = scaler.transform(X)
        proba = model.predict_proba(X_s)
        preds = model.classes_[np.argmax(proba, axis=1)]

        parity_rows = []
        for i in range(len(val_df)):
            parity_rows.append(
                {
                    "features": {name: float(val_df.iloc[i][name]) for name in FEATURE_NAMES},
                    "true_label": val_df.iloc[i]["label"],
                    "python_predicted_label": str(preds[i]),
                    "python_class_probabilities": {
                        cls: float(p) for cls, p in zip(model.classes_, proba[i])
                    },
                }
            )
        parity_path = CPP_MODEL_DIR / "parity_check_cases.json"
        with open(parity_path, "w") as f:
            json.dump(parity_rows, f, indent=2)
        print(f"Wrote {len(parity_rows)} parity-check cases -> {parity_path}")
    else:
        print("No val_features.csv found yet; run src.models.train first for parity cases.")


if __name__ == "__main__":
    main()
