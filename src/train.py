"""Run the UCI AI4I 2020 model comparison without test-set selection leakage.

Usage: python -m src.train --csv data/raw/ai4i2020.csv
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    fbeta_score, precision_score, recall_score, roc_auc_score,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .schema import FEATURES, NUMERIC, TARGET, validate_training_frame, select_approved_features

SEED = 42

def make_preprocessor():
    numerical = Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("numeric", numerical, NUMERIC),
                              ("category", categorical, ["Type"])])


def make_candidates():
    algorithms = {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic": LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED),
        "random_forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                                 max_depth=12, class_weight="balanced_subsample",
                                                 n_jobs=-1, random_state=SEED),
    }
    return {name: Pipeline([("prep", make_preprocessor()), ("model", algorithm)])
            for name, algorithm in algorithms.items()}


def scores(y_true, probabilities, threshold):
    predicted = (np.asarray(probabilities) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold), "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "f2": float(fbeta_score(y_true, predicted, beta=2, zero_division=0)),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "illustrative_cost_gbp": int(fn * 5000 + fp * 150),
    }


def threshold_on_validation(y_true, probabilities):
    # Choose on validation ONLY. Coarse grid reduces optimising to accidental detail.
    thresholds = np.arange(0.05, 0.951, 0.05)
    ranked = [(fbeta_score(y_true, np.asarray(probabilities) >= t, beta=2, zero_division=0), t)
              for t in thresholds]
    # Tie-break toward higher threshold to avoid unnecessary alerts.
    return float(max(ranked)[1])


def run(csv_path: Path, output: Path, model_dir: Path):
    frame = pd.read_csv(csv_path)
    validate_training_frame(frame)
    X = select_approved_features(frame)
    y = frame[TARGET].astype(int)
    output.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    audit = {
        "rows": int(len(frame)), "columns": list(frame.columns),
        "class_counts": {str(k): int(v) for k, v in y.value_counts().items()},
        "missing_values": {k: int(v) for k,v in frame.isna().sum().items()},
        "exact_duplicate_rows": int(frame.duplicated().sum()),
        "excluded_from_model": [c for c in frame if c not in FEATURES],
    }
    (output / "data_audit.json").write_text(json.dumps(audit, indent=2))

    # First reserve untouched holdout, then reserve validation from remaining 85%.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.15/0.85, stratify=y_dev, random_state=SEED)

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    candidates = make_candidates()
    validation = {}
    for name, pipe in candidates.items():
        ap_cv = cross_val_score(pipe, X_train, y_train, cv=cv,
                                scoring="average_precision", n_jobs=1)
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_val)[:, 1]
        threshold = threshold_on_validation(y_val, prob) if name != "dummy" else 0.5
        validation[name] = {
            **scores(y_val, prob, threshold),
            "cv_train_average_precision_mean": float(ap_cv.mean()),
            "cv_train_average_precision_std": float(ap_cv.std()),
        }

    # Select by validation average precision; never inspect test for model selection.
    winner = max(validation, key=lambda name: validation[name]["average_precision"])
    chosen = candidates[winner]  # Already trained on X_train only.
    chosen_threshold = validation[winner]["threshold"]
    test_prob = chosen.predict_proba(X_test)[:, 1]
    test = scores(y_test, test_prob, chosen_threshold)

    # Saved artefact is a dict, including fitted preprocessing, model and threshold.
    artifact = {"pipeline": chosen, "threshold": chosen_threshold,
                "approved_features": FEATURES, "model_name": winner,
                "dataset": "UCI AI4I 2020", "seed": SEED}
    joblib.dump(artifact, model_dir / "ai4i_model.joblib")
    result = {
        "important": "VALIDATION chooses the model/threshold; TEST evaluates chosen model once",
        "split_sizes": {"train": len(y_train), "validation": len(y_val), "test": len(y_test)},
        "split_positive_counts": {"train": int(y_train.sum()),
                                  "validation": int(y_val.sum()), "test": int(y_test.sum())},
        "validation_models": validation,
        "selected_model": winner,
        "selected_threshold": chosen_threshold,
        "final_holdout_test": test,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2))
    ConfusionMatrixDisplay.from_predictions(y_test, test_prob >= chosen_threshold,
                                             labels=[0, 1], values_format="d", cmap="Blues")
    plt.title("Untouched test set: selected model")
    plt.tight_layout()
    plt.savefig(output / "test_confusion_matrix.png", dpi=180)
    plt.close()
    print(json.dumps(result, indent=2))
    print("Saved outputs/metrics.json, outputs/test_confusion_matrix.png and models/ai4i_model.joblib")
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path("data/raw/ai4i2020.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args()
    run(args.csv, args.output, args.models)
