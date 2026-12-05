"""Dataset schema, leakage prevention and inference-time validation."""
from __future__ import annotations
import math
import pandas as pd

NUMERIC = [
    "Air temperature [K]", "Process temperature [K]",
    "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
]
FEATURES = ["Type", *NUMERIC]
TARGET = "Machine failure"
LEAKAGE = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]
EXPECTED = set(FEATURES + [TARGET] + LEAKAGE)


def validate_training_frame(frame: pd.DataFrame) -> None:
    missing = EXPECTED.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing expected UCI columns: {sorted(missing)}")
    if len(frame) == 0:
        raise ValueError("Empty dataset")
    if frame[TARGET].isna().any() or not set(frame[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Target must contain only binary 0/1 labels without nulls")
    if frame["UDI"].duplicated().any():
        raise ValueError("Duplicated UDI: investigate source before continuing")


def select_approved_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Select only features that could be available at inference time."""
    missing = set(FEATURES).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing input features: {sorted(missing)}")
    return frame.loc[:, FEATURES].copy()


def validate_prediction_row(values: dict) -> pd.DataFrame:
    """Strict input validation for the user-facing demonstration CLI."""
    if set(values) != set(FEATURES):
        raise ValueError(f"Expected exactly {FEATURES}; received {sorted(values)}")
    if values["Type"] not in ("L", "M", "H"):
        raise ValueError("Type must be L, M or H")
    clean = {"Type": values["Type"]}
    for key in NUMERIC:
        try:
            x = float(values[key])
        except (ValueError, TypeError):
            raise ValueError(f"{key} must be numeric") from None
        if not math.isfinite(x):
            raise ValueError(f"{key} must be finite")
        clean[key] = x
    # Broad sanity checks, not empirical machine safety limits.
    if not (200 <= clean["Air temperature [K]"] <= 400):
        raise ValueError("Air temperature must be plausible Kelvin (200..400)")
    if not (200 <= clean["Process temperature [K]"] <= 400):
        raise ValueError("Process temperature must be plausible Kelvin (200..400)")
    if clean["Rotational speed [rpm]"] <= 0:
        raise ValueError("Rotational speed must be positive")
    if clean["Torque [Nm]"] < 0 or clean["Tool wear [min]"] < 0:
        raise ValueError("Torque and tool wear cannot be negative")
    return pd.DataFrame([clean], columns=FEATURES)
