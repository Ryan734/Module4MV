import numpy as np
import pandas as pd
import pytest
from src.schema import FEATURES, TARGET, LEAKAGE, select_approved_features, validate_prediction_row
from src.train import scores

GOOD = {
    "Type": "L", "Air temperature [K]": 300,
    "Process temperature [K]": 310, "Rotational speed [rpm]": 1500,
    "Torque [Nm]": 42, "Tool wear [min]": 160,
}

def test_valid_prediction_schema():
    frame = validate_prediction_row(GOOD)
    assert list(frame.columns) == FEATURES
    assert frame.iloc[0]["Type"] == "L"

@pytest.mark.parametrize("change", [
    {"Type": "Z"}, {"Air temperature [K]": 25},
    {"Rotational speed [rpm]": -10}, {"Torque [Nm]": -1},
    {"Process temperature [K]": float("nan")},
])
def test_rejects_bad_input(change):
    with pytest.raises(ValueError):
        validate_prediction_row({**GOOD, **change})

def test_missing_feature_rejected():
    data = dict(GOOD)
    del data["Type"]
    with pytest.raises(ValueError):
        validate_prediction_row(data)

def test_no_leakage_features_selected():
    frame = pd.DataFrame([{**GOOD, TARGET: 1, **{col: 0 for col in LEAKAGE}}])
    assert list(select_approved_features(frame).columns) == FEATURES
    assert TARGET not in select_approved_features(frame)
    for col in LEAKAGE:
        assert col not in select_approved_features(frame)

def test_metric_counts_hand_check():
    m = scores(np.array([0, 0, 1, 1]), np.array([.1, .9, .8, .2]), 0.5)
    assert [m[key] for key in ["tn", "fp", "fn", "tp"]] == [1, 1, 1, 1]
    assert m["recall"] == 0.5
    assert m["illustrative_cost_gbp"] == 5150
