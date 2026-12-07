"""Additional software-engineering tests using synthetic test fixtures only."""

import joblib
import numpy as np
import pandas as pd
import pytest

from src.predict import predict
from src.schema import FEATURES, validate_prediction_row, validate_training_frame
from src.train import make_candidates

GOOD = {
    "Type": "L",
    "Air temperature [K]": 300.0,
    "Process temperature [K]": 310.0,
    "Rotational speed [rpm]": 1500,
    "Torque [Nm]": 42.0,
    "Tool wear [min]": 160,
}


def example_csv_frame():
    """Two synthetic rows with all 14 expected original CSV columns."""
    row = {
        "UDI": 1,
        "Product ID": "L00001",
        **GOOD,
        "Machine failure": 0,
        "TWF": 0, "HDF": 0, "PWF": 0, "OSF": 0, "RNF": 0,
    }
    other = {**row, "UDI": 2, "Product ID": "L00002", "Machine failure": 1}
    return pd.DataFrame([row, other])


@pytest.mark.parametrize("missing_column", ["Machine failure", "Torque [Nm]"])
def test_training_rejects_required_column_missing(missing_column):
    bad = example_csv_frame().drop(columns=[missing_column])
    with pytest.raises(ValueError, match="Missing expected UCI columns"):
        validate_training_frame(bad)


def test_duplicate_udi_rejected():
    bad = example_csv_frame()
    bad.loc[1, "UDI"] = bad.loc[0, "UDI"]
    with pytest.raises(ValueError, match="Duplicated UDI"):
        validate_training_frame(bad)


def test_celsius_input_rejected_in_kelvin_field():
    bad = {**GOOD, "Air temperature [K]": 27.0}  # Celsius entered by mistake
    with pytest.raises(ValueError, match="plausible Kelvin"):
        validate_prediction_row(bad)


def small_model_training_data():
    """Synthetic labelled examples, unrelated to the official UCI dataset."""
    rows = []
    for i in range(10):
        rows.append({
            "Type": ["L", "M", "H"][i % 3],
            "Air temperature [K]": 298 + 0.4 * i,
            "Process temperature [K]": 308 + 0.4 * i,
            "Rotational speed [rpm]": 1400 + 40 * i,
            "Torque [Nm]": 30 + 4 * i,
            "Tool wear [min]": 10 + 20 * i,
        })
    return pd.DataFrame(rows), pd.Series([0, 0, 1, 0, 1, 0, 1, 0, 1, 1])


def test_pipeline_imputes_missing_numeric_value_using_training_median():
    X_train, y_train = small_model_training_data()
    X_train.loc[0, "Torque [Nm]"] = np.nan  # fault injected into synthetic training copy
    pipe = make_candidates()["logistic"]
    pipe.fit(X_train, y_train)

    numeric = pipe.named_steps["prep"].named_transformers_["numeric"]
    from src.schema import NUMERIC
    torque_index = NUMERIC.index("Torque [Nm]")
    expected_median = float(X_train["Torque [Nm]"].median())
    assert numeric.named_steps["impute"].statistics_[torque_index] == expected_median

    validation = X_train.iloc[[1]].copy()
    validation.loc[validation.index[0], "Torque [Nm]"] = np.nan
    probabilities = pipe.predict_proba(validation)
    assert probabilities.shape == (1, 2)
    assert np.isfinite(probabilities).all()


def test_saved_model_uses_feature_order_and_repeats_score(tmp_path):
    X_train, y_train = small_model_training_data()
    pipe = make_candidates()["logistic"]
    pipe.fit(X_train, y_train)
    saved_model = tmp_path / "synthetic_test_model.joblib"
    joblib.dump({"pipeline": pipe, "threshold": 0.35, "model_name": "logistic"}, saved_model)

    first = predict(GOOD, model_path=saved_model)
    shuffled_input = dict(reversed(list(GOOD.items())))
    second = predict(shuffled_input, model_path=saved_model)

    assert list(validate_prediction_row(shuffled_input).columns) == FEATURES
    assert first == second
    assert 0 <= first["score"] <= 1
