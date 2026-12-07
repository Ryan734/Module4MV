
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split

from src.schema import select_approved_features
from src.train import scores

# 1. Load the saved results
with open("outputs/metrics.json") as file:
    results = json.load(file)

print("=== VALIDATION MODEL COMPARISON ===")

for name, model in results["validation_models"].items():
    print(f"\nModel: {name}")
    for metric in [
        "accuracy", "precision", "recall",
        "f1", "f2", "average_precision",
        "roc_auc", "tp", "fp", "tn", "fn"
    ]:
        print(f"  {metric}: {model[metric]:.4f}")

print("\n=== SELECTED MODEL ===")
print(results["selected_model"])

print("\n=== SELECTED THRESHOLD ===")
print(results["selected_threshold"])

# 2. Examine actual final test results
test = results["final_holdout_test"]

print("\n=== FINAL TEST RESULTS ===")

for metric in [
    "accuracy", "precision", "recall",
    "f1", "f2", "average_precision",
    "roc_auc", "tp", "fp", "tn", "fn"
]:
    print(f"{metric}: {test[metric]:.4f}")

# 3. Calculate hypothetical business costs
missed_failure_cost = 5000
false_alert_cost = 150

cost = (
    test["fn"] * missed_failure_cost
    + test["fp"] * false_alert_cost
)

print("\n=== ILLUSTRATIVE BUSINESS COST ===")
print("Missed failures:", test["fn"])
print("False alerts:", test["fp"])
print(f"Hypothetical cost: £{cost:,.2f}")

# 4. Recreate the same dataset split
df = pd.read_csv("data/raw/ai4i2020.csv")
X = select_approved_features(df)
y = df["Machine failure"].astype(int)

X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.15,
    stratify=y, random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.15 / 0.85,
    stratify=y_dev, random_state=42
)

# 5. Load the previously trained model
artifact = joblib.load("models/ai4i_model.joblib")
model = artifact["pipeline"]

# Generate predictions for VALIDATION data only
val_probabilities = model.predict_proba(X_val)[:, 1]

# 6. Compare thresholds around the selected value
thresholds = [
    0.25, 0.30,
    float(results["selected_threshold"]),
    0.40, 0.45
]

print("\n=== VALIDATION THRESHOLD COMPARISON ===")

print(
    f"{'Threshold':<12}"
    f"{'Precision':<12}"
    f"{'Recall':<12}"
    f"{'F2':<10}"
    f"{'FP':<8}"
    f"{'FN':<8}"
    f"{'Cost (£)':<12}"
)

for threshold in thresholds:
    m = scores(y_val, val_probabilities, threshold)

    decision_cost = (
        m["fn"] * missed_failure_cost
        + m["fp"] * false_alert_cost
    )

    print(
        f"{threshold:<12.2f}"
        f"{m['precision']:<12.4f}"
        f"{m['recall']:<12.4f}"
        f"{m['f2']:<10.4f}"
        f"{m['fp']:<8}"
        f"{m['fn']:<8}"
        f"{decision_cost:<12,.2f}"
    )

print("\n=== STEP 8 REVIEW COMPLETE ===")
