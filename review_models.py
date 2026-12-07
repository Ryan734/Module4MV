
import json
from pathlib import Path

# Load actual saved model results
path = Path("outputs/metrics.json")

with path.open() as file:
    results = json.load(file)

print("\n=== MODEL COMPARISON: VALIDATION DATA ===\n")

print(
    f"{'Model':<18}"
    f"{'CV AP':>10}"
    f"{'Val AP':>10}"
    f"{'Precision':>12}"
    f"{'Recall':>10}"
    f"{'F2':>10}"
)

print("-" * 70)

for name, metrics in results["validation_models"].items():
    print(
        f"{name:<18}"
        f"{metrics['cv_train_average_precision_mean']:>10.4f}"
        f"{metrics['average_precision']:>10.4f}"
        f"{metrics['precision']:>12.4f}"
        f"{metrics['recall']:>10.4f}"
        f"{metrics['f2']:>10.4f}"
    )

print("\n=== SELECTED MODEL ===")
print(results["selected_model"])

print("\n=== SELECTED THRESHOLD ===")
print(results["selected_threshold"])

print("\n=== FINAL HOLDOUT TEST METRICS ===")

test = results["final_holdout_test"]

for metric in [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "f2",
    "average_precision",
    "tp",
    "fp",
    "tn",
    "fn"
]:
    print(f"{metric}: {test[metric]}")

print("\n=== REVIEW COMPLETE ===")
