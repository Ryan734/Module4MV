
import pandas as pd
from sklearn.model_selection import train_test_split

from src.schema import select_approved_features

# STEP 1: Load the original dataset
df = pd.read_csv("data/raw/ai4i2020.csv")

# STEP 2: Select approved inputs and target
X = select_approved_features(df)
y = df["Machine failure"].astype(int)

# STEP 3: Reserve 15% for the final test set
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.15,
    stratify=y,
    random_state=42
)

# STEP 4: Split the remaining data
# This produces 70% training and 15% validation overall
X_train, X_val, y_train, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=0.15 / 0.85,
    stratify=y_dev,
    random_state=42
)

# STEP 5: Print dataset sizes
print("=== DATASET SPLIT SIZES ===")

print("Training observations:", len(X_train))
print("Validation observations:", len(X_val))
print("Testing observations:", len(X_test))

# STEP 6: Print failure counts
print("\n=== MACHINE FAILURE COUNTS ===")

for name, labels in [
    ("Training", y_train),
    ("Validation", y_val),
    ("Testing", y_test)
]:
    counts = labels.value_counts().reindex(
        [0, 1], fill_value=0
    )
    print(f"\n{name}:")
    print("No failure:", counts[0])
    print("Failure:", counts[1])
    print("Failure percentage:", round(labels.mean() * 100, 2))

# STEP 7: Check that each observation is in one set only
train_ids = set(X_train.index)
val_ids = set(X_val.index)
test_ids = set(X_test.index)

assert train_ids.isdisjoint(val_ids)
assert train_ids.isdisjoint(test_ids)
assert val_ids.isdisjoint(test_ids)

# STEP 8: Check all original observations are included
assert len(X_train) + len(X_val) + len(X_test) == len(df)

assert train_ids | val_ids | test_ids == set(df.index)

# STEP 9: Verify class representation
assert y_train.sum() > 0
assert y_val.sum() > 0
assert y_test.sum() > 0

print("\n=== SPLIT VERIFICATION ===")
print("PASS: No overlapping observations.")
print("PASS: All original observations accounted for.")
print("PASS: Failures represented in all three datasets.")

print("\n=== STEP 6 COMPLETE ===")
