
import pandas as pd

# STEP 1: Load the original dataset
df = pd.read_csv("data/raw/ai4i2020.csv")

# STEP 2: Define the six approved input features
features = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

# STEP 3: Separate input features from the target
X = df[features].copy()
y = df["Machine failure"].astype(int)

# STEP 4: Define columns that must not enter X
forbidden_columns = {
    "Machine failure",
    "TWF", "HDF", "PWF", "OSF", "RNF",
    "UDI", "Product ID"
}

# STEP 5: Verify that no forbidden columns are present
assert list(X.columns) == features
assert not forbidden_columns.intersection(X.columns)
assert X.shape[0] == len(y)
assert set(y.unique()).issubset({0, 1})

# STEP 6: Display the results
print("=== APPROVED INPUT FEATURES ===")
print(X.columns.tolist())

print("\n=== INPUT DATASET SHAPE ===")
print(X.shape)

print("\n=== TARGET SHAPE ===")
print(y.shape)

print("\n=== FIRST FIVE INPUT ROWS ===")
print(X.head())

print("\n=== TARGET DISTRIBUTION ===")
print(y.value_counts())

print("\n=== LEAKAGE VERIFICATION ===")
print("PASS: No forbidden columns found.")

print("\n=== STEP 4 COMPLETE ===")
