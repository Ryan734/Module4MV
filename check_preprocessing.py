
import pandas as pd

from sklearn.model_selection import train_test_split

from src.schema import select_approved_features
from src.train import make_preprocessor

# STEP 1: Load the original dataset
df = pd.read_csv("data/raw/ai4i2020.csv")

# STEP 2: Select only approved inputs
X = select_approved_features(df)
y = df["Machine failure"].astype(int)

# STEP 3: Reproduce the training/validation/test split
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y,
    test_size=0.15,
    stratify=y,
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev,
    test_size=0.15 / 0.85,
    stratify=y_dev,
    random_state=42
)

# STEP 4: Create the preprocessing pipeline
preprocessor = make_preprocessor()

# STEP 5: Fit using TRAINING data ONLY
preprocessor.fit(X_train)

# STEP 6: Transform validation data
X_val_processed = preprocessor.transform(X_val)

# STEP 7: Display the results
print("=== PREPROCESSING VERIFICATION ===")

print("\nTraining shape:", X_train.shape)
print("Validation shape:", X_val.shape)

print("\nOriginal feature names:")
print(X_train.columns.tolist())

print("\nTransformed feature names:")
print(preprocessor.get_feature_names_out().tolist())

print("\nTransformed validation shape:")
print(X_val_processed.shape)

print("\nMissing values in original dataset:")
print(df.isna().sum().sum())

print("\n=== NUMERIC MEDIANS LEARNED FROM TRAINING ===")
numeric_pipeline = preprocessor.named_transformers_["numeric"]
print(numeric_pipeline.named_steps["impute"].statistics_)

print("\n=== DEFENSIVE IMPUTATION TEST ===")

# Deliberately introduce one missing value into a COPY
# of a validation record, not the original CSV.
sample = X_val.head(1).copy()
sample.loc[sample.index[0], "Torque [Nm]"] = float("nan")

processed_sample = preprocessor.transform(sample)

print("Synthetic missing torque handled successfully.")
print("Transformed sample shape:", processed_sample.shape)

print("\n=== STEP 5 COMPLETE ===")
