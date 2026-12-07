
import pandas as pd

# Load the original dataset without modifying it
df = pd.read_csv("data/raw/ai4i2020.csv")

print("\n=== 1. DATASET SHAPE ===")
print(df.shape)

print("\n=== 2. COLUMN NAMES ===")
print(df.columns.tolist())

print("\n=== 3. DATA TYPES AND INFORMATION ===")
df.info()

print("\n=== 4. FIRST FIVE ROWS ===")
print(df.head())

print("\n=== 5. MISSING VALUES ===")
print(df.isna().sum())

print("\n=== 6. EXACT DUPLICATE ROWS ===")
print("Exact duplicates:", df.duplicated().sum())

print("\n=== 7. DUPLICATE MACHINE RECORD IDS ===")
print("Duplicate UDI:", df["UDI"].duplicated().sum())

print("\n=== 8. MACHINE FAILURE COUNTS ===")
print(df["Machine failure"].value_counts())

print("\n=== 9. MACHINE FAILURE PROPORTIONS ===")
print(df["Machine failure"].value_counts(normalize=True))

print("\n=== 10. DESCRIPTIVE STATISTICS ===")
print(df.describe(include="all").to_string())

print("\n=== DATA INSPECTION COMPLETE ===")


