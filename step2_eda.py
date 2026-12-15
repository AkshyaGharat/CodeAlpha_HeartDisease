import pandas as pd

file_path = "heart_disease_uci.csv"
df = pd.read_csv(file_path)

print("=== Target ('num') Distribution ===")
print(df["num"].value_counts(dropna=False).sort_index())

binary_target = (df["num"] > 0).astype(int)
print("\n=== Binary Target (0 = No Disease, 1 = Disease) ===")
print(binary_target.value_counts())
print(binary_target.value_counts(normalize=True).round(4))

print("\n=== Cohort ('dataset') Distribution ===")
print(df["dataset"].value_counts(dropna=False))

num_cols = [c for c in df.select_dtypes(include=["int64", "float64"]).columns if c not in ["id", "num"]]
cat_cols = [c for c in df.select_dtypes(include=["object", "bool"]).columns if c != "dataset"]

print("\n=== Numeric Summary ===")
print(df[num_cols].describe().T[["count", "min", "50%", "mean", "max"]])

print("\n=== Categorical Unique Values ===")
for col in cat_cols:
    print(f"\n{col} ({df[col].nunique(dropna=False)} unique incl. NaN):")
    print(df[col].value_counts(dropna=False).to_dict())