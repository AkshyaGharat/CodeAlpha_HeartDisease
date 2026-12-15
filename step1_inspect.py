import pandas as pd

# Update the filename if your downloaded CSV has a different name
file_path = "heart_disease_uci.csv"
df = pd.read_csv(file_path)

print("Shape (rows, columns):", df.shape)
print("\nColumn names:")
print(df.columns.tolist())

print("\nMissing values per column:")
print(df.isnull().sum())

print("\nData types:")
print(df.dtypes)

print("\nFirst 5 rows:")
print(df.head())