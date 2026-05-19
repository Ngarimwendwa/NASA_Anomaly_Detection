import pandas as pd

file_path = "NASA Anomaly Detection with SMAP & MSL.csv"

print("--- Loading Data ---")
df = pd.read_csv(file_path)

print(f"\nDataset Shape: {df.shape}")

print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Dataset Info ---")
df.info()

print("\n--- Missing Values ---")
print(df.isnull().sum())

print("\n--- Basic Statistics ---")
print(df.describe())
