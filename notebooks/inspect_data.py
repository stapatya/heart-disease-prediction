
import pandas as pd  # type: ignore
from pathlib import Path

# Dataset location
data_path = (
    Path(__file__).resolve().parents[1]
    / "dataset"
    / "processed.cleveland.data"
)

# Column names
columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]

# Load dataset
df = pd.read_csv(
    data_path,
    header=None,
    names=columns,
    na_values="?"
)

# Inspect dataset
print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTarget Distribution:")
print(df["target"].value_counts().sort_index())
