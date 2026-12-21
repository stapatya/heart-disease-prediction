
import pandas as pd
from pathlib import Path

# 1. Dataset location
data_path = (
    Path(__file__).resolve().parents[0]
    / "dataset"
    / "processed.cleveland.data"
)

# 2. Column names
columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]

# 3. Load dataset
df = pd.read_csv(
    data_path,
    header=None,
    names=columns,
    na_values="?"
)

print("Original Dataset Shape:", df.shape)

# 4. Check missing values
print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

# 5. Handle missing values using mode
for col in ["ca", "thal"]:
    df[col] = df[col].fillna(df[col].mode()[0])

# 6. Remove duplicate rows
print("\nDuplicate Rows:", df.duplicated().sum())
df = df.drop_duplicates()

# 7. Convert data types
df = df.astype({
    "age": int,
    "sex": int,
    "cp": int,
    "fbs": int,
    "restecg": int,
    "exang": int,
    "slope": int,
    "ca": int,
    "thal": int,
    "target": int
})

# 8. Separate features and target
X = df.drop("target", axis=1)
y = df["target"]

# 9. Save cleaned dataset
output_path = (
    Path(__file__).resolve().parents[0]
    / "dataset"
    / "cleaned_heart.csv"
)

df.to_csv(output_path, index=False)

# 10. Final report
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nCleaned Dataset Shape:", df.shape)
print("\nFeature Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nData Cleaning Completed Successfully!")


# Step 8: Separate features and target

X = df.drop("target", axis=1)
y = df["target"]

# Step 9: Split dataset

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# Step 10: Feature Scaling

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nPreprocessing Completed Successfully!")
