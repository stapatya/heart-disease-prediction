
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent

# Load cleaned dataset
df = pd.read_csv(BASE_DIR / "dataset" / "cleaned_heart.csv")

# Separate features and target
X = df.drop(columns=["target"])
y = (df["target"] > 0).astype(int)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Two models only
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
}

results = {}
trained_models = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    results[name] = f1
    trained_models[name] = model

    print("\n------------------------------")
    print(name)
    print("------------------------------")
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision, 3))
    print("Recall:", round(recall, 3))
    print("F1 Score:", round(f1, 3))
    print("Confusion Matrix:\n", confusion_matrix(y_test, predictions))
    print(classification_report(y_test, predictions, zero_division=0))

# Select model with the highest F1 score
best_name = max(results, key=results.get)
best_model = trained_models[best_name]

# Save selected model
model_dir = BASE_DIR / "models"
model_dir.mkdir(exist_ok=True)

joblib.dump(best_model, model_dir / "heart_disease_model.pkl")

print("\nBEST MODEL:", best_name)
print("MODEL SAVED SUCCESSFULLY!")
