from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "heart_disease_model.pkl"

model = joblib.load(MODEL_PATH)

app = FastAPI(title="Heart Disease Risk Prediction API")


class HeartData(BaseModel):
    age: int
    sex: int
    cp: int
    trestbps: float
    chol: float
    fbs: int
    restecg: int
    thalach: float
    exang: int
    oldpeak: float
    slope: int
    ca: float
    thal: float


@app.get("/")
def home():
    return {"message": "Heart Disease Prediction API is running"}


@app.post("/predict")
def predict(data: HeartData):
    input_data = pd.DataFrame([data.model_dump()])
    prediction = int(model.predict(input_data)[0])

    return {
        "prediction": prediction,
        "result": "Higher risk class predicted" if prediction == 1 else "Lower risk class predicted",
        "disclaimer": "Educational use only. Not a medical diagnosis."
    }