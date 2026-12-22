# Heart Disease Risk Prediction using Machine Learning

## Project Description

This project predicts heart disease risk using a trained Machine Learning model. It uses a Random Forest Classifier to analyze patient health information and provides predictions through an interactive Streamlit dashboard.

The application uses FastAPI for the backend and Docker for containerization.

## Technologies Used

- Python
- Machine Learning
- Random Forest Classifier
- Pandas
- NumPy
- Scikit-learn
- FastAPI
- Streamlit
- Docker
- GitHub
- AWS

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/stapatya/heart-disease-prediction.git
```

### 2. Open the project folder

```bash
cd heart-disease-prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the FastAPI backend

```bash
python -m uvicorn main:app --reload
```

### 5. Run the Streamlit application

Open another terminal and run:

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Run Using Docker

### Build and run containers

```bash
docker compose up --build
```

Open the application in your browser:

- Frontend: http://localhost:8501
- Backend API: http://localhost:8000/docs

## Machine Learning Model

- Algorithm: Random Forest Classifier
- Dataset: Cleveland Heart Disease Dataset
- Task: Binary Classification

## Disclaimer

This project is developed for educational purposes only. Predictions are not a substitute for professional medical advice or clinical diagnosis.