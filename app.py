import os
import streamlit as st
import requests

st.set_page_config(
    page_title="Heart Disease Risk Prediction",
    page_icon="❤️",
    layout="centered"
)

st.title("❤️ Heart Disease Risk Prediction")
st.write("Enter the patient's health details to get an educational risk prediction.")

st.divider()

with st.form("prediction_form"):

    st.subheader("Patient Information")

    age = st.number_input("Age", 18, 100, 45)
    sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female (0)" if x == 0 else "Male (1)")

    cp = st.selectbox("Chest Pain Type", [1, 2, 3, 4])
    trestbps = st.number_input("Resting Blood Pressure", 80, 250, 120)
    chol = st.number_input("Cholesterol", 100, 600, 200)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
    restecg = st.selectbox("Resting ECG", [0, 1, 2])
    thalach = st.number_input("Maximum Heart Rate", 60, 220, 150)
    exang = st.selectbox("Exercise Induced Angina", [0, 1])
    oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0, step=0.1)
    slope = st.selectbox("Slope", [1, 2, 3])
    ca = st.selectbox("Number of Major Vessels", [0, 1, 2, 3])
    thal = st.selectbox("Thal", [3, 6, 7])

    submit = st.form_submit_button("Predict Risk")

if submit:

    patient_data = {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }

    try:
        response = requests.post(
            os.getenv("API_URL", "http://127.0.0.1:8000") + "/predict",
            json=patient_data,
            timeout=10
        )

        if response.status_code == 200:
            result = response.json()

            st.subheader("Prediction Result")

            if result["prediction"] == 1:
                st.warning("Higher risk class predicted")
            else:
                st.success("Lower risk class predicted")

            st.caption("This educational model does not provide a medical diagnosis.")

        else:
            st.error(f"API error: {response.text}")

    except requests.exceptions.RequestException:
        st.error("Could not connect to the prediction API. Make sure FastAPI is running.")

st.divider()
st.caption("Machine Learning Project | Random Forest Model")
