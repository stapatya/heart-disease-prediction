
import os
import requests
import streamlit as st


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Heart Disease Risk Prediction",
    page_icon="❤️",
    layout="wide"
)


# ---------------- CUSTOM STYLING ----------------

st.markdown("""
<style>
    .main-title {
        font-size: 34px;
        font-weight: 700;
        color: #E63946;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 16px;
        color: #9CA3AF;
        margin-bottom: 25px;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        width: 100%;
        height: 48px;
        background-color: #E63946;
        color: white;
        font-size: 17px;
        font-weight: 600;
        border-radius: 8px;
        border: none;
    }

    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        background-color: #C92A36;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">❤️ Heart Disease Risk Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Enter patient health information to receive an educational machine-learning prediction.</div>',
    unsafe_allow_html=True
)

st.divider()


# ---------------- DROPDOWN MAPPINGS ----------------

sex_options = {
    "Female": 0,
    "Male": 1
}

cp_options = {
    "Typical Angina": 1,
    "Atypical Angina": 2,
    "Non-anginal Pain": 3,
    "Asymptomatic": 4
}

fbs_options = {
    "No (120 mg/dL or below)": 0,
    "Yes (Above 120 mg/dL)": 1
}

restecg_options = {
    "Normal": 0,
    "ST-T Wave Abnormality": 1,
    "Probable or Definite LVH": 2
}

exang_options = {
    "No": 0,
    "Yes": 1
}

slope_options = {
    "Upsloping": 1,
    "Flat": 2,
    "Downsloping": 3
}

thal_options = {
    "Normal": 3,
    "Fixed Defect": 6,
    "Reversible Defect": 7
}


# ---------------- INPUT FORM ----------------

with st.form("prediction_form"):

    col1, col2, col3 = st.columns(3, gap="large")

    # -------- COLUMN 1: PERSONAL DETAILS --------

    with col1:

        st.subheader("👤 Personal Details")

        age = st.number_input(
            "Age (years)",
            min_value=18,
            max_value=100,
            value=45
        )

        sex_label = st.selectbox(
            "Sex",
            list(sex_options.keys())
        )

        cp_label = st.selectbox(
            "Chest Pain Type",
            list(cp_options.keys())
        )

        fbs_label = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dL?",
            list(fbs_options.keys())
        )


    # -------- COLUMN 2: MEDICAL MEASUREMENTS --------

    with col2:

        st.subheader("🩺 Medical Measurements")

        trestbps = st.number_input(
            "Resting Blood Pressure (mmHg)",
            min_value=80,
            max_value=250,
            value=120
        )

        chol = st.number_input(
            "Serum Cholesterol (mg/dL)",
            min_value=100,
            max_value=600,
            value=200
        )

        thalach = st.number_input(
            "Maximum Heart Rate (bpm)",
            min_value=60,
            max_value=220,
            value=150
        )

        oldpeak = st.number_input(
            "ST Depression / Oldpeak (mm)",
            min_value=0.0,
            max_value=10.0,
            value=1.0,
            step=0.1
        )


    # -------- COLUMN 3: TEST RESULTS --------

    with col3:

        st.subheader("🔬 Test Results")

        restecg_label = st.selectbox(
            "Resting ECG Result",
            list(restecg_options.keys())
        )

        exang_label = st.selectbox(
            "Exercise-Induced Angina",
            list(exang_options.keys())
        )

        slope_label = st.selectbox(
            "ST Segment Slope",
            list(slope_options.keys())
        )

        ca = st.selectbox(
            "Number of Major Vessels (0–3)",
            [0, 1, 2, 3]
        )

        thal_label = st.selectbox(
            "Thalassemia Test Result",
            list(thal_options.keys())
        )


    st.divider()

    submit = st.form_submit_button("❤️ Predict Heart Disease Risk")


# ---------------- PREDICTION ----------------

if submit:

    # Convert descriptive selections into dataset codes

    patient_data = {
        "age": age,
        "sex": sex_options[sex_label],
        "cp": cp_options[cp_label],
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs_options[fbs_label],
        "restecg": restecg_options[restecg_label],
        "thalach": thalach,
        "exang": exang_options[exang_label],
        "oldpeak": oldpeak,
        "slope": slope_options[slope_label],
        "ca": ca,
        "thal": thal_options[thal_label]
    }

    st.subheader("Prediction Result")

    try:

        api_url = os.getenv(
            "API_URL",
            "http://127.0.0.1:8000"
        )

        response = requests.post(
            api_url + "/predict",
            json=patient_data,
            timeout=10
        )

        if response.status_code == 200:

            result = response.json()

            if result["prediction"] == 1:

                st.warning(
                    "⚠️ Higher-risk class predicted by the model."
                )

            else:

                st.success(
                    "✅ Lower-risk class predicted by the model."
                )

            st.caption(
                "This is an educational machine-learning prediction, "
                "not a medical diagnosis. Consult a qualified healthcare "
                "professional for medical advice."
            )

        else:

            st.error(
                f"API Error: {response.text}"
            )

    except requests.exceptions.RequestException:

        st.error(
            "Could not connect to the prediction API. "
            "Please make sure FastAPI is running."
        )


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Heart Disease Risk Prediction | Machine Learning Project | "
    "Random Forest Model"
)
