
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Prediction")
st.write(
    "Predict whether a customer is likely to stay or leave."
)

# ==========================================
# 2. MODEL AND THRESHOLD PATH
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "churn_pipeline.joblib"
)

THRESHOLD_PATH = os.path.join(
    BASE_DIR, "models", "churn_threshold.joblib"
)

# ==========================================
# 3. LOAD MODEL AND THRESHOLD
# ==========================================

@st.cache_resource
def load_artifacts():

    model = joblib.load(MODEL_PATH)
    threshold = joblib.load(THRESHOLD_PATH)

    return model, float(threshold)


if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

if not os.path.exists(THRESHOLD_PATH):
    st.error(f"Threshold file not found: {THRESHOLD_PATH}")
    st.stop()

try:
    model, threshold = load_artifacts()

    st.success("Model and Churn Threshold Loaded Successfully!")

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


# ==========================================
# 4. CUSTOMER INPUT
# ==========================================

st.subheader("Enter Customer Details")

col1, col2 = st.columns(2)

with col1:

    gender = st.selectbox(
        "Gender", ["Male", "Female"]
    )

    SeniorCitizen = st.selectbox(
        "Senior Citizen", [0, 1]
    )

    Partner = st.selectbox(
        "Partner", ["Yes", "No"]
    )

    Dependents = st.selectbox(
        "Dependents", ["Yes", "No"]
    )

    tenure = st.number_input(
        "Tenure (Months)",
        min_value=0,
        max_value=100,
        value=12
    )

    PhoneService = st.selectbox(
        "Phone Service", ["Yes", "No"]
    )

    MultipleLines = st.selectbox(
        "Multiple Lines",
        ["Yes", "No", "No phone service"]
    )

    InternetService = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    OnlineSecurity = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )

    OnlineBackup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )


with col2:

    DeviceProtection = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )

    TechSupport = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )

    StreamingTV = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )

    StreamingMovies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )

    Contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    PaperlessBilling = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

    PaymentMethod = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    MonthlyCharges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0
    )

    TotalCharges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=840.0
    )


# ==========================================
# 5. PREDICTION USING PIPELINE + THRESHOLD
# ==========================================

if st.button("Predict Customer Churn"):

    input_data = pd.DataFrame([{

        "gender": gender,
        "SeniorCitizen": SeniorCitizen,
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": tenure,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges

    }])

    try:

        # Get churn probability from pipeline
        classes = list(model.classes_)
        churn_class = next(
            (c for c in classes if str(c).strip().lower() in ["1", "yes", "true"]),
            None
        )

        if churn_class is None:
            st.error("Churn class not found in model classes.")
            st.stop()

        churn_index = classes.index(churn_class)

        probabilities = model.predict_proba(input_data)[0]

        churn_probability = probabilities[churn_index]

        # Apply saved threshold
        if churn_probability >= threshold:

            st.error("⚠️ Customer is likely to CHURN")

        else:

            st.success("✅ Customer is likely to STAY")

        # Display results
        st.subheader("Prediction Results")

        st.metric(
            "Churn Probability",
            f"{churn_probability * 100:.2f}%"
        )

        st.metric(
            "Churn Threshold",
            f"{threshold:.2f}"
        )

        st.progress(
            float(np.clip(churn_probability, 0, 1))
        )

        st.write(
            "Prediction is based on your trained ML pipeline "
            "and saved churn threshold."
        )

    except Exception as e:

        st.error(f"Prediction Error: {e}")
