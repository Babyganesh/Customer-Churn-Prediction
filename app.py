
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Prediction")

st.write(
    "Predict whether customers are likely to stay or leave."
)

# =====================================
# 2. LOAD MODEL AND THRESHOLD
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "churn_pipeline.joblib"
)

THRESHOLD_PATH = os.path.join(
    BASE_DIR, "churn_threshold.joblib"
)

@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)
    threshold = joblib.load(THRESHOLD_PATH)

    return model, float(threshold)


if not os.path.exists(MODEL_PATH):
    st.error("churn_pipeline.joblib file not found!")
    st.stop()

if not os.path.exists(THRESHOLD_PATH):
    st.error("churn_threshold.joblib file not found!")
    st.stop()

try:

    model, threshold = load_model()

    st.success("Model Loaded Successfully!")

except Exception as e:

    st.error(f"Model Loading Error: {e}")
    st.stop()


# =====================================
# 3. CSV FILE UPLOAD
# =====================================

uploaded_file = st.file_uploader(
    "Upload Customer CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    try:

        data = pd.read_csv(uploaded_file)

        st.subheader("Customer Data")

        st.write("Total Customers:", len(data))

        st.dataframe(data.head())

        # =====================================
        # 4. PREDICTION
        # =====================================

        if st.button("Predict Churn"):

            input_data = data.copy()

            # Remove target and ID columns if present
            input_data.drop(
                columns=["customerID", "Churn"],
                errors="ignore",
                inplace=True
            )

            # Replace blank spaces with NaN
            input_data.replace(
                r'^\s*$',
                np.nan,
                regex=True,
                inplace=True
            )

            # Convert numeric columns
            numeric_columns = [
                "SeniorCitizen",
                "tenure",
                "MonthlyCharges",
                "TotalCharges"
            ]

            for col in numeric_columns:

                if col in input_data.columns:

                    input_data[col] = pd.to_numeric(
                        input_data[col],
                        errors="coerce"
                    )

            # Match training feature columns and order
            if hasattr(model, "feature_names_in_"):

                expected_columns = list(
                    model.feature_names_in_
                )

                missing_columns = [
                    col for col in expected_columns
                    if col not in input_data.columns
                ]

                if missing_columns:

                    st.error(
                        f"Missing columns: {missing_columns}"
                    )
                    st.stop()

                input_data = input_data[
                    expected_columns
                ]

            # Get churn probability
            probabilities = model.predict_proba(
                input_data
            )

            # Identify positive churn class
            classes = list(model.classes_)

            churn_index = next(
                (
                    i for i, c in enumerate(classes)
                    if str(c).strip().lower()
                    in ["yes", "1", "true"]
                ),
                None
            )

            if churn_index is None:

                st.error(
                    f"Churn class not identified. Classes: {classes}"
                )
                st.stop()

            predictions = probabilities[:, churn_index]

            # =====================================
            # 5. ADD PREDICTION RESULTS
            # =====================================

            data["Churn Probability"] = (
                predictions * 100
            ).round(2)

            data["Churn Prediction"] = [
                "Churn" if p >= threshold else "Stay"
                for p in predictions
            ]

            # =====================================
            # 6. DISPLAY RESULTS
            # =====================================

            st.subheader("Prediction Results")

            st.dataframe(data)

            # Count customers
            churn_count = (
                data["Churn Prediction"] == "Churn"
            ).sum()

            stay_count = (
                data["Churn Prediction"] == "Stay"
            ).sum()

            total_customers = len(data)

            # Display metrics
            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Customers",
                total_customers
            )

            col2.metric(
                "Likely to Churn",
                churn_count
            )

            col3.metric(
                "Likely to Stay",
                stay_count
            )

            # =====================================
            # 7. CHURN SUMMARY
            # =====================================

            st.subheader("Churn Summary")

            churn_percentage = (
                churn_count / total_customers * 100
                if total_customers > 0 else 0
            )

            st.progress(
                churn_percentage / 100
            )

            st.write(
                f"Churn Rate: {churn_percentage:.2f}%"
            )

            # =====================================
            # 8. DOWNLOAD PREDICTIONS
            # =====================================

            csv = data.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="📥 Download Predictions",
                data=csv,
                file_name="churn_predictions.csv",
                mime="text/csv"
            )

    except Exception as e:

        st.error(
            f"Prediction Error: {e}"
        )
