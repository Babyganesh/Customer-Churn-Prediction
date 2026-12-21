
import os
import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="🔍",
    layout="wide"
)

# --------------------------------
# 2. Application Title
# --------------------------------

st.title("🔍 Customer Churn Prediction")

st.write(
    "Predict whether customers are likely to stay or leave using Machine Learning."
)

st.divider()

# --------------------------------
# 3. Model File Paths
# --------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "churn_pipeline.joblib"
)

THRESHOLD_PATH = os.path.join(
    BASE_DIR, "models", "churn_threshold.joblib"
)

# --------------------------------
# 4. Load Trained Model
# --------------------------------

@st.cache_resource
def load_artifacts():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not os.path.exists(THRESHOLD_PATH):
        raise FileNotFoundError(
            f"Threshold file not found: {THRESHOLD_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    threshold = float(joblib.load(THRESHOLD_PATH))

    if not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold value.")

    return model, threshold


try:
    model, threshold = load_artifacts()

    classes = list(model.classes_)

    if "Yes" not in classes:
        raise ValueError(
            f"'Yes' class not found. Model classes: {classes}"
        )

    yes_index = classes.index("Yes")

    st.success("Machine Learning Model Loaded Successfully!")

except Exception as e:
    st.error(f"Model Loading Error: {e}")
    st.stop()


# --------------------------------
# 5. Display Model Information
# --------------------------------

with st.sidebar:
    st.header("Model Information")
    st.write("**Model:** Customer Churn Prediction")
    st.write("**Positive Class:** Yes (Churn)")
    st.write("**Threshold:**", round(threshold, 4))


# --------------------------------
# 6. Upload Customer CSV File
# --------------------------------

st.subheader("Upload Customer Data")

uploaded_file = st.file_uploader(
    "Choose your customer CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    try:

        data = pd.read_csv(uploaded_file)

        if data.empty:
            st.warning("The uploaded CSV file is empty.")
            st.stop()

        st.subheader("Customer Data Preview")

        st.dataframe(
            data.head(),
            use_container_width=True
        )

        st.write("Total Customers:", len(data))

        # --------------------------------
        # 7. Prediction Button
        # --------------------------------

        if st.button(
            "Predict Customer Churn",
            type="primary",
            use_container_width=True
        ):

            # Copy original data
            input_data = data.copy()

            # Replace blank spaces with NaN
            input_data = input_data.replace(
                r'^\s*$',
                np.nan,
                regex=True
            )

            # --------------------------------
            # 8. Model Prediction
            # --------------------------------

            probabilities = model.predict_proba(
                input_data
            )[:, yes_index]

            # Apply optimized threshold
            predictions = np.where(
                probabilities >= threshold,
                "Churn",
                "Stay"
            )

            # --------------------------------
            # 9. Add Results
            # --------------------------------

            result_data = data.copy()

            result_data["Churn Probability"] = probabilities

            result_data["Churn Prediction"] = predictions

            result_data["Churn Probability"] = (
                result_data["Churn Probability"] * 100
            ).round(2)

            # --------------------------------
            # 10. Display Prediction Results
            # --------------------------------

            st.divider()

            st.subheader("Customer Churn Prediction Results")

            st.dataframe(
                result_data,
                use_container_width=True
            )

            # --------------------------------
            # 11. Calculate Churn and Stay Count
            # --------------------------------

            churn_count = int(
                (predictions == "Churn").sum()
            )

            stay_count = int(
                (predictions == "Stay").sum()
            )

            total_customers = len(predictions)

            churn_percentage = (
                churn_count / total_customers
            ) * 100

            # --------------------------------
            # 12. Display Metrics
            # --------------------------------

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

            st.metric(
                "Churn Rate",
                f"{churn_percentage:.2f}%"
            )

            # --------------------------------
            # 13. Download Prediction Results
            # --------------------------------

            st.divider()

            csv = result_data.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="📥 Download Prediction Results",
                data=csv,
                file_name="customer_churn_predictions.csv",
                mime="text/csv",
                use_container_width=True
            )

    except Exception as e:

        st.error(
            f"Prediction Error: {e}"
        )

else:

    st.info(
        "Please upload a customer CSV file to start predictions."
    )

st.divider()

st.caption(
    "Customer Churn Prediction | Machine Learning Project"
)
