
import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Page Configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Application Title
st.title("📊 Customer Churn Prediction")

st.write(
    "Predict whether customers are likely to stay or leave."
)

# Load Trained Model
try:
    model = joblib.load("models/churn_pipeline.joblib")
    threshold = joblib.load("models/churn_threshold.joblib")

except FileNotFoundError:
    st.error("Model files not found. Please check your models folder.")
    st.stop()

# Upload CSV File
uploaded_file = st.file_uploader(
    "Upload Customer CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        data = pd.read_csv(uploaded_file)

        st.subheader("Customer Data")
        st.dataframe(data.head())

        if st.button("Predict Churn"):

            # Make a copy of original data
            input_data = data.copy()

            # Replace blank spaces with NaN
            input_data = input_data.replace(
                r'^\s*$',
                np.nan,
                regex=True
            )

            # Predict probabilities
            predictions = model.predict_proba(
                input_data
            )[:, 1]

            # Add prediction results
            data["Churn Probability"] = predictions

            data["Churn Prediction"] = [
                "Churn" if p >= threshold else "Stay"
                for p in predictions
            ]

            # Display Results
            st.subheader("Prediction Results")

            st.dataframe(data)

            # Calculate Churn and Stay Count
            churn_count = (
                data["Churn Prediction"] == "Churn"
            ).sum()

            stay_count = (
                data["Churn Prediction"] == "Stay"
            ).sum()

            # Display Metrics
            col1, col2 = st.columns(2)

            col1.metric(
                "Likely to Churn",
                churn_count
            )

            col2.metric(
                "Likely to Stay",
                stay_count
            )

            # Download Predictions
            csv = data.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download Predictions",
                data=csv,
                file_name="churn_predictions.csv",
                mime="text/csv"
            )

    except Exception as e:
        st.error(f"Prediction Error: {e}")
