import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("Customer Churn Prediction")
st.write(
    "Predict whether customers are likely to stay or leave."
)

# Load model
model = joblib.load(
    "models/churn_pipeline.joblib"
)

threshold = joblib.load(
    "models/churn_threshold.joblib"
)

uploaded_file = st.file_uploader(
    "Upload Customer CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    st.subheader("Customer Data")

    st.dataframe(data.head())

    if st.button("Predict Churn"):

        predictions = model.predict_proba(data)[:, 1]

        data["Churn Probability"] = predictions

        data["Churn Prediction"] = [
            "Churn" if p >= threshold else "Stay"
            for p in predictions
        ]

        st.subheader("Prediction Results")

        st.dataframe(data)

        churn_count = (
            data["Churn Prediction"] == "Churn"
        ).sum()

        stay_count = (
            data["Churn Prediction"] == "Stay"
        ).sum()

        col1, col2 = st.columns(2)

        col1.metric("Likely to Churn", churn_count)

        col2.metric("Likely to Stay", stay_count)

        st.download_button(
            "Download Predictions",
            data.to_csv(index=False),
            file_name="churn_predictions.csv",
            mime="text/csv"
        )
