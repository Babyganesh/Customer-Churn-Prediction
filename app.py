"""Customer Churn Prediction - Streamlit app.

Uses the same steps as the notebook. The best hyperparameters found by
GridSearchCV in the notebook are used directly, so the app starts quickly.

Run with:  streamlit run app.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# The CSV file must be in the same folder as this file.
DATA_FILE = Path(__file__).parent / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


@st.cache_data
def load_data():
    """Load and clean the dataset in the same way as the notebook."""
    df = pd.read_csv(DATA_FILE)
    df = df.drop_duplicates()
    df = df.drop(columns=["customerID"])
    # Blank values in TotalCharges become missing values and are imputed later.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # Target: 0 means the customer stays, 1 means the customer leaves.
    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
    return df


@st.cache_resource
def train_models(df):
    """Train three models, pick the best one and tune its threshold."""
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    # 70% training, 15% validation and 15% testing.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), X.select_dtypes(include="number").columns),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), X.select_dtypes(exclude="number").columns),
    ])

    # Best parameters from GridSearchCV in the notebook.
    algorithms = {
        "Logistic Regression": LogisticRegression(
            C=0.1, solver="lbfgs", max_iter=2000, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=10, min_samples_split=5,
            min_samples_leaf=1, class_weight="balanced", random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
        ),
    }

    models, rows = {}, []
    for name, algorithm in algorithms.items():
        pipeline = Pipeline([("preprocessor", preprocessor), ("model", algorithm)])
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_val)
        prob = pipeline.predict_proba(X_val)[:, 1]
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_val, pred),
            "Precision": precision_score(y_val, pred, zero_division=0),
            "Recall": recall_score(y_val, pred, zero_division=0),
            "F1 Score": f1_score(y_val, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_val, prob),
        })
        models[name] = pipeline

    results = pd.DataFrame(rows)
    best_name = results.loc[results["F1 Score"].idxmax(), "Model"]
    best_model = models[best_name]

    # Find the threshold that gives the highest F1 score on the validation data.
    precision, recall, thresholds = precision_recall_curve(
        y_val, best_model.predict_proba(X_val)[:, 1]
    )
    f1_values = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-10)
    threshold = float(thresholds[f1_values.argmax()])

    # Final evaluation on the test data.
    test_prob = best_model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= threshold).astype(int)
    test_scores = {
        "Accuracy": accuracy_score(y_test, test_pred),
        "Precision": precision_score(y_test, test_pred, zero_division=0),
        "Recall": recall_score(y_test, test_pred, zero_division=0),
        "F1 Score": f1_score(y_test, test_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, test_prob),
    }
    matrix = confusion_matrix(y_test, test_pred)

    return best_name, best_model, threshold, results, test_scores, matrix


st.set_page_config(page_title="Customer Churn Prediction", layout="wide")
st.title("Customer Churn Prediction")
st.write("Check whether a telecom customer is likely to leave or stay.")

if not DATA_FILE.exists():
    st.error(f"Dataset not found. Place {DATA_FILE.name} in the same folder as app.py.")
    st.stop()

df = load_data()
with st.spinner("Training the models..."):
    best_name, model, threshold, results, test_scores, matrix = train_models(df)

predict_tab, compare_tab, data_tab = st.tabs(["Predict churn", "Model results", "Dataset"])

# ---------- Tab 1: prediction form ----------
with predict_tab:
    st.caption(f"Model: {best_name} | Decision threshold: {threshold:.2f}")
    features = df.drop(columns=["Churn"])
    with st.form("customer_form"):
        columns = st.columns(3)
        values = {}
        for i, col in enumerate(features.columns):
            series = features[col].dropna()
            with columns[i % 3]:
                if col == "SeniorCitizen":
                    values[col] = st.selectbox(
                        col, [0, 1], format_func=lambda v: "Yes" if v else "No"
                    )
                elif col == "tenure":
                    values[col] = st.number_input(
                        "tenure (months)", min_value=0,
                        max_value=int(series.max()), value=int(series.median()), step=1,
                    )
                elif pd.api.types.is_numeric_dtype(series):
                    values[col] = st.number_input(
                        col, min_value=0.0, value=float(series.median()), step=1.0
                    )
                else:
                    values[col] = st.selectbox(col, sorted(series.unique().tolist()))
        submitted = st.form_submit_button("Predict churn", type="primary")

    if submitted:
        probability = model.predict_proba(pd.DataFrame([values]))[0, 1]
        st.metric("Churn score", f"{probability:.1%}")
        if probability >= threshold:
            st.error("This customer is likely to leave.")
        else:
            st.success("This customer is likely to stay.")

# ---------- Tab 2: model results ----------
with compare_tab:
    st.subheader("Validation results")
    st.dataframe(
        results.sort_values("F1 Score", ascending=False).round(4), hide_index=True
    )
    st.subheader(f"Final test results: {best_name}")
    for column, (name, value) in zip(st.columns(5), test_scores.items()):
        column.metric(name, f"{value:.3f}")

    left, _ = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay(matrix, display_labels=["Stay", "Churn"]).plot(
            ax=ax, cmap="Blues"
        )
        ax.set_title("Confusion Matrix")
        st.pyplot(fig)
        plt.close(fig)

# ---------- Tab 3: dataset overview ----------
with data_tab:
    st.write(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")
    st.dataframe(df.head(20))
    st.subheader("Churn distribution")
    st.bar_chart(df["Churn"].map({0: "Stay", 1: "Churn"}).value_counts())
