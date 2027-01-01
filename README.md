# Customer Churn Prediction Using Machine Learning

## Project Overview1

Customer Churn Prediction is an end-to-end Machine Learning classification project that predicts whether a customer is likely to leave a company's services.

The main objective is to identify customers who are at risk of leaving and help businesses take proactive retention measures.

This project uses Machine Learning algorithms to analyze customer data, identify churn patterns, evaluate model performance, and predict customer churn.

The trained model is integrated with a **Streamlit Web Application** to provide interactive customer churn predictions.

## Project Objectives

- Analyze customer behavior and identify churn patterns.
- Perform data cleaning and Exploratory Data Analysis (EDA).
- Apply feature engineering and data preprocessing.
- Build and compare multiple Machine Learning models.
- Perform hyperparameter tuning using GridSearchCV.
- Evaluate model performance using classification metrics.
- Optimize the classification threshold.
- Save the trained model using Joblib.
- Develop an interactive Streamlit application for predictions.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Pandas | Data Manipulation |
| NumPy | Numerical Operations |
| Matplotlib | Data Visualization |
| Seaborn | Statistical Visualization |
| Scikit-learn | Machine Learning |
| GridSearchCV | Hyperparameter Tuning |
| Joblib | Model Serialization |
| Jupyter Notebook | Model Development |
| Streamlit | Web Application |

## Machine Learning Algorithms

1. Logistic Regression
2. Random Forest Classifier
3. Gradient Boosting Classifier

## Project Workflow

1. Data Collection
2. Data Cleaning
3. Exploratory Data Analysis (EDA)
4. Feature Engineering
5. Data Preprocessing
6. Model Training
7. Hyperparameter Tuning
8. Model Comparison
9. Threshold Optimization
10. Model Evaluation
11. Model Saving using Joblib
12. Streamlit Application Development

## Model Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix

## Project Structure

```text
Customer-Churn-Prediction/
│
├── Customer Churn Prediction Using Machine Learning.ipynb
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── app.py
├── churn_pipeline.joblib
├── churn_threshold.joblib
├── requirements.txt
└── README.md
```

## Streamlit Web Application

The trained Machine Learning pipeline and optimized classification threshold are loaded into the Streamlit application.

The application provides an interactive interface for customer churn prediction.

### Run the Project Locally

**Step 1: Clone the repository**

```bash
git clone https://github.com/Babyganesh/Customer-Churn-Prediction.git
```

**Step 2: Navigate to the project folder**

```bash
cd Customer-Churn-Prediction
```

**Step 3: Install the required libraries**

```bash
python -m pip install -r requirements.txt
```

**Step 4: Run the Streamlit application**

```bash
python -m streamlit run app.py
```

**Step 5: Open the application**

```text
http://localhost:8501
```

The Streamlit application will open in your browser.

## Expected Business Outcome

- Identify customers who are likely to leave.
- Understand customer churn patterns.
- Support proactive customer retention strategies.
- Help businesses make data-driven decisions.
- Improve customer satisfaction and retention.

## GitHub Repository

[Customer Churn Prediction – GitHub](https://github.com/Babyganesh/Customer-Churn-Prediction)

## Author

**Baby Ganesh**

Machine Learning | Python | Data Science | Deep Learning

## Conclusion

This project demonstrates an end-to-end Machine Learning implementation, covering data preprocessing, exploratory data analysis, model training, hyperparameter tuning, threshold optimization, model evaluation, and deployment using Streamlit.

It provides practical experience in building and deploying a real-world Machine Learning application.
