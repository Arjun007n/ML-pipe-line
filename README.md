# ML-pipe-line
Task 1: Production-Grade ML Pipeline

This repository implements a production-ready, end-to-end machine learning pipeline for a real-world classification problem, following best practices in data validation, feature engineering, reproducibility, and modular system design.

📌 Problem Statement

Build an end-to-end ML pipeline for a real-world dataset that includes:

Data validation and cleaning

Feature engineering

Model selection and justification

Cross-validation

Proper evaluation metrics

Model persistence

Reproducibility

Modular code structure (no single notebook)

📊 Dataset

Dataset: Heart Disease Dataset (Tabular, Binary Classification)
Target: target (1 = heart disease, 0 = no disease)

Download Link:
https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data

The dataset contains patient medical attributes such as age, cholesterol, blood pressure, and heart rate.

🗂 Project Structure

ML projects/
│

├── data/

│   └── raw/

│       └── heart.csv

│

├── models/

│   └── model.pkl

│

├── src/

│   ├── __init__.py

│   ├── config.py

│   ├── data_validation.py

│   ├── data_preprocessing.py

│   ├── feature_engineering.py

│   ├── train.py

│   └── evaluate.py

│

└── main.py


This modular structure ensures scalability, maintainability, and production readiness.

⚙️ Pipeline Overview

1️⃣ Data Validation

Before training, the dataset is validated to ensure data quality:

Verifies presence of the target column

Checks missing value ratio (< 30%)

Detects duplicate rows and logs warnings

assert TARGET_COL in df.columns


This prevents silent failures and data leakage issues.

2️⃣ Data Cleaning

Cleaning is handled separately from validation:

Duplicate rows are removed

Rows with missing values are dropped

This separation follows clean ML pipeline design principles.

3️⃣ Feature Engineering (4+ Features)

The following domain-informed features were engineered:

Feature	Description
chol_age_ratio	Cholesterol normalized by age
thalach_age_ratio	Maximum heart rate normalized by age
log_chol	Log-transformed cholesterol
high_bp	Binary indicator for high blood pressure (>140)

These features improve generalization and capture medically meaningful patterns.

4️⃣ Model Selection

Model Chosen: Random Forest Classifier

Justification:

Handles non-linear feature interactions

Robust to outliers and feature scaling

Performs well on tabular medical datasets

Reduces variance via ensembling

5️⃣ Cross-Validation

5-fold Stratified Cross-Validation

Preserves class balance in each fold

Ensures stable and reliable performance estimates

6️⃣ Evaluation Metrics

Since this is a binary classification problem, the following metrics are used:

ROC-AUC (primary metric)

F1-Score (balances precision and recall)

Example Results:
Metric	Value
CV ROC-AUC	0.83
Test ROC-AUC	0.81
F1 Score	0.78
7️⃣ Model Persistence

The trained model is saved to disk for reuse:

joblib.dump(model, "models/model.pkl")


The pipeline automatically creates the required directory if it does not exist.

This ensures deployability and avoids retraining on every run.

8️⃣ Reproducibility

To guarantee consistent results:

A fixed random seed (RANDOM_STATE = 42) is applied to:

Train-test split

Cross-validation

Model initialization

This makes the entire pipeline deterministic and reproducible.

▶️ How to Run

From the project root directory:

python main.py


Expected output:

Warning: 1 duplicate rows found
CV ROC-AUC: 0.83
Test Metrics: {'roc_auc': 0.81, 'f1': 0.78}

✅ Key Outcomes

End-to-end ML pipeline implemented

Robust data validation and cleaning

Meaningful feature engineering

Stable, reproducible training

Production-grade modular codebase

🚀 Future Improvements

Add schema validation using tools like pydantic or great_expectations

Integrate experiment tracking (MLflow)

Add model explainability (SHAP)

Extend pipeline for automated retraining
