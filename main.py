import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

from src.config import TARGET_COL, RANDOM_STATE, TEST_SIZE
from src.data_validation import validate_data
from src.data_preprocessing import clean_data
from src.feature_engineering import engineer_features
from src.train import train_model
from src.evaluate import evaluate

# Load data
df = pd.read_csv("data/raw/heart.csv")

# Validate & preprocess
validate_data(df)
df = clean_data(df)
df = engineer_features(df)

# Split
X = df.drop(TARGET_COL, axis=1)
y = df[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=RANDOM_STATE
)

# Train
cv_score = train_model(X_train, y_train)

# Evaluate
model = joblib.load("models/model.pkl")
metrics = evaluate(model, X_test, y_test)

print("CV ROC-AUC:", round(cv_score, 3))
print("Test Metrics:", metrics)