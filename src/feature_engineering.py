import numpy as np

def engineer_features(df):
    df["chol_age_ratio"] = df["chol"] / df["age"]
    df["thalach_age_ratio"] = df["thalach"] / df["age"]
    df["log_chol"] = np.log1p(df["chol"])
    df["high_bp"] = (df["trestbps"] > 140).astype(int)
    return df
