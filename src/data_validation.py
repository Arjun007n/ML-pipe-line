import pandas as pd
from src.config import TARGET_COL

def validate_data(df: pd.DataFrame):
    assert TARGET_COL in df.columns, "Target column missing"
    assert df.isnull().mean().max() < 0.3, "Too many missing values"

    dup_count = df.duplicated().sum()
    if dup_count > 0:
        print(f"Warning: {dup_count} duplicate rows found")
