"""
evaluate.py
Evaluasi performa model menggunakan MAE dan RMSE.
Jalankan: python src/evaluate.py
"""

import pandas as pd
import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

MODEL_PATH = "models/model.pkl"
DATA_PATH = "data/processed/dataset_clean.csv"


def evaluate(model, X_test, y_test) -> dict:
    """Hitung MAE dan RMSE."""
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4)}


if __name__ == "__main__":
    # TODO: Sesuaikan nama kolom dengan dataset yang digunakan
    TARGET_COL = "demand"
    FEATURE_COLS = ["feature_1", "feature_2", "feature_3"]

    df = pd.read_csv(DATA_PATH)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = joblib.load(MODEL_PATH)
    metrics = evaluate(model, X_test, y_test)

    print("=" * 30)
    print("📊 Hasil Evaluasi Model")
    print("=" * 30)
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print("=" * 30)
