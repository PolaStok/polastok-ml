"""
train.py
Script untuk training model Time-Series Forecasting.
Jalankan: python src/train.py
"""

import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from preprocessing import load_raw_data, handle_missing_values

MODEL_OUTPUT = "models/model.pkl"
DATA_PATH = "data/processed/dataset_clean.csv"


def prepare_features(df: pd.DataFrame, target_col: str, feature_cols: list):
    """Pisahkan fitur dan target."""
    X = df[feature_cols]
    y = df[target_col]
    return X, y


def train_model(X_train, y_train):
    """Training model Random Forest (baseline)."""
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    print("[INFO] Training selesai.")
    return model


def save_model(model, path: str) -> None:
    """Simpan model ke file .pkl."""
    joblib.dump(model, path)
    print(f"[INFO] Model disimpan ke: {path}")


if __name__ == "__main__":
    # TODO: Sesuaikan nama kolom dengan dataset yang digunakan
    TARGET_COL = "demand"
    FEATURE_COLS = ["feature_1", "feature_2", "feature_3"]

    df = pd.read_csv(DATA_PATH)
    X, y = prepare_features(df, TARGET_COL, FEATURE_COLS)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = train_model(X_train, y_train)
    save_model(model, MODEL_OUTPUT)
