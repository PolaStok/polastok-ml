"""
src/train.py
============
Script training model XGBoost untuk demand forecasting PolaStok.

Cara menjalankan (dari root repo):
  python src/train.py

Output:
  models/polastok_forecaster.pkl

Catatan penting untuk tim:
  - Split data menggunakan TEMPORAL SPLIT (bukan random split).
    Ini penting untuk time series agar data masa depan tidak "bocor"
    ke data training (data leakage).
  - Model disimpan dengan nama 'polastok_forecaster.pkl' sesuai arsitektur.
  - Fitur yang digunakan sesuai dengan spesifikasi di docs/architecture.md.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --------------------------------------------------------------------------- #
# Konstanta Path                                                               #
# --------------------------------------------------------------------------- #
DATA_PATH = Path("data/processed/dataset_clean.csv")
MODEL_OUTPUT = Path("models/polastok_forecaster.pkl")

# --------------------------------------------------------------------------- #
# Daftar fitur sesuai arsitektur (docs/architecture.md - Seksi 7)             #
# --------------------------------------------------------------------------- #
FEATURE_COLS = [
    # Lag features
    "lag_1", "lag_7", "lag_14", "lag_30",
    # Rolling mean features
    "rolling_mean_7", "rolling_mean_30",
    # Calendar features
    "day_of_week", "month", "is_weekend",
    # Identifier
    "store", "item",
]
TARGET_COL = "sales"   # Kolom target sesuai dataset Kaggle


# --------------------------------------------------------------------------- #
# 1. Load Data                                                                 #
# --------------------------------------------------------------------------- #
def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """
    Muat dataset yang sudah melalui preprocessing dan feature engineering.

    Dataset ini adalah output dari:
      1. src/preprocessing/clean.py
      2. src/features/timeseries.py (fitur lag, rolling mean, calendar)
    """
    df = pd.read_csv(path, parse_dates=["date"])
    print(f"[INFO] Dataset dimuat: {len(df):,} baris")
    return df


# --------------------------------------------------------------------------- #
# 2. Temporal Split (BUKAN Random Split)                                      #
# --------------------------------------------------------------------------- #
def temporal_split(
    df: pd.DataFrame,
    test_ratio: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Bagi data secara temporal (berurutan berdasarkan tanggal).

    PENTING: Untuk time series, kita TIDAK BOLEH menggunakan train_test_split
    secara acak karena akan menyebabkan data leakage — model akan "tahu"
    data masa depan saat training, sehingga evaluasinya tidak valid.

    Strategi:
      - 80% data awal → Training
      - 20% data akhir → Testing

    Parameters
    ----------
    df : pd.DataFrame
    test_ratio : float
        Proporsi data testing (default: 0.2 = 20%).

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (df_train, df_test)
    """
    df = df.sort_values("date")
    cutoff_idx = int(len(df) * (1 - test_ratio))
    cutoff_date = df.iloc[cutoff_idx]["date"]

    df_train = df[df["date"] < cutoff_date]
    df_test = df[df["date"] >= cutoff_date]

    print(f"[INFO] Cutoff date    : {cutoff_date.date()}")
    print(f"[INFO] Training data  : {len(df_train):,} baris "
          f"({df_train['date'].min().date()} s/d {df_train['date'].max().date()})")
    print(f"[INFO] Testing data   : {len(df_test):,} baris "
          f"({df_test['date'].min().date()} s/d {df_test['date'].max().date()})")

    return df_train, df_test


# --------------------------------------------------------------------------- #
# 3. Training Model XGBoost                                                   #
# --------------------------------------------------------------------------- #
def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> XGBRegressor:
    """
    Training model XGBoost Regressor.

    Hyperparameter saat ini menggunakan nilai default yang sudah cukup baik
    untuk baseline. Tuning lebih lanjut dilakukan di notebooks/03_tuning.ipynb.

    Parameters
    ----------
    X_train : pd.DataFrame
        Fitur training.
    y_train : pd.Series
        Target training (nilai 'sales').

    Returns
    -------
    XGBRegressor
        Model yang sudah dilatih.
    """
    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )
    print("\n[INFO] Memulai training XGBoost...")
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train)],
        verbose=50
    )
    print("[INFO] Training selesai.")
    return model


# --------------------------------------------------------------------------- #
# 4. Evaluasi Model                                                            #
# --------------------------------------------------------------------------- #
def evaluate_model(
    model: XGBRegressor,
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> dict:
    """
    Evaluasi model menggunakan MAE dan RMSE pada data testing.

    Returns
    -------
    dict
        {'MAE': float, 'RMSE': float}
    """
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4)}


# --------------------------------------------------------------------------- #
# 5. Simpan Model                                                              #
# --------------------------------------------------------------------------- #
def save_model(model: XGBRegressor, path: Path = MODEL_OUTPUT) -> None:
    """
    Simpan model ke file .pkl menggunakan Joblib.

    File output: models/polastok_forecaster.pkl
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(f"[INFO] Model disimpan: {path}")


# --------------------------------------------------------------------------- #
# Entry Point                                                                  #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    # 1. Load data
    df = load_data()

    # Validasi: pastikan semua kolom fitur tersedia
    missing_cols = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Kolom berikut tidak ditemukan di dataset: {missing_cols}\n"
            "Pastikan sudah menjalankan preprocessing & feature engineering terlebih dahulu."
        )

    # 2. Temporal split
    df_train, df_test = temporal_split(df)

    X_train = df_train[FEATURE_COLS]
    y_train = df_train[TARGET_COL]
    X_test = df_test[FEATURE_COLS]
    y_test = df_test[TARGET_COL]

    # 3. Training
    model = train_model(X_train, y_train)

    # 4. Evaluasi
    metrics = evaluate_model(model, X_test, y_test)
    print("\n" + "=" * 35)
    print("📊 Hasil Evaluasi Model (Test Set)")
    print("=" * 35)
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print("=" * 35)

    # 5. Simpan model
    save_model(model)
    print("\n✅ Training selesai. Model siap digunakan di aplikasi Streamlit.")
