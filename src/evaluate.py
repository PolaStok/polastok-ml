"""
src/evaluate.py
===============
Script evaluasi model PolaStok yang sudah dilatih.

Cara menjalankan (dari root repo):
  python src/evaluate.py

Output:
  Nilai MAE dan RMSE dicetak ke terminal.

Catatan untuk tim:
  - Script ini memuat model dari models/polastok_forecaster.pkl
  - Evaluasi menggunakan temporal split (20% data terbaru sebagai test set)
    sehingga mencerminkan performa prediksi di masa depan secara realistis.
  - MAE  = rata-rata selisih prediksi vs aktual (dalam satuan unit produk)
  - RMSE = seperti MAE tapi lebih sensitif terhadap error besar
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --------------------------------------------------------------------------- #
# Konstanta Path                                                               #
# --------------------------------------------------------------------------- #
DATA_PATH = Path("data/processed/dataset_clean.csv")
MODEL_PATH = Path("models/polastok_forecaster.pkl")

# --------------------------------------------------------------------------- #
# Daftar fitur (harus SAMA PERSIS dengan yang digunakan saat training)        #
# --------------------------------------------------------------------------- #
FEATURE_COLS = [
    "lag_1", "lag_7", "lag_14", "lag_30",
    "rolling_mean_7", "rolling_mean_30",
    "day_of_week", "month", "is_weekend",
    "store", "item",
]
TARGET_COL = "sales"


# --------------------------------------------------------------------------- #
# 1. Temporal Split (identik dengan src/train.py)                             #
# --------------------------------------------------------------------------- #
def temporal_split(
    df: pd.DataFrame,
    test_ratio: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Bagi data secara temporal untuk mendapatkan test set yang representatif.

    Mengambil 20% data TERBARU sebagai test set — ini mensimulasikan
    skenario nyata di mana model harus memprediksi permintaan di masa depan.
    """
    df = df.sort_values("date")
    cutoff_idx = int(len(df) * (1 - test_ratio))
    cutoff_date = df.iloc[cutoff_idx]["date"]
    return df[df["date"] < cutoff_date], df[df["date"] >= cutoff_date]


# --------------------------------------------------------------------------- #
# 2. Fungsi Evaluasi                                                           #
# --------------------------------------------------------------------------- #
def evaluate(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """
    Hitung MAE dan RMSE dari prediksi model.

    Parameters
    ----------
    model : fitted model (XGBRegressor atau sejenisnya)
    X_test : pd.DataFrame
        Fitur data test.
    y_test : pd.Series
        Target aktual data test.

    Returns
    -------
    dict
        {'MAE': float, 'RMSE': float}

    Interpretasi:
      MAE  = rata-rata error prediksi dalam satuan unit produk.
             Contoh: MAE=5.2 berarti rata-rata prediksi meleset 5.2 unit.
      RMSE = seperti MAE tapi error besar dihukum lebih berat.
             RMSE > MAE artinya ada prediksi yang melesetnya sangat jauh.
    """
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    # Tambahkan MAPE untuk konteks persentase
    mape = np.mean(np.abs((y_test - y_pred) / (y_test + 1e-8))) * 100

    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "MAPE (%)": round(mape, 2),
    }


# --------------------------------------------------------------------------- #
# Entry Point                                                                  #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    # 1. Load data
    print(f"[INFO] Memuat data dari: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    print(f"[INFO] Data dimuat: {len(df):,} baris")

    # Validasi kolom
    missing_cols = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Kolom tidak ditemukan: {missing_cols}\n"
            "Pastikan sudah menjalankan preprocessing & feature engineering."
        )

    # 2. Ambil test set (temporal split)
    _, df_test = temporal_split(df)
    X_test = df_test[FEATURE_COLS]
    y_test = df_test[TARGET_COL]
    print(f"[INFO] Test set: {len(df_test):,} baris "
          f"({df_test['date'].min().date()} s/d {df_test['date'].max().date()})")

    # 3. Load model
    print(f"[INFO] Memuat model dari: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)

    # 4. Evaluasi & tampilkan hasil
    metrics = evaluate(model, X_test, y_test)

    print("\n" + "=" * 40)
    print("📊 Hasil Evaluasi Model PolaStok")
    print("=" * 40)
    for k, v in metrics.items():
        print(f"  {k:<12}: {v}")
    print("=" * 40)
    print("\nInterpretasi:")
    print(f"  → Rata-rata prediksi meleset ±{metrics['MAE']} unit per hari")
    print(f"  → MAPE {metrics['MAPE (%)']:.2f}% dari nilai aktual")
