"""
src/predict.py
==============
Inference pipeline PolaStok.

Berisi dua fungsi utama:
  - predict_rf()   : prediksi menggunakan Random Forest
  - predict_lstm() : prediksi menggunakan LSTM
  - predict_future(): wrapper yang dipanggil oleh API,
                      menggabungkan kedua model sesuai pilihan user

Pemetaan produk UMKM → item_id Kaggle ada di PRODUCT_MAP.
Sesuaikan mapping ini dengan produk nyata dari UMKM target.
"""

import json
import os
from datetime import datetime, timedelta
from typing import Literal

import joblib
import numpy as np
import pandas as pd

from src.features import (
    FEATURE_COLS,
    build_features,
    create_date_features,
    add_ewm_features,
    add_lag_features,
    add_rolling_features,
)

# ===========================================================
# KONFIGURASI PATH
# ===========================================================
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR  = os.path.join(BASE_DIR, "models")

RF_MODEL_PATH      = os.path.join(MODELS_DIR, "polastok_rf_model.pkl")
RF_SCALER_PATH     = os.path.join(MODELS_DIR, "minmax_scaler.pkl")
FEATURE_NAMES_PATH = os.path.join(MODELS_DIR, "feature_names.json")
HISTORY_PATH       = os.path.join(MODELS_DIR, "historical_data.csv")
LSTM_MODEL_PATH    = os.path.join(MODELS_DIR, "polastok_lstm_model.keras")
LSTM_SCALER_PATH   = os.path.join(MODELS_DIR, "lstm_scaler.pkl")
LSTM_CONFIG_PATH   = os.path.join(MODELS_DIR, "lstm_config.json")


# ===========================================================
# PEMETAAN PRODUK UMKM → item_id & store_id
# ===========================================================
# Sesuaikan mapping ini dengan produk nyata UMKM.
# item_id dan store_id mengacu pada dataset Kaggle (proxy).
# Untuk produksi: ganti dengan data penjualan UMKM asli.
PRODUCT_MAP: dict[str, dict] = {
    "Produk A": {"item": 1,  "store": 1},
    "Produk B": {"item": 2,  "store": 1},
    "Produk C": {"item": 3,  "store": 1},
    "Produk D": {"item": 8,  "store": 1},
    "Produk E": {"item": 9,  "store": 1},
    "Produk F": {"item": 11, "store": 1},
}

# Fallback jika nama produk tidak ada di PRODUCT_MAP
DEFAULT_MAPPING = {"item": 1, "store": 1}

# LSTM config
LSTM_WINDOW_SIZE  = 30
LSTM_FEATURES     = ["sales", "day_of_week", "month"]


# ===========================================================
# LAZY LOADING MODEL — dimuat sekali saat pertama dipanggil
# ===========================================================
_rf_model    = None
_rf_scaler   = None
_feature_names = None
_history_df  = None
_lstm_model  = None
_lstm_scaler = None
_lstm_config = None


def _load_rf_artifacts():
    """Load model RF dan artefak terkait (lazy, sekali saja)."""
    global _rf_model, _rf_scaler, _feature_names, _history_df

    if _rf_model is None:
        _rf_model   = joblib.load(RF_MODEL_PATH)
        _rf_scaler  = joblib.load(RF_SCALER_PATH)
        _history_df = pd.read_csv(HISTORY_PATH, parse_dates=["date"])

        if os.path.exists(FEATURE_NAMES_PATH):
            with open(FEATURE_NAMES_PATH) as f:
                _feature_names = json.load(f)
        else:
            _feature_names = FEATURE_COLS

    return _rf_model, _rf_scaler, _feature_names, _history_df


def _load_lstm_artifacts():
    """Load model LSTM dan artefak terkait (lazy, sekali saja)."""
    global _lstm_model, _lstm_scaler, _lstm_config

    if _lstm_model is None:
        # Import TF di sini agar tidak memperlambat startup jika LSTM tidak dipakai
        import tensorflow as tf

        _lstm_model  = tf.keras.models.load_model(LSTM_MODEL_PATH)
        _lstm_scaler = joblib.load(LSTM_SCALER_PATH)

        if os.path.exists(LSTM_CONFIG_PATH):
            with open(LSTM_CONFIG_PATH) as f:
                _lstm_config = json.load(f)
        else:
            _lstm_config = {
                "window_size": LSTM_WINDOW_SIZE,
                "features": LSTM_FEATURES,
            }

    return _lstm_model, _lstm_scaler, _lstm_config


# ===========================================================
# FUNGSI UTAMA: PREDICT RF
# ===========================================================
def predict_rf(
    nama_produk: str,
    horizon_days: int,
    start_date: datetime | None = None,
) -> list[int]:
    """
    Prediksi penjualan N hari ke depan menggunakan Random Forest.

    Strategi inference:
    1. Ambil data historis store-item dari historical_data.csv
    2. Untuk setiap hari dalam horizon, hitung fitur lag/rolling
       dari histori yang ada (termasuk prediksi hari sebelumnya)
    3. Scale → predict → masukkan hasil ke histori untuk hari berikutnya

    Args:
        nama_produk  : Nama produk sesuai PRODUCT_MAP atau nama bebas.
        horizon_days : Jumlah hari ke depan yang diprediksi (7, 14, atau 30).
        start_date   : Tanggal mulai prediksi. Default: hari ini.

    Returns:
        List integer prediksi sales per hari, panjang = horizon_days.
    """
    rf_model, rf_scaler, feature_names, history_df = _load_rf_artifacts()

    mapping  = PRODUCT_MAP.get(nama_produk, DEFAULT_MAPPING)
    store_id = mapping["store"]
    item_id  = mapping["item"]

    if start_date is None:
        # Gunakan tanggal setelah data historis terakhir sebagai start
        start_date = datetime(2018, 4, 1)

    # Ambil histori untuk store-item ini, urutkan
    hist = history_df[
        (history_df["store"] == store_id) &
        (history_df["item"]  == item_id)
    ].copy().sort_values("date").reset_index(drop=True)

    results = []

    for i in range(horizon_days):
        target_date = pd.Timestamp(start_date + timedelta(days=i))

        # Buat 1 baris baru untuk tanggal target
        new_row = pd.DataFrame([{
            "date"    : target_date,
            "store"   : store_id,
            "item"    : item_id,
            "sales"   : np.nan,
        }])

        # Gabungkan dengan histori lalu hitung semua fitur
        combined = pd.concat([hist, new_row], ignore_index=True)
        combined["date"] = pd.to_datetime(combined["date"])
        combined = combined.sort_values(["store", "item", "date"]).reset_index(drop=True)

        combined = create_date_features(combined)
        combined = add_rolling_features(combined)
        combined = add_lag_features(combined)
        combined = add_ewm_features(combined)

        # Ambil baris terakhir (tanggal target)
        last_row = combined.iloc[[-1]][feature_names].copy()
        last_row = last_row.fillna(0)

        # Scale dan predict
        last_scaled = rf_scaler.transform(last_row)
        pred        = rf_model.predict(last_scaled)[0]
        pred_int    = max(0, round(float(pred)))
        results.append(pred_int)

        # Masukkan hasil prediksi ke histori untuk iterasi berikutnya
        new_hist_row = pd.DataFrame([{
            "date"  : target_date,
            "store" : store_id,
            "item"  : item_id,
            "sales" : float(pred_int),
        }])
        hist = pd.concat([hist, new_hist_row], ignore_index=True)

    return results


# ===========================================================
# FUNGSI UTAMA: PREDICT LSTM
# ===========================================================
def predict_lstm(
    nama_produk: str,
    horizon_days: int,
    start_date: datetime | None = None,
) -> list[int]:
    """
    Prediksi penjualan N hari ke depan menggunakan LSTM.

    Strategi inference:
    1. Ambil window 30 hari terakhir dari histori sebagai seed
    2. Predict hari pertama dari window tersebut
    3. Geser window (append hasil prediksi, drop hari pertama)
    4. Ulangi sampai horizon terpenuhi

    Args:
        nama_produk  : Nama produk sesuai PRODUCT_MAP atau nama bebas.
        horizon_days : Jumlah hari ke depan yang diprediksi.
        start_date   : Tanggal mulai prediksi. Default: 2018-04-01.

    Returns:
        List integer prediksi sales per hari, panjang = horizon_days.
    """
    lstm_model, lstm_scaler, lstm_config = _load_lstm_artifacts()
    _, _, _, history_df = _load_rf_artifacts()  # reuse history

    window_size   = lstm_config.get("window_size", LSTM_WINDOW_SIZE)
    lstm_features = lstm_config.get("features", LSTM_FEATURES)

    mapping  = PRODUCT_MAP.get(nama_produk, DEFAULT_MAPPING)
    store_id = mapping["store"]
    item_id  = mapping["item"]

    if start_date is None:
        start_date = datetime(2018, 4, 1)

    # Ambil histori store-item, ambil window terakhir
    hist = history_df[
        (history_df["store"] == store_id) &
        (history_df["item"]  == item_id)
    ].copy().sort_values("date").reset_index(drop=True)

    # Tambahkan date features yang dibutuhkan LSTM
    hist = create_date_features(hist)

    # Ambil window_size baris terakhir sebagai seed
    window_df = hist[lstm_features].tail(window_size).copy()
    window_df = pd.DataFrame(
        lstm_scaler.transform(window_df),
        columns=lstm_features
    )
    window = window_df.values.tolist()  # list of lists

    results = []

    for i in range(horizon_days):
        target_date = pd.Timestamp(start_date + timedelta(days=i))

        # Format input LSTM: (1, window_size, n_features)
        X = np.array([window], dtype=np.float32)

        # Predict (output dalam skala normalized)
        pred_scaled = lstm_model.predict(X, verbose=0)[0][0]

        # Inverse transform — buat dummy array
        dummy        = np.zeros((1, len(lstm_features)))
        dummy[0, 0]  = pred_scaled
        pred_real    = lstm_scaler.inverse_transform(dummy)[0][0]
        pred_int     = max(0, round(float(pred_real)))
        results.append(pred_int)

        # Buat baris baru untuk dimasukkan ke window
        new_row_raw = pd.DataFrame([{
            "date"       : target_date,
            "store"      : store_id,
            "item"       : item_id,
            "sales"      : float(pred_int),
        }])
        new_row_raw  = create_date_features(new_row_raw)
        new_row_feat = new_row_raw[lstm_features].values

        # Scale baris baru
        new_row_scaled = lstm_scaler.transform(new_row_feat).tolist()[0]

        # Geser window: hapus paling lama, tambah yang baru
        window.pop(0)
        window.append(new_row_scaled)

    return results


# ===========================================================
# WRAPPER UTAMA — dipanggil oleh API
# ===========================================================
def predict_future(
    nama_produk: str,
    horizon_days: int,
    model_type: Literal["rf", "lstm", "both"] = "rf",
    start_date: datetime | None = None,
) -> dict:
    """
    Entry point utama untuk inference. Dipanggil oleh api/main.py.

    Args:
        nama_produk  : Nama produk (str).
        horizon_days : Jumlah hari prediksi (7, 14, atau 30).
        model_type   : 'rf', 'lstm', atau 'both'.
        start_date   : Tanggal mulai. Default otomatis.

    Returns:
        Dict dengan struktur:
        {
            "produk"      : str,
            "horizon_days": int,
            "model"       : str,
            "rf"          : list[int] | None,
            "lstm"        : list[int] | None,
            "dates"       : list[str],  # format YYYY-MM-DD
        }
    """
    if start_date is None:
        start_date = datetime(2018, 4, 1)

    dates = [
        (start_date + timedelta(days=i)).strftime("%Y-%m-%d")
        for i in range(horizon_days)
    ]

    rf_preds   = None
    lstm_preds = None

    if model_type in ("rf", "both"):
        rf_preds = predict_rf(nama_produk, horizon_days, start_date)

    if model_type in ("lstm", "both"):
        lstm_preds = predict_lstm(nama_produk, horizon_days, start_date)

    return {
        "produk"      : nama_produk,
        "horizon_days": horizon_days,
        "model"       : model_type,
        "rf"          : rf_preds,
        "lstm"        : lstm_preds,
        "dates"       : dates,
    }
