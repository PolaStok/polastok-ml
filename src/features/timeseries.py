"""
src/features/timeseries.py
==========================
Modul pembuatan fitur deret waktu (time series features) untuk model forecasting.

Fitur yang dibuat:
  Lag Features   : lag_1, lag_7, lag_14, lag_30
  Rolling Mean   : rolling_mean_7, rolling_mean_30
  Calendar       : day_of_week, month, day_of_month, is_weekend, quarter

Cara pakai:
  from src.features.timeseries import add_timeseries_features
  df = add_timeseries_features(df)
"""

import pandas as pd
import numpy as np


# --------------------------------------------------------------------------- #
# 1. Lag Features                                                              #
# --------------------------------------------------------------------------- #
def add_lag_features(df: pd.DataFrame, lags: list[int] = [1, 7, 14, 30]) -> pd.DataFrame:
    """
    Tambahkan fitur lag ke DataFrame.

    Lag feature berarti nilai penjualan N hari yang lalu untuk pasangan
    (store, item) yang sama. Sangat berguna agar model menangkap pola
    musiman mingguan (lag_7) dan bulanan (lag_30).

    Parameters
    ----------
    df : pd.DataFrame
        Harus memiliki kolom: date, store, item, sales
    lags : list[int]
        Daftar jumlah hari lag yang akan dibuat.

    Returns
    -------
    pd.DataFrame
        DataFrame dengan kolom lag baru: lag_1, lag_7, lag_14, lag_30
    """
    df = df.sort_values(["store", "item", "date"])

    for lag in lags:
        col_name = f"lag_{lag}"
        df[col_name] = (
            df.groupby(["store", "item"])["sales"]
              .shift(lag)
        )
        print(f"[INFO] Fitur '{col_name}' dibuat.")

    return df


# --------------------------------------------------------------------------- #
# 2. Rolling Mean Features                                                     #
# --------------------------------------------------------------------------- #
def add_rolling_features(
    df: pd.DataFrame,
    windows: list[int] = [7, 30]
) -> pd.DataFrame:
    """
    Tambahkan fitur rata-rata bergerak (rolling mean) ke DataFrame.

    Rolling mean membantu model mengenali tren jangka pendek (7 hari)
    dan jangka menengah (30 hari) dari penjualan historis.

    Parameters
    ----------
    df : pd.DataFrame
        Harus memiliki kolom: date, store, item, sales
    windows : list[int]
        Ukuran jendela rolling mean dalam hari.

    Returns
    -------
    pd.DataFrame
        DataFrame dengan kolom rolling_mean baru.
    """
    df = df.sort_values(["store", "item", "date"])

    for window in windows:
        col_name = f"rolling_mean_{window}"
        df[col_name] = (
            df.groupby(["store", "item"])["sales"]
              .transform(lambda x: x.shift(1).rolling(window=window, min_periods=1).mean())
        )
        print(f"[INFO] Fitur '{col_name}' dibuat.")

    return df


# --------------------------------------------------------------------------- #
# 3. Calendar Features                                                         #
# --------------------------------------------------------------------------- #
def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tambahkan fitur kalender dari kolom 'date'.

    Fitur kalender membantu model menangkap pola musiman berulang, seperti
    peningkatan penjualan di akhir pekan atau di bulan-bulan tertentu.

    Features yang dibuat:
      - day_of_week  : 0=Senin, 6=Minggu
      - day_of_month : 1-31
      - month        : 1-12
      - quarter      : 1-4
      - is_weekend   : 1 jika Sabtu/Minggu, 0 jika tidak

    Parameters
    ----------
    df : pd.DataFrame
        Harus memiliki kolom 'date' bertipe datetime.

    Returns
    -------
    pd.DataFrame
        DataFrame dengan kolom kalender baru.
    """
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_month"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["is_weekend"] = (df["date"].dt.dayofweek >= 5).astype(int)
    print("[INFO] Fitur kalender (day_of_week, month, is_weekend, dll.) dibuat.")
    return df


# --------------------------------------------------------------------------- #
# 4. Fungsi Wrapper Utama                                                      #
# --------------------------------------------------------------------------- #
def add_timeseries_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Wrapper utama — jalankan semua feature engineering deret waktu sekaligus.

    Urutan proses:
      1. Lag features (lag_1, lag_7, lag_14, lag_30)
      2. Rolling mean features (rolling_mean_7, rolling_mean_30)
      3. Calendar features (day_of_week, month, is_weekend, dll.)
      4. Hapus baris yang memiliki NaN akibat lag (baris awal tiap item)

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame bersih dari preprocessing/clean.py

    Returns
    -------
    pd.DataFrame
        DataFrame siap pakai untuk training atau inferensi model.
    """
    print("\n[STEP] Memulai feature engineering deret waktu...")
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_calendar_features(df)

    # Hapus baris awal yang NaN karena lag (baris tidak punya data historis)
    rows_before = len(df)
    df = df.dropna()
    print(f"[INFO] Baris dihapus karena NaN dari lag: {rows_before - len(df):,}")
    print(f"[INFO] Total data siap training: {len(df):,} baris\n")

    return df
