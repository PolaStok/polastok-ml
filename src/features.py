"""
src/features.py
===============
Fungsi feature engineering PolaStok.

PENTING: Fungsi-fungsi di file ini harus selalu IDENTIK dengan
yang digunakan saat training di notebook. Jangan mengubah logika
apapun di sini tanpa melakukan retrain model terlebih dahulu.

Fitur yang dihasilkan (26 total):
  Date     : month, day_of_month, day_of_week, week_of_year,
             quarter, is_wknd, is_month_start, is_month_end, season
  Identity : store, item
  Rolling  : sales_roll_mean_7, _14, _30
  Lag      : sales_lag_7, _14, _30
  EWM      : sales_ewm_alpha_095/07/05 × lag_7/14/30 (9 kolom)
"""

import numpy as np
import pandas as pd


# Urutan fitur wajib sama persis dengan saat training
# Digunakan sebagai fallback jika feature_names.json tidak tersedia
FEATURE_COLS = [
    "store", "item",
    "month", "day_of_month", "day_of_week", "week_of_year",
    "quarter", "is_wknd", "is_month_start", "is_month_end", "season",
    "sales_roll_mean_7", "sales_roll_mean_14", "sales_roll_mean_30",
    "sales_lag_7", "sales_lag_14", "sales_lag_30",
    "sales_ewm_alpha_095_lag_7", "sales_ewm_alpha_095_lag_14", "sales_ewm_alpha_095_lag_30",
    "sales_ewm_alpha_07_lag_7",  "sales_ewm_alpha_07_lag_14",  "sales_ewm_alpha_07_lag_30",
    "sales_ewm_alpha_05_lag_7",  "sales_ewm_alpha_05_lag_14",  "sales_ewm_alpha_05_lag_30",
]

ROLLING_WINDOWS = [7, 14, 30]
LAG_DAYS        = [7, 14, 30]
EWM_ALPHAS      = [0.95, 0.7, 0.5]
EWM_LAGS        = [7, 14, 30]


def create_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tambahkan fitur berbasis tanggal ke DataFrame.

    Args:
        df: DataFrame dengan kolom 'date' bertipe datetime.

    Returns:
        DataFrame dengan kolom fitur tanggal tambahan.
    """
    df = df.copy()

    df["month"]          = df["date"].dt.month
    df["day_of_month"]   = df["date"].dt.day
    df["day_of_week"]    = df["date"].dt.dayofweek + 1   # 1=Senin, 7=Minggu
    df["week_of_year"]   = df["date"].dt.isocalendar().week.astype(int)
    df["quarter"]        = df["date"].dt.quarter
    df["is_wknd"]        = (df["date"].dt.weekday >= 5).astype(int)
    df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
    df["is_month_end"]   = df["date"].dt.is_month_end.astype(int)

    # Season: 0=Jan-Feb-Des, 1=Mar-Apr-Mei, 2=Jun-Jul-Agu, 3=Sep-Okt-Nov
    df["season"] = np.where(df["month"].isin([12, 1, 2]), 0,
                   np.where(df["month"].isin([3, 4, 5]),  1,
                   np.where(df["month"].isin([6, 7, 8]),  2, 3)))

    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tambahkan rolling mean features (7, 14, 30 hari).
    shift(1) memastikan tidak ada data leakage dari hari yang diprediksi.

    Args:
        df: DataFrame yang sudah diurutkan per store-item-date,
            dengan kolom 'store', 'item', 'sales'.

    Returns:
        DataFrame dengan kolom sales_roll_mean_N tambahan.
    """
    df = df.copy()

    for w in ROLLING_WINDOWS:
        df[f"sales_roll_mean_{w}"] = (
            df.groupby(["store", "item"])["sales"]
            .transform(lambda x: x.rolling(w, min_periods=1).mean().shift(1))
        )

    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tambahkan lag features (7, 14, 30 hari).
    sales_lag_7 = penjualan 7 hari yang lalu.

    Args:
        df: DataFrame yang sudah diurutkan per store-item-date.

    Returns:
        DataFrame dengan kolom sales_lag_N tambahan.
    """
    df = df.copy()

    for lag in LAG_DAYS:
        df[f"sales_lag_{lag}"] = (
            df.groupby(["store", "item"])["sales"]
            .transform(lambda x: x.shift(lag))
        )

    return df


def add_ewm_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tambahkan Exponential Weighted Mean features.
    EWM memberi bobot lebih besar pada data terbaru.

    Alpha tinggi (0.95) = sangat responsif terhadap perubahan terbaru.
    Alpha rendah (0.50) = lebih smooth, menangkap tren jangka panjang.

    Args:
        df: DataFrame yang sudah diurutkan per store-item-date.

    Returns:
        DataFrame dengan kolom sales_ewm_alpha_X_lag_Y tambahan.
    """
    df = df.copy()

    for alpha in EWM_ALPHAS:
        alpha_str = str(alpha).replace(".", "")
        for lag in EWM_LAGS:
            col = f"sales_ewm_alpha_{alpha_str}_lag_{lag}"
            df[col] = (
                df.groupby(["store", "item"])["sales"]
                .transform(
                    lambda x, a=alpha, l=lag: x.shift(l).ewm(
                        alpha=a, adjust=False
                    ).mean()
                )
            )

    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pipeline lengkap feature engineering.
    Menggabungkan semua fungsi di atas dalam urutan yang benar.

    Args:
        df: DataFrame dengan kolom minimal:
            ['date', 'store', 'item', 'sales']
            Data harus sudah diurutkan per store-item-date.

    Returns:
        DataFrame dengan semua 26 fitur siap pakai.
    """
    df = df.copy()
    df = df.sort_values(["store", "item", "date"]).reset_index(drop=True)

    df = create_date_features(df)
    df = add_rolling_features(df)
    df = add_lag_features(df)
    df = add_ewm_features(df)

    return df
