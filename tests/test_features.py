"""
tests/test_features.py
======================
Unit test untuk fungsi feature engineering.
Jalankan dengan: pytest tests/ -v
"""

import pandas as pd
import numpy as np
import pytest
from src.features import (
    create_date_features,
    add_rolling_features,
    add_lag_features,
    add_ewm_features,
    build_features,
    FEATURE_COLS,
)


@pytest.fixture
def sample_df():
    """DataFrame dummy 60 hari untuk satu store-item."""
    dates = pd.date_range("2017-01-01", periods=60, freq="D")
    return pd.DataFrame({
        "date" : dates,
        "store": 1,
        "item" : 1,
        "sales": np.random.randint(10, 80, size=60).astype(float),
    })


def test_create_date_features_columns(sample_df):
    result = create_date_features(sample_df)
    expected_cols = [
        "month", "day_of_month", "day_of_week", "week_of_year",
        "quarter", "is_wknd", "is_month_start", "is_month_end", "season"
    ]
    for col in expected_cols:
        assert col in result.columns, f"Kolom '{col}' tidak ditemukan"


def test_create_date_features_values(sample_df):
    result = create_date_features(sample_df)
    assert result["month"].between(1, 12).all()
    assert result["day_of_week"].between(1, 7).all()
    assert result["is_wknd"].isin([0, 1]).all()
    assert result["season"].isin([0, 1, 2, 3]).all()


def test_add_rolling_features(sample_df):
    result = add_rolling_features(sample_df)
    for w in [7, 14, 30]:
        col = f"sales_roll_mean_{w}"
        assert col in result.columns
    # Pastikan tidak ada rolling yang menggunakan nilai hari ini (shift=1)
    # Baris pertama per group harus NaN (atau min_periods mengisi)
    assert result["sales_roll_mean_7"].notna().sum() > 0


def test_add_lag_features(sample_df):
    result = add_lag_features(sample_df)
    for lag in [7, 14, 30]:
        col = f"sales_lag_{lag}"
        assert col in result.columns
    # lag_7: baris ke-0 sampai ke-6 harus NaN
    assert result["sales_lag_7"].iloc[:7].isna().all()
    # baris ke-7 harus sama dengan sales baris ke-0
    assert result["sales_lag_7"].iloc[7] == sample_df["sales"].iloc[0]


def test_add_ewm_features(sample_df):
    result = add_ewm_features(sample_df)
    expected_cols = [
        "sales_ewm_alpha_095_lag_7",
        "sales_ewm_alpha_07_lag_14",
        "sales_ewm_alpha_05_lag_30",
    ]
    for col in expected_cols:
        assert col in result.columns


def test_build_features_output_columns(sample_df):
    result = build_features(sample_df)
    for col in FEATURE_COLS:
        assert col in result.columns, f"Kolom fitur '{col}' tidak ada di output"


def test_build_features_no_extra_leakage(sample_df):
    """Pastikan rolling/lag tidak menggunakan nilai dari hari yang sama."""
    result = build_features(sample_df)
    # sales_roll_mean_7 di baris pertama tidak boleh sama dengan sales baris pertama
    # karena shift(1) memindahkan window ke belakang
    first_roll = result["sales_roll_mean_7"].iloc[1]
    first_sales = sample_df["sales"].iloc[1]
    # Rolling dengan shift berarti nilai di baris 1 = mean dari baris 0 saja
    expected = sample_df["sales"].iloc[0]
    assert abs(first_roll - expected) < 0.01
