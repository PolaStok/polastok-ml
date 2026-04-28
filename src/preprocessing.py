"""
preprocessing.py
Pipeline untuk membersihkan dan mentransformasi data sebelum training.
"""

import pandas as pd
import numpy as np


def load_raw_data(filepath: str) -> pd.DataFrame:
    """Load dataset mentah dari CSV."""
    df = pd.read_csv(filepath, parse_dates=True)
    print(f"[INFO] Data loaded: {df.shape[0]} rows, {df.shape[1]} cols")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Isi atau hapus missing values."""
    missing = df.isnull().sum()
    if missing.any():
        print(f"[INFO] Missing values ditemukan:\n{missing[missing > 0]}")
        df = df.fillna(method="ffill").fillna(method="bfill")
    return df


def remove_outliers(df: pd.DataFrame, column: str, z_threshold: float = 3.0) -> pd.DataFrame:
    """Hapus outlier berdasarkan Z-score."""
    z_scores = np.abs((df[column] - df[column].mean()) / df[column].std())
    before = len(df)
    df = df[z_scores < z_threshold]
    print(f"[INFO] Outlier dihapus: {before - len(df)} baris")
    return df


def save_processed_data(df: pd.DataFrame, output_path: str) -> None:
    """Simpan data yang sudah bersih ke folder processed."""
    df.to_csv(output_path, index=False)
    print(f"[INFO] Data tersimpan ke: {output_path}")


if __name__ == "__main__":
    df = load_raw_data("data/raw/dataset.csv")
    df = handle_missing_values(df)
    # df = remove_outliers(df, column="demand")  # sesuaikan nama kolom
    save_processed_data(df, "data/processed/dataset_clean.csv")
