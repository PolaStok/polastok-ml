"""
src/preprocessing/clean.py
==========================
Pipeline pembersihan dan penyiapan data PolaStok.

Fungsi utama:
  - load_raw_data()       : Memuat dataset Kaggle (train.csv)
  - handle_missing()      : Imputasi missing values (forward-fill, backward-fill)
  - remove_duplicates()   : Hapus baris duplikat
  - resample_daily()      : Agregasi ke level harian per store & item
  - save_processed_data() : Simpan hasil ke data/processed/

Cara pakai (dari root repo):
  python -m src.preprocessing.clean
"""

import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------------------------------- #
# Konstanta Path                                                               #
# --------------------------------------------------------------------------- #
RAW_PATH = Path("data/raw/train.csv")
OUTPUT_PATH = Path("data/processed/dataset_clean.csv")


# --------------------------------------------------------------------------- #
# 1. Load Data                                                                 #
# --------------------------------------------------------------------------- #
def load_raw_data(filepath: str | Path = RAW_PATH) -> pd.DataFrame:
    """
    Muat dataset mentah dari file CSV.

    Dataset: Kaggle Store Item Demand Forecasting Challenge
    Kolom  : date (object), store (int), item (int), sales (int)

    Returns
    -------
    pd.DataFrame
        DataFrame dengan kolom 'date' bertipe datetime.
    """
    df = pd.read_csv(filepath, parse_dates=["date"])
    print(f"[INFO] Data dimuat: {df.shape[0]:,} baris, {df.shape[1]} kolom")
    print(f"[INFO] Rentang tanggal: {df['date'].min()} s/d {df['date'].max()}")
    return df


# --------------------------------------------------------------------------- #
# 2. Handle Missing Values                                                     #
# --------------------------------------------------------------------------- #
def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Deteksi dan imputasi missing values.

    Strategi: forward-fill lalu backward-fill per grup (store, item)
    sehingga imputasi tidak melompat antar produk/toko berbeda.

    Returns
    -------
    pd.DataFrame
        DataFrame tanpa nilai kosong.
    """
    missing_total = df.isnull().sum().sum()
    if missing_total == 0:
        print("[INFO] Tidak ada missing values.")
        return df

    print(f"[WARN] Ditemukan {missing_total} missing values. Menjalankan imputasi...")
    # ffill & bfill per grup — PERBAIKAN: tidak pakai method= (deprecated Pandas 2.x)
    df = (
        df.sort_values(["store", "item", "date"])
          .groupby(["store", "item"], group_keys=False)
          .apply(lambda g: g.ffill().bfill())
    )
    print(f"[INFO] Missing setelah imputasi: {df.isnull().sum().sum()}")
    return df


# --------------------------------------------------------------------------- #
# 3. Hapus Duplikat                                                            #
# --------------------------------------------------------------------------- #
def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Hapus baris duplikat berdasarkan kombinasi (date, store, item).

    Returns
    -------
    pd.DataFrame
        DataFrame tanpa baris duplikat.
    """
    before = len(df)
    df = df.drop_duplicates(subset=["date", "store", "item"])
    dropped = before - len(df)
    if dropped > 0:
        print(f"[WARN] {dropped} baris duplikat dihapus.")
    else:
        print("[INFO] Tidak ada duplikat.")
    return df


# --------------------------------------------------------------------------- #
# 4. Resampling Harian                                                         #
# --------------------------------------------------------------------------- #
def resample_daily(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pastikan setiap kombinasi (store, item) memiliki satu baris per hari.

    Jika ada tanggal yang hilang dalam rentang, baris akan diisi dengan 0
    (asumsi: tidak ada penjualan pada hari tersebut).

    Returns
    -------
    pd.DataFrame
        DataFrame dengan frekuensi harian lengkap per (store, item).
    """
    df = df.set_index("date")
    all_groups = []

    for (store, item), group in df.groupby(["store", "item"]):
        # Reindex ke rentang tanggal harian penuh
        full_range = pd.date_range(
            start=group.index.min(),
            end=group.index.max(),
            freq="D"
        )
        group = group.reindex(full_range)
        group["store"] = store
        group["item"] = item
        group["sales"] = group["sales"].fillna(0).astype(int)
        all_groups.append(group)

    result = pd.concat(all_groups)
    result.index.name = "date"
    result = result.reset_index()
    print(f"[INFO] Setelah resampling harian: {result.shape[0]:,} baris")
    return result


# --------------------------------------------------------------------------- #
# 5. Simpan Hasil                                                              #
# --------------------------------------------------------------------------- #
def save_processed_data(df: pd.DataFrame, output_path: str | Path = OUTPUT_PATH) -> None:
    """
    Simpan DataFrame yang sudah bersih ke folder data/processed/.

    Parameters
    ----------
    df : pd.DataFrame
        Data yang siap disimpan.
    output_path : str | Path
        Path tujuan file CSV.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[INFO] Data tersimpan: {output_path} ({len(df):,} baris)")


# --------------------------------------------------------------------------- #
# Entry Point                                                                  #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    df = load_raw_data()
    df = handle_missing(df)
    df = remove_duplicates(df)
    df = resample_daily(df)
    save_processed_data(df)
    print("\n✅ Preprocessing selesai. Cek data/processed/dataset_clean.csv")
