"""
src/features/inventory.py
=========================
Modul kalkulasi logika inventaris PolaStok.

Fungsi utama:
  - calculate_safety_stock()  : Hitung safety stock berdasarkan std demand & lead time
  - calculate_rop()            : Hitung Reorder Point (ROP)
  - classify_stock_status()   : Klasifikasi status stok (Aman/Waspada/Kritis)
  - add_inventory_features()  : Wrapper untuk apply semua kalkulasi ke DataFrame

Asumsi default:
  - Service Level : 95% → Z-score = 1.645
  - Lead Time     : 7 hari

Cara pakai:
  from src.features.inventory import add_inventory_features
  df = add_inventory_features(df, current_stock_col="current_stock")
"""

import pandas as pd
import numpy as np

# --------------------------------------------------------------------------- #
# Konstanta Bisnis                                                             #
# --------------------------------------------------------------------------- #
Z_SCORE_95 = 1.645   # Z-score untuk service level 95%
DEFAULT_LEAD_TIME = 7  # Lead time pengiriman (hari)


# --------------------------------------------------------------------------- #
# 1. Safety Stock                                                              #
# --------------------------------------------------------------------------- #
def calculate_safety_stock(
    std_demand: float | np.ndarray,
    lead_time: int = DEFAULT_LEAD_TIME,
    z_score: float = Z_SCORE_95
) -> float | np.ndarray:
    """
    Hitung Safety Stock (SS).

    Rumus:
        SS = Z × σ_demand × √(lead_time)

    Safety stock adalah buffer/cadangan minimal yang harus selalu ada di gudang
    untuk mengantisipasi variasi permintaan selama lead time.

    Parameters
    ----------
    std_demand : float | np.ndarray
        Standar deviasi penjualan harian historis per item.
    lead_time : int
        Estimasi waktu tunggu pengiriman dalam hari (default: 7).
    z_score : float
        Z-score sesuai target service level (default: 1.645 untuk 95%).

    Returns
    -------
    float | np.ndarray
        Nilai safety stock (dalam satuan unit produk).
    """
    return z_score * std_demand * np.sqrt(lead_time)


# --------------------------------------------------------------------------- #
# 2. Reorder Point (ROP)                                                      #
# --------------------------------------------------------------------------- #
def calculate_rop(
    avg_daily_demand: float | np.ndarray,
    safety_stock: float | np.ndarray,
    lead_time: int = DEFAULT_LEAD_TIME
) -> float | np.ndarray:
    """
    Hitung Reorder Point (ROP).

    Rumus:
        ROP = (AvgDailyDemand × lead_time) + SafetyStock

    ROP adalah titik stok di mana UMKM harus segera melakukan pemesanan ulang
    agar stok tidak habis sebelum pesanan tiba.

    Parameters
    ----------
    avg_daily_demand : float | np.ndarray
        Rata-rata penjualan harian historis per item.
    safety_stock : float | np.ndarray
        Nilai safety stock yang sudah dihitung.
    lead_time : int
        Estimasi waktu tunggu pengiriman dalam hari (default: 7).

    Returns
    -------
    float | np.ndarray
        Nilai Reorder Point (dalam satuan unit produk).
    """
    return (avg_daily_demand * lead_time) + safety_stock


# --------------------------------------------------------------------------- #
# 3. Klasifikasi Status Stok                                                  #
# --------------------------------------------------------------------------- #
def classify_stock_status(
    current_stock: float | np.ndarray,
    safety_stock: float | np.ndarray,
    rop: float | np.ndarray
) -> str | np.ndarray:
    """
    Klasifikasi status stok berdasarkan perbandingan dengan SS dan ROP.

    Aturan Klasifikasi:
      🔴 Kritis  : current_stock <= safety_stock
      🟡 Waspada : safety_stock < current_stock <= rop
      🟢 Aman    : current_stock > rop

    Parameters
    ----------
    current_stock : float | np.ndarray
        Stok aktual saat ini di gudang.
    safety_stock : float | np.ndarray
        Nilai safety stock (batas bawah aman).
    rop : float | np.ndarray
        Nilai Reorder Point (batas pemesanan ulang).

    Returns
    -------
    str | np.ndarray
        Label status: 'Kritis', 'Waspada', atau 'Aman'.
    """
    conditions = [
        current_stock <= safety_stock,
        (current_stock > safety_stock) & (current_stock <= rop),
        current_stock > rop
    ]
    choices = ["Kritis", "Waspada", "Aman"]

    # Mendukung scalar dan array
    if isinstance(current_stock, (int, float)):
        if conditions[0]:
            return "Kritis"
        elif conditions[1]:
            return "Waspada"
        else:
            return "Aman"

    return np.select(conditions, choices, default="Aman")


# --------------------------------------------------------------------------- #
# 4. Wrapper Utama: Add All Inventory Features                                #
# --------------------------------------------------------------------------- #
def add_inventory_features(
    df: pd.DataFrame,
    current_stock_col: str = "current_stock",
    lead_time: int = DEFAULT_LEAD_TIME,
    z_score: float = Z_SCORE_95
) -> pd.DataFrame:
    """
    Hitung semua metrik inventaris dan tambahkan sebagai kolom baru ke DataFrame.

    Kolom yang ditambahkan:
      - avg_daily_demand : Rata-rata penjualan harian per item
      - std_daily_demand : Standar deviasi penjualan harian per item
      - safety_stock     : Nilai safety stock
      - rop              : Nilai Reorder Point
      - stock_status     : Label 'Kritis' / 'Waspada' / 'Aman'

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame yang sudah memiliki kolom 'sales' dan current_stock_col.
    current_stock_col : str
        Nama kolom yang berisi stok aktual saat ini.
    lead_time : int
        Lead time pengiriman (hari).
    z_score : float
        Z-score sesuai service level.

    Returns
    -------
    pd.DataFrame
        DataFrame dengan kolom-kolom inventaris baru.
    """
    print("\n[STEP] Menghitung metrik inventaris...")

    # Kalkulasi statistik per item dari seluruh histori
    item_stats = (
        df.groupby(["store", "item"])["sales"]
          .agg(avg_daily_demand="mean", std_daily_demand="std")
          .reset_index()
    )

    # Hitung safety stock dan ROP
    item_stats["safety_stock"] = calculate_safety_stock(
        std_demand=item_stats["std_daily_demand"],
        lead_time=lead_time,
        z_score=z_score
    ).round(2)

    item_stats["rop"] = calculate_rop(
        avg_daily_demand=item_stats["avg_daily_demand"],
        safety_stock=item_stats["safety_stock"],
        lead_time=lead_time
    ).round(2)

    # Gabungkan ke DataFrame utama
    df = df.merge(item_stats, on=["store", "item"], how="left")

    # Klasifikasi status stok (hanya jika kolom stok aktual tersedia)
    if current_stock_col in df.columns:
        df["stock_status"] = classify_stock_status(
            current_stock=df[current_stock_col].values,
            safety_stock=df["safety_stock"].values,
            rop=df["rop"].values
        )
        print("[INFO] Kolom 'stock_status' berhasil dibuat.")
    else:
        print(f"[WARN] Kolom '{current_stock_col}' tidak ditemukan. "
              "Kolom 'stock_status' tidak dibuat.")

    print("[INFO] Metrik inventaris (avg_demand, safety_stock, rop) berhasil dihitung.\n")
    return df
