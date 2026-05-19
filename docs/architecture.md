# Dokumentasi Arsitektur Sistem PolaStok (PJK-GM041)

---

## 1. Pendahuluan

**PolaStok** menjawab dua pertanyaan utama untuk UMKM:
1. **"Kapan saya harus pesan ulang barang ini?"** → modul inventaris (ROP)
2. **"Berapa banyak yang akan terjual minggu depan?"** → model forecasting

**Prinsip Desain:**
- **Streamlit-only**: Tanpa backend API terpisah → mudah di-deploy.
- **UMKM-first**: Tampilan untuk pengguna non-teknis.
- **Cache-first**: Semua operasi berat di-cache agar responsif.

---

## 2. Stack Teknologi

| Kategori | Library | Versi |
|---|---|---|
| Framework UI | `streamlit` | 1.35.0 |
| Data Processing | `pandas` | 2.2.2 |
| Data Processing | `numpy` | 1.26.4 |
| Machine Learning | `xgboost` | 2.0.3 |
| Machine Learning | `prophet` | 1.1.5 |
| Machine Learning | `scikit-learn` | 1.5.0 |
| Visualisasi | `plotly` | 5.22.0 |
| Serialisasi Model | `joblib` | 1.4.2 |
| Deployment | Streamlit Community Cloud | — |

> **Penting:** Versi harus konsisten antara lokal dan `requirements.txt`.

---

## 3. Struktur Repositori & Tanggung Jawab File

```
polastok-ml/
├── data/
│   ├── raw/                       # dataset
│   │   └── train.csv              # 5 tahun, 10 toko, 50 item (date, store, item, sales)
│   ├── processed/                 # Output dari clean.py
│   │   └── dataset_clean.csv
│   └── sample/                    # Data kecil untuk demo/testing
│
├── notebooks/                     # Eksplorasi & eksperimen (bukan kode produksi)
│   ├── 01_eda.ipynb
│   ├── 02_baseline_model.ipynb
│   └── 03_tuning.ipynb            # Perbandingan XGBoost vs Prophet
│
├── src/
│   ├── preprocessing/
│   │   └── clean.py               # Imputasi missing, deduplikasi, resampling harian
│   ├── features/
│   │   ├── timeseries.py          # Lag (1/7/14/30), rolling mean, calendar features
│   │   └── inventory.py           # Safety Stock, ROP, classify_stock_status()
│   ├── pipeline/                  # Dipakai langsung oleh Streamlit
│   │   ├── loader.py              # load_data() dengan @st.cache_data
│   │   ├── transformer.py         # Apply fitur inventaris pada data baru
│   │   └── model_loader.py        # load_model() dengan @st.cache_resource
│   ├── inference/
│   │   └── predict.py             # predict_demand(item_id, store_id, horizon)
│   ├── train.py                   # Training XGBoost (dijalankan offline)
│   └── evaluate.py                # Evaluasi: MAE, RMSE, MAPE
│
├── models/
│   └── polastok_forecaster.pkl    # Model terlatih terbaik
│
├── pages/
│   ├── 1_dashboard.py             # KPI & ringkasan status stok
│   ├── 2_inventaris.py            # Tabel stok color-coded
│   ├── 3_prediksi.py              # Grafik forecast Plotly
│   └── 4_ews.py                   # Early Warning System
│
├── app.py                         # Entry point Streamlit
├── requirements.txt
└── README.md
```

---

## 4. Alur Data End-to-End

```
┌──────────────────────────────────────────────────┐
│  FASE 1: PERSIAPAN DATA (Offline, sekali saja)   │
└──────────────────────────────────────────────────┘

[data/raw/train.csv]
       │
       ▼  src/preprocessing/clean.py
       │  • Imputasi missing values (ffill/bfill per store-item)
       │  • Hapus duplikat
       │  • Resampling harian (1 baris per hari per store-item)
       │
       ▼  src/features/timeseries.py
       │  • lag_1, lag_7, lag_14, lag_30
       │  • rolling_mean_7, rolling_mean_30
       │  • day_of_week, month, is_weekend
       │
       ▼  src/features/inventory.py
       │  • avg_daily_demand, std_daily_demand
       │  • safety_stock, rop
       │
       ▼  [data/processed/dataset_clean.csv]
       │
       ▼  src/train.py
       │  • Temporal split (80% train | 20% test)
       │  • Training XGBoost
       │
       ▼  [models/polastok_forecaster.pkl]

┌──────────────────────────────────────────────────┐
│  FASE 2: RUNTIME STREAMLIT (Saat app dibuka)     │
└──────────────────────────────────────────────────┘

[dataset_clean.csv]   +   [polastok_forecaster.pkl]
       │                          │
  @st.cache_data            @st.cache_resource
  loader.py                 model_loader.py
       │                          │
       └────────────┬─────────────┘
                    │
              transformer.py
                    │
               predict.py
              predict_demand(item_id, store_id, horizon)
                    │
              pages/*.py (Streamlit UI)
                    │
              [User UMKM]
```

---

## 5. Logika Inventaris

### Asumsi Sistem

| Parameter | Nilai | Keterangan |
|---|---|---|
| Service Level | 95% | Tidak kehabisan stok 95% dari waktu |
| Z-score | 1.645 | Nilai Z untuk service level 95% |
| Lead Time | 7 hari | Waktu dari order sampai barang tiba |

### Rumus

**Safety Stock:**
$$SS = Z \times \sigma_{demand} \times \sqrt{L}$$

**Reorder Point:**
$$ROP = (\bar{d} \times L) + SS$$

### Klasifikasi Status Stok

| Status | Kondisi | Warna | Aksi |
|---|---|---|---|
| 🔴 **Kritis** | `stok ≤ safety_stock` | `#FF4B4B` | Pesan ulang SEGERA |
| 🟡 **Waspada** | `safety_stock < stok ≤ ROP` | `#FFAA00` | Siapkan pesanan |
| 🟢 **Aman** | `stok > ROP` | `#00B050` | Tidak perlu tindakan |

---

## 6. Strategi Caching & State Management

```python
# src/pipeline/loader.py — untuk DATA
@st.cache_data
def load_data(filepath: str) -> pd.DataFrame:
    ...

# src/pipeline/model_loader.py — untuk OBJEK BERAT (model)
@st.cache_resource
def load_model(path: str):
    ...

# pages/*.py — untuk menyimpan pilihan filter user antar halaman
if "selected_item" not in st.session_state:
    st.session_state.selected_item = 1
```

**Kapan cache harus di-clear?**
- Dataset baru → `st.cache_data.clear()`
- Model baru → `st.cache_resource.clear()`

---

## 7. Spesifikasi Model Forecasting

### Fitur Input

| Kategori | Kolom | Deskripsi |
|---|---|---|
| Lag | `lag_1` | Penjualan 1 hari lalu |
| | `lag_7` | Penjualan 7 hari lalu |
| | `lag_14` | Penjualan 14 hari lalu |
| | `lag_30` | Penjualan 30 hari lalu |
| Rolling | `rolling_mean_7` | Rata-rata 7 hari terakhir |
| | `rolling_mean_30` | Rata-rata 30 hari terakhir |
| Calendar | `day_of_week` | 0=Senin, 6=Minggu |
| | `month` | Bulan (1–12) |
| | `is_weekend` | 1 jika Sabtu/Minggu |
| Identifier | `store` | ID toko (1–10) |
| | `item` | ID item (1–50) |

- **Target:** `sales` (penjualan harian)
- **Output:** Prediksi demand untuk horizon **7, 14, atau 30 hari**

### Perbandingan Model (diisi setelah tuning)

| Model | MAE | RMSE | MAPE | Dipilih? |
|---|---|---|---|---|
| XGBoost | TBD | TBD | TBD | TBD |
| Prophet | TBD | TBD | TBD | TBD |

---

## 8. Standar UI/UX

### Konfigurasi Tema (`.streamlit/config.toml`)
```toml
[theme]
primaryColor             = "#2E86AB"
backgroundColor          = "#F0F4F8"
secondaryBackgroundColor = "#E2E8F0"
textColor                = "#2D3748"
```

### Prinsip UX untuk UMKM
1. **Bahasa awam**: "Prediksi penjualan minggu depan" bukan "model inference result".
2. **Rekomendasi aksi jelas**: "Segera pesan minimal 50 unit produk X".
3. **Mobile-friendly**: Layout responsif — pengguna UMKM sering akses dari HP.

---

## 9. Cara Deploy ke Streamlit Community Cloud

1. Push semua perubahan ke branch `main` di GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Isi: Repository = `PolaStok/polastok-ml`, Branch = `main`, Main file = `app.py`.
4. Klik **Deploy!** — Streamlit otomatis install `requirements.txt`.
5. Tambahkan secrets di **Settings → Secrets** jika diperlukan.

> **Catatan:** `models/polastok_forecaster.pkl` harus sudah ada di repo sebelum deploy.
> Jika ukuran > 100MB, gunakan Git LFS.
