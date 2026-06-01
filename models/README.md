# Download Model Files

File model tidak disimpan di Git karena ukurannya besar.
Download semua file berikut dari Google Drive, lalu letakkan di folder `models/`.

## Daftar File

| File | Deskripsi | Dipakai oleh |
|---|---|---|
| `polastok_rf_model.pkl` | Random Forest model utama | RF inference |
| `minmax_scaler.pkl` | MinMaxScaler untuk fitur RF | RF inference |
| `feature_names.json` | Urutan 26 nama fitur | RF inference |
| `historical_data.csv` | Data historis 2013–2017 | RF & LSTM inference |
| `polastok_lstm_model.keras` | LSTM model alternatif | LSTM inference |
| `lstm_scaler.pkl` | MinMaxScaler untuk fitur LSTM | LSTM inference |
| `lstm_config.json` | Konfigurasi LSTM (window size, features) | LSTM inference |

## Link Download

> **[Google Drive — PolaStok Models](GANTI_DENGAN_LINK_DRIVE)**

## Cara Download via Script

```bash
# Install gdown jika belum ada
pip install gdown

# Download semua file sekaligus
python scripts/download_models.py
```

## Verifikasi Setelah Download

```bash
ls -lh models/
# Output yang diharapkan:
# -rw-r--r-- polastok_rf_model.pkl      (~6-50 MB)
# -rw-r--r-- minmax_scaler.pkl          (~1 KB)
# -rw-r--r-- feature_names.json         (~1 KB)
# -rw-r--r-- historical_data.csv        (~30 MB)
# -rw-r--r-- polastok_lstm_model.keras  (~1 MB)
# -rw-r--r-- lstm_scaler.pkl            (~1 KB)
# -rw-r--r-- lstm_config.json           (~1 KB)
```
