# 🤖 PolaStok ML

Model Machine Learning untuk prediksi stok dan *demand forecasting* pada sistem PolaStok.

---

## 📁 Struktur Folder

```
polastok-ml/
├── data/
│   ├── raw/               # Dataset mentah (dari Kaggle, jangan diubah)
│   └── processed/         # Data setelah cleaning & preprocessing
├── notebooks/             # Jupyter Notebook untuk eksplorasi & eksperimen
│   ├── 01_eda.ipynb
│   ├── 02_baseline_model.ipynb
│   └── 03_tuning.ipynb
├── src/
│   ├── preprocessing.py   # Pipeline cleaning & transformasi data
│   ├── train.py           # Script untuk training model
│   └── evaluate.py        # Evaluasi model (MAE, RMSE)
├── models/
│   └── model.pkl          # File model terlatih (output dari training)
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup Environment

```bash
# 1. Clone repo
git clone https://github.com/PolaStok/polastok-ml.git
cd polastok-ml

# 2. Buat virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Jalankan Jupyter Notebook
jupyter notebook
```

---

## 🚀 Cara Menjalankan

### Training Model
```bash
python src/train.py
```
Output: file `models/model.pkl` akan diperbarui.

### Evaluasi Model
```bash
python src/evaluate.py
```
Output: nilai MAE dan RMSE dicetak ke terminal.

---

## 📦 Mengekspor Model ke polastok-web

Setelah training selesai, copy file model ke repo web:

```bash
cp models/model.pkl ../polastok-web/models/model.pkl
```

> ⚠️ Pastikan versi Python dan library (scikit-learn, dll.) di `polastok-web` **sama** agar model tidak error saat di-load.

---

## 📊 Metrik Evaluasi

| Metrik | Keterangan |
|--------|------------|
| MAE    | Mean Absolute Error |
| RMSE   | Root Mean Squared Error |

---

## 🌿 Git Flow

| Branch | Kegunaan |
|--------|----------|
| `main` | Kode stabil / production-ready |
| `dev`  | Branch utama pengembangan |
| `feature/nama-fitur` | Fitur baru (merge ke `dev`) |
