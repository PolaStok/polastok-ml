"""
tests/test_predict.py
=====================
Unit test untuk API endpoint /predict.
Menggunakan TestClient dari FastAPI — tidak perlu server berjalan.
Jalankan dengan: pytest tests/ -v
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch
from api.main import app

client = TestClient(app)


# ===========================================================
# TEST ENDPOINT DASAR
# ===========================================================
def test_root():
    res = client.get("/")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "healthy"


def test_get_products():
    res = client.get("/products")
    assert res.status_code == 200
    data = res.json()
    assert "products" in data
    assert isinstance(data["products"], list)
    assert len(data["products"]) > 0


# ===========================================================
# TEST ENDPOINT /predict — RF
# ===========================================================
def test_predict_rf_valid():
    """Happy path: prediksi RF dengan input valid."""
    mock_result = {
        "produk"      : "Produk A",
        "horizon_days": 7,
        "model"       : "rf",
        "rf"          : [45, 50, 48, 52, 47, 55, 49],
        "lstm"        : None,
        "dates"       : ["2018-04-01", "2018-04-02", "2018-04-03",
                         "2018-04-04", "2018-04-05", "2018-04-06", "2018-04-07"],
    }
    with patch("api.main.predict_future", return_value=mock_result):
        res = client.post("/predict", json={
            "nama_produk" : "Produk A",
            "horizon_days": 7,
            "model_type"  : "rf"
        })
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["produk"] == "Produk A"
    assert len(data["rf"]) == 7
    assert data["lstm"] is None


def test_predict_lstm_valid():
    """Happy path: prediksi LSTM dengan input valid."""
    mock_result = {
        "produk"      : "Produk B",
        "horizon_days": 14,
        "model"       : "lstm",
        "rf"          : None,
        "lstm"        : list(range(40, 54)),
        "dates"       : [f"2018-04-{i:02d}" for i in range(1, 15)],
    }
    with patch("api.main.predict_future", return_value=mock_result):
        res = client.post("/predict", json={
            "nama_produk" : "Produk B",
            "horizon_days": 14,
            "model_type"  : "lstm"
        })
    assert res.status_code == 200
    data = res.json()
    assert len(data["lstm"]) == 14
    assert data["rf"] is None


def test_predict_both_models():
    """Prediksi dengan kedua model sekaligus."""
    mock_result = {
        "produk"      : "Produk A",
        "horizon_days": 7,
        "model"       : "both",
        "rf"          : [45, 50, 48, 52, 47, 55, 49],
        "lstm"        : [43, 48, 50, 51, 46, 53, 47],
        "dates"       : ["2018-04-01"] * 7,
    }
    with patch("api.main.predict_future", return_value=mock_result):
        res = client.post("/predict", json={
            "nama_produk" : "Produk A",
            "horizon_days": 7,
            "model_type"  : "both"
        })
    assert res.status_code == 200
    data = res.json()
    assert data["rf"] is not None
    assert data["lstm"] is not None


# ===========================================================
# TEST VALIDASI INPUT
# ===========================================================
def test_predict_invalid_horizon():
    """horizon_days selain 7/14/30 harus ditolak."""
    res = client.post("/predict", json={
        "nama_produk" : "Produk A",
        "horizon_days": 15,   # tidak valid
        "model_type"  : "rf"
    })
    assert res.status_code == 422


def test_predict_invalid_model_type():
    """model_type selain rf/lstm/both harus ditolak."""
    res = client.post("/predict", json={
        "nama_produk" : "Produk A",
        "horizon_days": 7,
        "model_type"  : "xgboost"   # tidak valid
    })
    assert res.status_code == 422


def test_predict_missing_field():
    """Request tanpa nama_produk harus ditolak."""
    res = client.post("/predict", json={
        "horizon_days": 7,
        "model_type"  : "rf"
    })
    assert res.status_code == 422


def test_predict_model_not_found():
    """Simulasi model file tidak ditemukan → 503."""
    with patch("api.main.predict_future", side_effect=FileNotFoundError("model.pkl")):
        res = client.post("/predict", json={
            "nama_produk" : "Produk A",
            "horizon_days": 7,
            "model_type"  : "rf"
        })
    assert res.status_code == 503


def test_predict_server_error():
    """Simulasi error internal → 500."""
    with patch("api.main.predict_future", side_effect=Exception("unexpected")):
        res = client.post("/predict", json={
            "nama_produk" : "Produk A",
            "horizon_days": 7,
            "model_type"  : "rf"
        })
    assert res.status_code == 500
