"""
api/main.py
===========
FastAPI service PolaStok — endpoint prediksi stok UMKM.

Endpoints:
  GET  /           → status API
  GET  /health     → health check (untuk Cloud Run)
  GET  /products   → daftar produk yang tersedia
  POST /predict    → prediksi sales N hari ke depan
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal, Optional
import os

from src.predict import predict_future, PRODUCT_MAP

# ===========================================================
# INISIALISASI APP
# ===========================================================
app = FastAPI(
    title="PolaStok Forecasting API",
    description="API prediksi penjualan dan stok untuk UMKM",
    version="1.0.0",
)


# ===========================================================
# SCHEMA REQUEST & RESPONSE
# ===========================================================
class PredictRequest(BaseModel):
    nama_produk: str = Field(
        ...,
        example="Produk A",
        description="Nama produk sesuai daftar /products"
    )
    horizon_days: Literal[7, 14, 30] = Field(
        default=7,
        description="Horizon prediksi: 7, 14, atau 30 hari ke depan"
    )
    model_type: Literal["rf", "lstm", "both"] = Field(
        default="rf",
        description="Model yang digunakan: rf (Random Forest), lstm, atau both"
    )


class PredictResponse(BaseModel):
    status       : str
    produk       : str
    horizon_days : int
    model        : str
    rf           : Optional[list[int]]
    lstm         : Optional[list[int]]
    dates        : list[str]


# ===========================================================
# ENDPOINTS
# ===========================================================
@app.get("/")
def root():
    """Cek status API."""
    return {
        "status" : "ok",
        "service": "PolaStok Forecasting API",
        "version": "1.0.0",
        "docs"   : "/docs",
    }


@app.get("/health")
def health_check():
    """
    Health check endpoint untuk Cloud Run.
    Cloud Run memanggil endpoint ini secara berkala.
    Harus mengembalikan 200 agar instance dianggap sehat.
    """
    return {"status": "healthy"}


@app.get("/products")
def get_products():
    """Daftar nama produk yang tersedia untuk diprediksi."""
    return {
        "status"  : "ok",
        "products": list(PRODUCT_MAP.keys()),
        "total"   : len(PRODUCT_MAP),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """
    Prediksi penjualan N hari ke depan.

    - **nama_produk**: nama produk dari daftar /products
    - **horizon_days**: 7, 14, atau 30 hari
    - **model_type**: rf (default), lstm, atau both
    """
    try:
        result = predict_future(
            nama_produk  = request.nama_produk,
            horizon_days = request.horizon_days,
            model_type   = request.model_type,
        )
        return {
            "status"      : "success",
            "produk"      : result["produk"],
            "horizon_days": result["horizon_days"],
            "model"       : result["model"],
            "rf"          : result["rf"],
            "lstm"        : result["lstm"],
            "dates"       : result["dates"],
        }
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Model file tidak ditemukan: {str(e)}. "
                   f"Pastikan semua file di folder models/ sudah tersedia."
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
