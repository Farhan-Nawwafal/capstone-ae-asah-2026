"""REST API FastAPI untuk model AI Bengkel Terus Jaya Motor.

Jalankan:  uvicorn api.main:app --reload --port 8000     (dari root repo)
Dokumentasi interaktif: http://localhost:8000/docs
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

try:  # .env hanya untuk pengembangan lokal
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # pragma: no cover
    pass

from .genai_service import StockSummaryGenerator
from .model_service import ModelNotLoaded, ModelService
from .schemas import (DemandResponse, HealthResponse, ItemInput, LarisResponse, RestockInput,
                      RestockResponse, StockSummaryRequest, StockSummaryResponse)

log = logging.getLogger("api")


def create_app(model_service: ModelService | None = None,
               generator: StockSummaryGenerator | None = None) -> FastAPI:
    svc = model_service or ModelService()
    gen = generator or StockSummaryGenerator()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            svc.load()
        except ModelNotLoaded as exc:
            log.error("%s", exc)
        yield

    app = FastAPI(
        title="Bengkel Terus Jaya Motor — AI API",
        version="1.0.0",
        description="Prediksi permintaan mingguan, klasifikasi barang laris, rekomendasi restock, "
                    "dan ringkasan stok generatif (Gemini).",
        lifespan=lifespan,
    )
    origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])
    app.state.svc, app.state.gen = svc, gen

    # ------------------------- error handling seragam ------------------------- #
    def _err(status: int, code: str, message: str, details=None) -> JSONResponse:
        return JSONResponse(status_code=status,
                            content={"error": {"code": code, "message": message, "details": details}})

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        details = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"), "message": e["msg"]}
                   for e in exc.errors()]
        return _err(422, "VALIDATION_ERROR", "Input tidak valid.", details)

    @app.exception_handler(HTTPException)
    async def _http(_: Request, exc: HTTPException):
        return _err(exc.status_code, "HTTP_ERROR", str(exc.detail))

    @app.exception_handler(ModelNotLoaded)
    async def _no_model(_: Request, exc: ModelNotLoaded):
        return _err(503, "MODEL_UNAVAILABLE", str(exc))

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception):
        log.exception("Kesalahan tak terduga")
        return _err(500, "INTERNAL_ERROR", "Terjadi kesalahan pada server.")

    def _check_kategori(item: ItemInput) -> None:
        if svc.loaded and svc.normalize_kategori(item.kategori) is None:
            raise HTTPException(422, f"kategori '{item.kategori}' tidak dikenal. "
                                     f"Kategori valid: {', '.join(svc.kategori_list)}")

    # ------------------------------ endpoint ------------------------------ #
    @app.get("/health", response_model=HealthResponse, tags=["sistem"])
    def health():
        ok = svc.loaded
        return HealthResponse(status="ok" if ok else "degraded", model_loaded=ok,
                              genai_configured=gen.configured,
                              detail=None if ok else "model belum dimuat; jalankan python -m src.train")

    @app.get("/model/info", tags=["sistem"])
    def model_info():
        if not svc.loaded:
            raise ModelNotLoaded("model belum dimuat")
        keep = ("regression_model", "classification_model", "target_regression", "target_classification",
                "laris_threshold", "kategori_list", "periods", "n_items", "created_at", "sklearn_version",
                "final_test_metrics_regression", "final_test_metrics_classification", "note")
        return {k: svc.meta[k] for k in keep if k in svc.meta}

    @app.post("/predict/demand", response_model=DemandResponse, tags=["prediksi"])
    def predict_demand(item: ItemInput):
        _check_kategori(item)
        pred, wk = svc.predict_demand(item)
        return DemandResponse(kode_barang=item.kode_barang, nama_barang=item.nama_barang, minggu_target=wk,
                              prediksi_permintaan_minggu_depan=round(pred, 2),
                              simpangan_residual_mingguan=round(float(svc.meta["sigma_resid_weekly"]), 2),
                              model=svc.meta["regression_model"])

    @app.post("/predict/laris", response_model=LarisResponse, tags=["prediksi"])
    def predict_laris(item: ItemInput):
        _check_kategori(item)
        p, wk = svc.predict_laris(item)
        return LarisResponse(kode_barang=item.kode_barang, nama_barang=item.nama_barang, minggu_target=wk,
                             probabilitas_laris=round(p, 4), laris=p >= 0.5,
                             definisi_laris=svc.meta["target_classification"],
                             model=svc.meta["classification_model"])

    @app.post("/recommend/restock", response_model=RestockResponse, tags=["rekomendasi"])
    def recommend_restock(item: RestockInput):
        _check_kategori(item)
        return svc.restock(item)

    @app.post("/generate/stock-summary", response_model=StockSummaryResponse, tags=["generatif"])
    def stock_summary(req: StockSummaryRequest):
        for it in req.items:
            _check_kategori(it)
        rows = [svc.restock(it) for it in req.items]
        res = gen.generate(rows)
        return StockSummaryResponse(ringkasan=res.text, sumber_teks=res.source, peringatan=res.warning,
                                    model_genai=res.model, items=rows)

    return app


app = create_app()
