"""Memuat artefak model & menghitung prediksi / rekomendasi restock."""
from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

from src.preprocessing import WINDOW, make_feature_frame

DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


class ModelNotLoaded(RuntimeError):
    pass


def week_start_of(d: Optional[date]) -> date:
    d = d or date.today()
    return d - timedelta(days=d.weekday())


class ModelService:
    def __init__(self, models_dir: str | Path | None = None):
        self.dir = Path(models_dir or DEFAULT_MODELS_DIR)
        self.reg = None
        self.clf = None
        self.meta: dict = {}

    # ----- lifecycle ----- #
    def load(self) -> None:
        for f in ("regressor.joblib", "classifier.joblib", "metadata.json"):
            if not (self.dir / f).exists():
                raise ModelNotLoaded(f"artefak model tidak ditemukan: {self.dir / f} "
                                     f"(jalankan `python -m src.train`)")
        self.reg = joblib.load(self.dir / "regressor.joblib")
        self.clf = joblib.load(self.dir / "classifier.joblib")
        self.meta = json.loads((self.dir / "metadata.json").read_text())

    @property
    def loaded(self) -> bool:
        return self.reg is not None and self.clf is not None

    def _require(self) -> None:
        if not self.loaded:
            raise ModelNotLoaded("model belum dimuat")

    @property
    def kategori_list(self) -> list[str]:
        return list(self.meta.get("kategori_list", []))

    def normalize_kategori(self, kategori: str) -> Optional[str]:
        k = kategori.strip().title()
        return k if k in self.kategori_list else None

    # ----- fitur ----- #
    def _features(self, item) -> tuple:
        wk = week_start_of(item.tanggal_target)
        X = make_feature_frame(
            np.array([item.penjualan_8_minggu_terakhir], dtype=float),
            np.array([item.rata_rata_mingguan_historis], dtype=float),
            [item.harga_beli], [item.harga_jual], [item.stok_minimum],
            [self.normalize_kategori(item.kategori) or item.kategori], [wk],
        )
        return X, wk

    # ----- prediksi ----- #
    def predict_demand(self, item) -> tuple[float, date]:
        self._require()
        X, wk = self._features(item)
        pred = float(self.reg.predict(X)[0])
        return max(0.0, pred), wk

    def predict_laris(self, item) -> tuple[float, date]:
        self._require()
        X, wk = self._features(item)
        return float(self.clf.predict_proba(X)[0, 1]), wk

    def restock(self, item) -> dict:
        """Kebijakan (s, S) sederhana di atas prediksi permintaan mingguan.

        ROP   = mu * lead_time + safety(lead_time)
        S     = mu * cakupan   + safety(cakupan)
        safety(L) = max(z * sigma * sqrt(L), stok_minimum)
        """
        mu, wk = self.predict_demand(item)
        sigma = float(self.meta["sigma_resid_weekly"])
        z = float(self.meta.get("z_service_level", 1.2816))
        L, C = item.lead_time_minggu, item.cakupan_minggu

        safety_L = max(z * sigma * math.sqrt(L), item.stok_minimum)
        safety_C = max(z * sigma * math.sqrt(C), item.stok_minimum)
        rop = mu * L + safety_L
        order_up_to = mu * C + safety_C

        if item.stok_saat_ini <= item.stok_minimum:
            status = "KRITIS"
        elif item.stok_saat_ini <= rop:
            status = "PERLU_RESTOCK"
        else:
            status = "AMAN"
        qty = 0 if status == "AMAN" else max(0, math.ceil(order_up_to - item.stok_saat_ini))

        if status == "AMAN":
            why = (f"Stok {item.stok_saat_ini} di atas titik pesan ulang {rop:.1f} unit "
                   f"(prediksi {mu:.1f} unit/minggu).")
        else:
            batas = (f"stok minimum {item.stok_minimum}" if status == "KRITIS"
                     else f"titik pesan ulang {rop:.1f}")
            why = (f"Stok {item.stok_saat_ini} <= {batas}. "
                   f"Untuk menutup {C} minggu (prediksi {mu:.1f} unit/minggu + cadangan {safety_C:.1f}) "
                   f"disarankan membeli {qty} unit.")
        return {
            "kode_barang": item.kode_barang, "nama_barang": item.nama_barang, "minggu_target": wk,
            "status": status, "stok_saat_ini": item.stok_saat_ini, "stok_minimum": item.stok_minimum,
            "prediksi_permintaan_mingguan": round(mu, 2), "titik_pesan_ulang": round(rop, 1),
            "jumlah_rekomendasi_beli": int(qty), "penjelasan": why,
            "model": self.meta.get("regression_model", "?"),
        }
