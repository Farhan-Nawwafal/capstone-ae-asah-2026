"""Kontrak request/response REST API (Pydantic v2)."""
from __future__ import annotations

from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ItemInput(BaseModel):
    """Data satu barang. Semua nilai bisa diambil FS dari Firestore (master barang + riwayat penjualan)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    kode_barang: Optional[str] = Field(None, max_length=50, examples=["BRG-019"])
    nama_barang: Optional[str] = Field(None, max_length=120, examples=["Oli Texal 1 liter"])
    kategori: str = Field(..., min_length=1, max_length=50, examples=["Oli"])
    harga_beli: float = Field(..., gt=0, le=1e9, allow_inf_nan=False, examples=[50000])
    harga_jual: float = Field(..., gt=0, le=1e9, allow_inf_nan=False, examples=[61000])
    stok_minimum: int = Field(..., ge=0, le=100_000, examples=[4])
    penjualan_8_minggu_terakhir: list[float] = Field(
        ..., min_length=8, max_length=8,
        description="Unit terjual per minggu, 8 minggu terakhir, URUT dari yang TERLAMA ke TERBARU "
                    "(elemen terakhir = minggu lalu). Minggu tanpa penjualan diisi 0.",
        examples=[[2, 0, 3, 4, 1, 2, 5, 3]],
    )
    rata_rata_mingguan_historis: float = Field(
        ..., ge=0, le=10_000, allow_inf_nan=False,
        description="Rata-rata unit terjual per minggu sejak barang mulai dijual.", examples=[2.4],
    )
    tanggal_target: Optional[date] = Field(
        None, description="Tanggal apa pun di minggu yang ingin diprediksi. Default: hari ini (minggu berjalan)."
    )

    @field_validator("penjualan_8_minggu_terakhir")
    @classmethod
    def _non_negative(cls, v: list[float]) -> list[float]:
        for x in v:
            if x != x or x in (float("inf"), float("-inf")):
                raise ValueError("nilai penjualan harus berupa angka berhingga")
            if x < 0:
                raise ValueError("jumlah penjualan mingguan tidak boleh negatif")
            if x > 10_000:
                raise ValueError("jumlah penjualan mingguan terlalu besar (maks 10000)")
        return v


class RestockInput(ItemInput):
    stok_saat_ini: int = Field(..., ge=0, le=1_000_000, examples=[3])
    lead_time_minggu: int = Field(1, ge=1, le=8, description="Lama pesanan sampai barang tiba (minggu).")
    cakupan_minggu: int = Field(4, ge=1, le=12, description="Pesanan diisi sampai cukup untuk N minggu permintaan.")


class StockSummaryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[RestockInput] = Field(..., min_length=1, max_length=30)


# ------------------------------- response ------------------------------- #
class DemandResponse(BaseModel):
    kode_barang: Optional[str]
    nama_barang: Optional[str]
    minggu_target: date
    prediksi_permintaan_minggu_depan: float = Field(..., description="Unit/minggu (>= 0)")
    simpangan_residual_mingguan: float
    model: str


class LarisResponse(BaseModel):
    kode_barang: Optional[str]
    nama_barang: Optional[str]
    minggu_target: date
    probabilitas_laris: float
    laris: bool
    definisi_laris: str
    model: str


class RestockResponse(BaseModel):
    kode_barang: Optional[str]
    nama_barang: Optional[str]
    minggu_target: date
    status: Literal["KRITIS", "PERLU_RESTOCK", "AMAN"]
    stok_saat_ini: int
    stok_minimum: int
    prediksi_permintaan_mingguan: float
    titik_pesan_ulang: float
    jumlah_rekomendasi_beli: int
    penjelasan: str
    model: str


class StockSummaryResponse(BaseModel):
    ringkasan: str
    sumber_teks: Literal["gemini", "fallback"]
    peringatan: Optional[str] = None
    model_genai: Optional[str] = None
    items: list[RestockResponse]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    genai_configured: bool
    detail: Optional[str] = None
