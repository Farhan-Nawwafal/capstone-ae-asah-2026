"""Preprocessing & feature engineering untuk model prediksi permintaan mingguan.

Satu-satunya sumber logika fitur: dipakai oleh training DAN oleh REST API, supaya
fitur saat inferensi identik dengan fitur saat training (tidak ada train/serve skew).

Unit analisis: (barang, minggu). Minggu dimulai hari Senin.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Konfigurasi
# --------------------------------------------------------------------------- #
KATEGORI_JASA = {"Jasa Bubut"}   # layanan, bukan barang fisik (sama dengan keputusan tim DS)
MAX_QTY_PER_BARIS = 30           # batas atas jumlah wajar per baris penjualan (lihat README)
WINDOW = 8                       # panjang riwayat mingguan yang dipakai sebagai fitur

NUM_FEATURES = (
    [f"lag_{k}" for k in range(1, WINDOW + 1)]
    + ["roll_mean_4", "roll_mean_8", "roll_std_8", "nonzero_share_8",
       "weeks_since_last_sale", "trend_4v4", "hist_mean",
       "harga_beli", "harga_jual", "margin_pct", "stok_minimum",
       "week_of_year", "month"]
)
CAT_FEATURES = ["kategori"]
FEATURES = NUM_FEATURES + CAT_FEATURES


# --------------------------------------------------------------------------- #
# 1. Load & cleaning
# --------------------------------------------------------------------------- #
def load_raw(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    barang = pd.read_csv(data_dir / "barang_clean.csv")
    stok = pd.read_csv(data_dir / "pergerakan_stok_clean.csv", parse_dates=["tanggal"])
    return barang, stok


@dataclass
class CleaningReport:
    baris_awal: int = 0
    bukan_keluar: int = 0
    jumlah_nol: int = 0
    jumlah_outlier: int = 0
    barang_jasa: int = 0
    baris_akhir: int = 0
    catatan: list[str] = field(default_factory=list)

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "langkah": [
                    "Baris awal pergerakan_stok",
                    "Dibuang: jenis = 'masuk' (bukan penjualan)",
                    "Dibuang: jumlah <= 0",
                    f"Dibuang: jumlah > {MAX_QTY_PER_BARIS} (outlier)",
                    "Dibuang: barang kategori jasa (Jasa Bubut)",
                    "Baris penjualan fisik valid",
                ],
                "jumlah_baris": [self.baris_awal, self.bukan_keluar, self.jumlah_nol,
                                 self.jumlah_outlier, self.barang_jasa, self.baris_akhir],
            }
        )


def clean_sales(barang: pd.DataFrame, stok: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Ambil penjualan (pergerakan 'keluar') barang fisik yang valid.

    Pergerakan stok dipakai (bukan transaksi_detail) karena: (a) punya tanggal untuk semua
    baris, sedangkan ~3.300 baris transaksi_detail yatim (transaksi_id tidak ada di tabel
    transaksi) dan 578 baris barang_id kosong; (b) barang_id selalu terisi & ada di master.
    """
    rep = CleaningReport(baris_awal=len(stok))
    df = stok.copy()
    df["jenis"] = df["jenis"].str.strip().str.lower()

    rep.bukan_keluar = int((df["jenis"] != "keluar").sum())
    df = df[df["jenis"] == "keluar"]

    rep.jumlah_nol = int((df["jumlah"] <= 0).sum())
    df = df[df["jumlah"] > 0]

    rep.jumlah_outlier = int((df["jumlah"] > MAX_QTY_PER_BARIS).sum())
    df = df[df["jumlah"] <= MAX_QTY_PER_BARIS]

    fisik_ids = set(barang.loc[~barang["kategori"].str.strip().str.title().isin(KATEGORI_JASA), "id"])
    rep.barang_jasa = int((~df["barang_id"].isin(fisik_ids)).sum())
    df = df[df["barang_id"].isin(fisik_ids)]

    rep.baris_akhir = len(df)
    return df.reset_index(drop=True), rep


# --------------------------------------------------------------------------- #
# 2. Panel mingguan (barang x minggu), zero-filled
# --------------------------------------------------------------------------- #
def build_weekly_panel(barang: pd.DataFrame, sales: pd.DataFrame) -> pd.DataFrame:
    """Permintaan mingguan per barang. Minggu terakhir yang tidak penuh dibuang."""
    s = sales.copy()
    s["week_start"] = s["tanggal"].dt.to_period("W-SUN").dt.start_time.dt.normalize()

    last_day = s["tanggal"].max().normalize()
    last_full_week_start = last_day.to_period("W-SUN").start_time.normalize()
    # minggu terakhir penuh hanya jika data mencapai hari Minggu; jika tidak, buang
    if last_day.dayofweek != 6:
        keep_until = last_full_week_start - pd.Timedelta(days=7)
    else:
        keep_until = last_full_week_start
    s = s[s["week_start"] <= keep_until]

    first = s["week_start"].min()
    weeks = pd.date_range(first, keep_until, freq="W-MON")
    items = sorted(s["barang_id"].unique())

    agg = (s.groupby(["barang_id", "week_start"])
             .agg(demand=("jumlah", "sum"), n_baris=("jumlah", "size"))
             .reset_index())
    grid = pd.MultiIndex.from_product([items, weeks], names=["barang_id", "week_start"]).to_frame(index=False)
    panel = grid.merge(agg, how="left", on=["barang_id", "week_start"]).fillna({"demand": 0, "n_baris": 0})
    panel["demand"] = panel["demand"].astype(float)

    static = barang.assign(kategori=barang["kategori"].str.strip().str.title())[
        ["id", "kode_barang", "nama", "kategori", "harga_beli", "harga_jual", "stok_minimum"]
    ].rename(columns={"id": "barang_id"})
    return panel.merge(static, on="barang_id", how="left")


# --------------------------------------------------------------------------- #
# 3. Fitur dari jendela riwayat (dipakai training & API)
# --------------------------------------------------------------------------- #
def window_features(windows: np.ndarray, hist_mean: np.ndarray) -> pd.DataFrame:
    """Hitung fitur dinamis dari riwayat.

    windows   : array (n, WINDOW), urutan OLDEST -> NEWEST (kolom terakhir = minggu lalu)
    hist_mean : array (n,), rata-rata permintaan mingguan historis barang tsb
    """
    w = np.asarray(windows, dtype=float)
    if w.ndim != 2 or w.shape[1] != WINDOW:
        raise ValueError(f"windows harus berbentuk (n, {WINDOW})")
    out = {f"lag_{k}": w[:, -k] for k in range(1, WINDOW + 1)}
    out["roll_mean_4"] = w[:, -4:].mean(axis=1)
    out["roll_mean_8"] = w.mean(axis=1)
    out["roll_std_8"] = w.std(axis=1, ddof=0)
    out["nonzero_share_8"] = (w > 0).mean(axis=1)

    nz = w > 0
    last_nz_from_end = np.where(nz.any(axis=1), np.argmax(nz[:, ::-1], axis=1) + 1, WINDOW + 1)
    out["weeks_since_last_sale"] = last_nz_from_end.astype(float)
    out["trend_4v4"] = w[:, -4:].mean(axis=1) - w[:, :4].mean(axis=1)
    out["hist_mean"] = np.asarray(hist_mean, dtype=float)
    return pd.DataFrame(out)


def static_and_calendar_features(
    harga_beli, harga_jual, stok_minimum, kategori, target_week_start
) -> pd.DataFrame:
    hb = np.asarray(harga_beli, dtype=float)
    hj = np.asarray(harga_jual, dtype=float)
    tw = pd.to_datetime(pd.Series(target_week_start))
    return pd.DataFrame(
        {
            "harga_beli": hb,
            "harga_jual": hj,
            "margin_pct": (hj - hb) / np.where(hb > 0, hb, np.nan),
            "stok_minimum": np.asarray(stok_minimum, dtype=float),
            "week_of_year": tw.dt.isocalendar().week.astype(float).to_numpy(),
            "month": tw.dt.month.astype(float).to_numpy(),
            "kategori": pd.Series(kategori).astype(str).str.strip().str.title().to_numpy(),
        }
    )


def make_feature_frame(windows, hist_mean, harga_beli, harga_jual, stok_minimum, kategori,
                       target_week_start) -> pd.DataFrame:
    """Gabungkan semua fitur dengan urutan kolom = FEATURES."""
    dyn = window_features(windows, hist_mean)
    sta = static_and_calendar_features(harga_beli, harga_jual, stok_minimum, kategori, target_week_start)
    return pd.concat([dyn, sta], axis=1)[FEATURES]


def build_supervised_dataset(panel: pd.DataFrame) -> pd.DataFrame:
    """Ubah panel menjadi baris supervised: fitur dari WINDOW minggu sebelum t, target = demand minggu t.

    Hanya memakai informasi sebelum minggu target, jadi tidak ada kebocoran data (leakage).
    """
    rows_w, rows_h, meta = [], [], []
    for bid, g in panel.sort_values("week_start").groupby("barang_id", sort=False):
        y = g["demand"].to_numpy()
        ws = g["week_start"].to_numpy()
        r = g.iloc[0]
        for t in range(WINDOW, len(y)):
            rows_w.append(y[t - WINDOW:t])
            rows_h.append(y[:t].mean())
            meta.append((bid, r["kode_barang"], r["nama"], r["kategori"], r["harga_beli"],
                         r["harga_jual"], r["stok_minimum"], ws[t], y[t]))
    meta = pd.DataFrame(meta, columns=["barang_id", "kode_barang", "nama", "kategori", "harga_beli",
                                       "harga_jual", "stok_minimum", "week_start", "demand"])
    X = make_feature_frame(np.vstack(rows_w), np.array(rows_h), meta["harga_beli"], meta["harga_jual"],
                           meta["stok_minimum"], meta["kategori"], meta["week_start"])
    return pd.concat([meta[["barang_id", "kode_barang", "nama", "week_start", "demand"]], X], axis=1)


# --------------------------------------------------------------------------- #
# 4. Split berbasis waktu
# --------------------------------------------------------------------------- #
def time_split(df: pd.DataFrame, val_start: str, test_start: str):
    """train < val_start <= val < test_start <= test. Tidak diacak: model tidak boleh melihat masa depan."""
    vs, ts = pd.Timestamp(val_start), pd.Timestamp(test_start)
    tr = df[df["week_start"] < vs]
    va = df[(df["week_start"] >= vs) & (df["week_start"] < ts)]
    te = df[df["week_start"] >= ts]
    return tr.copy(), va.copy(), te.copy()
