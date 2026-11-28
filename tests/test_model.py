"""Uji model pada data yang TIDAK dipakai training (periode test) + paritas fitur train vs API."""
import numpy as np
import pytest

from src.modeling import classification_models, clf_metrics, reg_metrics, regression_models
from src.preprocessing import (FEATURES, build_supervised_dataset, build_weekly_panel, clean_sales,
                               load_raw, time_split)
from src.train import ROOT, TEST_START, VAL_START

DATA = ROOT / "data" / "raw"
pytestmark = pytest.mark.skipif(not (DATA / "pergerakan_stok_clean.csv").exists(), reason="dataset tidak ada")


@pytest.fixture(scope="module")
def splits():
    barang, stok = load_raw(DATA)
    sales, _ = clean_sales(barang, stok)
    panel = build_weekly_panel(barang, sales)
    ds = build_supervised_dataset(panel)
    return panel, ds, time_split(ds, VAL_START, TEST_START)


def test_no_overlap_between_splits(splits):
    _, _, (tr, va, te) = splits
    assert tr.week_start.max() < va.week_start.min() <= va.week_start.max() < te.week_start.min()
    assert len(tr) > 0 and len(va) > 0 and len(te) > 0


def test_no_leakage_features_use_only_past(splits):
    """lag_1 baris minggu t harus sama dengan permintaan minggu t-1 barang yang sama."""
    panel, ds, _ = splits
    one = ds[ds.barang_id == ds.barang_id.iloc[0]].sort_values("week_start").reset_index(drop=True)
    assert np.allclose(one["lag_1"].iloc[1:].to_numpy(), one["demand"].iloc[:-1].to_numpy())


def test_cleaning_removes_invalid_quantities(splits):
    barang, stok = load_raw(DATA)
    sales, rep = clean_sales(barang, stok)
    assert sales["jumlah"].between(1, 30).all()
    assert rep.baris_akhir == len(sales) > 0


def test_holdout_regression_not_worse_than_naive_baselines(splits):
    _, _, (tr, va, te) = splits
    import json
    import pandas as pd
    best = json.loads((ROOT / "models" / "metadata.json").read_text())["regression_model"]
    trva = pd.concat([tr, va])
    model = regression_models()[best].fit(trva[FEATURES], trva["demand"])
    m = reg_metrics(te["demand"], model.predict(te[FEATURES]))
    naive_lag1 = reg_metrics(te["demand"], te["lag_1"])
    naive_avg4 = reg_metrics(te["demand"], te["roll_mean_4"])
    const = reg_metrics(te["demand"], np.full(len(te), trva["demand"].mean()))
    assert m["MAE"] < naive_lag1["MAE"] and m["MAE"] < naive_avg4["MAE"]
    assert m["RMSE"] <= const["RMSE"] * 1.02          # tidak jauh lebih buruk dari konstanta
    assert (model.predict(te[FEATURES]) >= -0.5).all() # prediksi tidak absurd


def test_holdout_classifier_outputs_valid_probabilities(splits):
    _, _, (tr, va, te) = splits
    import json
    import pandas as pd
    meta = json.loads((ROOT / "models" / "metadata.json").read_text())
    thr = meta["laris_threshold"]
    trva = pd.concat([tr, va])
    clf = classification_models()[meta["classification_model"]].fit(trva[FEATURES], (trva["demand"] >= thr).astype(int))
    p = clf.predict_proba(te[FEATURES])[:, 1]
    assert ((p >= 0) & (p <= 1)).all()
    m = clf_metrics((te["demand"] >= thr).astype(int), p)
    assert m["ROC-AUC"] > 0.45                          # tidak anti-prediktif (lihat README: sinyal data lemah)


def test_api_features_identical_to_training_features(splits):
    """Fitur yang dihitung API untuk satu baris harus sama persis dengan fitur training."""
    from api.model_service import ModelService
    from api.schemas import ItemInput
    _, ds, _ = splits
    row = ds.iloc[500]
    w = [row[f"lag_{k}"] for k in range(8, 0, -1)]   # urut terlama -> terbaru
    svc = ModelService()
    svc.load()
    item = ItemInput(kategori=row["kategori"], harga_beli=row["harga_beli"], harga_jual=row["harga_jual"],
                     stok_minimum=int(row["stok_minimum"]), penjualan_8_minggu_terakhir=w,
                     rata_rata_mingguan_historis=row["hist_mean"], tanggal_target=row["week_start"].date())
    X, _ = svc._features(item)
    for col in FEATURES:
        if col == "kategori":
            assert X[col].iloc[0] == row[col]
        else:
            assert X[col].iloc[0] == pytest.approx(float(row[col]), rel=1e-9, abs=1e-9), col
