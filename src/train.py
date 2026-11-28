"""Pipeline training end-to-end.

Jalankan dari root repo:  python -m src.train
Output: models/*.joblib, models/metadata.json, reports/*.csv, reports/figures/*.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .modeling import (classification_models, clf_metrics, compare_classification, compare_regression,
                       pick_best, reg_metrics, regression_models, save_artifacts)
from .preprocessing import (FEATURES, build_supervised_dataset, build_weekly_panel, clean_sales,
                            load_raw, time_split)

ROOT = Path(__file__).resolve().parents[1]
VAL_START = "2025-06-30"    # ~13 minggu validasi
TEST_START = "2025-09-29"   # ~13 minggu test (tidak dipakai untuk memilih model)
Z_SERVICE = 1.2816          # z untuk tingkat layanan 90% (dipakai API untuk safety stock)


def run(data_dir: Path, models_dir: Path, reports_dir: Path, verbose: bool = True) -> dict:
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "figures").mkdir(parents=True, exist_ok=True)

    barang, stok = load_raw(data_dir)
    sales, rep = clean_sales(barang, stok)
    panel = build_weekly_panel(barang, sales)
    ds = build_supervised_dataset(panel)
    tr, va, te = time_split(ds, VAL_START, TEST_START)
    rep.as_frame().to_csv(reports_dir / "cleaning_report.csv", index=False)

    thr = int(np.ceil(tr["demand"].quantile(0.75)))        # ambang "laris" dari data TRAINING saja
    if verbose:
        print(rep.as_frame().to_string(index=False))
        print(f"\npanel {panel.shape}, dataset {ds.shape}; train/val/test = {len(tr)}/{len(va)}/{len(te)}")
        print(f"ambang laris (P75 train) = {thr}; prevalensi train/val/test = "
              f"{(tr.demand>=thr).mean():.3f}/{(va.demand>=thr).mean():.3f}/{(te.demand>=thr).mean():.3f}")

    # ---------------- regresi ----------------
    reg_tab, reg_fit = compare_regression(tr, va, te)
    best_reg = pick_best(reg_tab, "RMSE", higher_is_better=False)
    # ---------------- klasifikasi ----------------
    clf_tab, clf_fit = compare_classification(tr, va, te, thr)
    best_clf = pick_best(clf_tab, "ROC-AUC", higher_is_better=True)
    reg_tab.to_csv(reports_dir / "metrics_regression.csv", index=False)
    clf_tab.to_csv(reports_dir / "metrics_classification.csv", index=False)

    # residual std (validasi, model dipilih fit di train) -> dasar safety stock di API
    sigma = float(np.std(va["demand"] - reg_fit[best_reg].predict(va[FEATURES]), ddof=0))

    # ---------------- refit model terpilih pada train+val, nilai final pada test ----------------
    trva = pd.concat([tr, va])
    reg_final = regression_models()[best_reg].fit(trva[FEATURES], trva["demand"])
    clf_final = classification_models()[best_clf].fit(trva[FEATURES], (trva["demand"] >= thr).astype(int))
    final_reg = reg_metrics(te["demand"], reg_final.predict(te[FEATURES]))
    final_clf = clf_metrics((te["demand"] >= thr).astype(int), clf_final.predict_proba(te[FEATURES])[:, 1])

    # model produksi: refit pada SEMUA data (train+val+test) supaya memakai riwayat terbaru.
    full = pd.concat([tr, va, te])
    reg_prod = regression_models()[best_reg].fit(full[FEATURES], full["demand"])
    clf_prod = classification_models()[best_clf].fit(full[FEATURES], (full["demand"] >= thr).astype(int))

    metadata = {
        "regression_model": best_reg,
        "classification_model": best_clf,
        "target_regression": "jumlah unit terjual per barang pada minggu target",
        "target_classification": f"laris = permintaan minggu target >= {thr} unit",
        "laris_threshold": thr,
        "sigma_resid_weekly": sigma,
        "z_service_level": Z_SERVICE,
        "kategori_list": sorted(ds["kategori"].unique()),
        "periods": {"train": [str(tr.week_start.min().date()), str(tr.week_start.max().date())],
                    "val": [str(va.week_start.min().date()), str(va.week_start.max().date())],
                    "test": [str(te.week_start.min().date()), str(te.week_start.max().date())]},
        "n_rows": {"train": len(tr), "val": len(va), "test": len(te)},
        "n_items": int(ds["barang_id"].nunique()),
        "global_mean_weekly_demand": float(full["demand"].mean()),
        "final_test_metrics_regression": final_reg,
        "final_test_metrics_classification": final_clf,
        "note": "Model produksi di-refit pada seluruh data; metrik test di atas dari model yang di-fit train+val.",
    }
    save_artifacts(models_dir, reg_prod, clf_prod, metadata)

    make_figures(panel, reg_tab, reg_fit[best_reg], va, reports_dir / "figures")
    if verbose:
        pd.set_option("display.width", 250)
        pd.set_option("display.float_format", lambda x: f"{x:.3f}")
        print("\n=== REGRESI ===\n", reg_tab.to_string(index=False))
        print("\n=== KLASIFIKASI ===\n", clf_tab.to_string(index=False))
        print(f"\nTerpilih: regresi = {best_reg} ; klasifikasi = {best_clf}")
        print("Final test (refit train+val):", {k: round(v, 3) for k, v in final_reg.items()},
              {k: round(v, 3) for k, v in final_clf.items()})
        print("sigma residual mingguan:", round(sigma, 3))
    return {"reg_table": reg_tab, "clf_table": clf_tab, "metadata": metadata,
            "splits": (tr, va, te), "best": (best_reg, best_clf)}


def make_figures(panel, reg_tab, best_pipe, va, fig_dir: Path) -> None:
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
    # 1. total permintaan mingguan
    tot = panel.groupby("week_start")["demand"].sum()
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(tot.index, tot.values, color="#2b5c8f", lw=1.4)
    ax.axhline(tot.mean(), color="#999", ls="--", lw=1)
    ax.set_title("Total unit terjual per minggu (barang fisik, setelah cleaning)")
    ax.set_ylabel("unit / minggu")
    fig.tight_layout(); fig.savefig(fig_dir / "01_total_mingguan.png"); plt.close(fig)

    # 2. distribusi permintaan item-minggu
    vc = panel["demand"].clip(upper=15).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.bar(vc.index, vc.values, color="#2b5c8f")
    ax.set_title("Distribusi permintaan per barang per minggu (>=15 digabung)")
    ax.set_xlabel("unit terjual dalam seminggu"); ax.set_ylabel("jumlah (barang, minggu)")
    fig.tight_layout(); fig.savefig(fig_dir / "02_distribusi_permintaan.png"); plt.close(fig)

    # 3. RMSE perbandingan
    t = reg_tab.copy()
    t["short"] = t["Model"].str.replace("Baseline: ", "B: ", regex=False)
    t = t.sort_values("RMSE (val)")
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    y = np.arange(len(t))
    ax.barh(y - 0.2, t["RMSE (val)"], 0.4, label="Validasi", color="#2b5c8f")
    ax.barh(y + 0.2, t["RMSE (test)"], 0.4, label="Test", color="#e67e22")
    ax.set_yticks(y); ax.set_yticklabels(t["short"], fontsize=8); ax.invert_yaxis()
    lo = min(t["RMSE (val)"].min(), t["RMSE (test)"].min())
    ax.set_xlim(lo * 0.9, max(t["RMSE (val)"].max(), t["RMSE (test)"].max()) * 1.02)
    ax.set_xlabel("RMSE (unit/minggu) — makin kecil makin baik"); ax.legend(frameon=False)
    ax.set_title("Perbandingan model regresi (sumbu x tidak mulai dari 0)")
    fig.tight_layout(); fig.savefig(fig_dir / "03_perbandingan_regresi.png"); plt.close(fig)

    # 4. permutation importance model terpilih (validasi)
    pi = permutation_importance(best_pipe, va[FEATURES], va["demand"], n_repeats=5, random_state=42,
                                scoring="neg_root_mean_squared_error", n_jobs=1)
    imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.barh(imp.index, imp.values, color="#2b5c8f")
    ax.set_title("Permutation importance (kenaikan RMSE bila fitur diacak)")
    fig.tight_layout(); fig.savefig(fig_dir / "04_permutation_importance.png"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=ROOT / "data" / "raw", type=Path)
    ap.add_argument("--models-dir", default=ROOT / "models", type=Path)
    ap.add_argument("--reports-dir", default=ROOT / "reports", type=Path)
    a = ap.parse_args()
    run(a.data_dir, a.models_dir, a.reports_dir)
