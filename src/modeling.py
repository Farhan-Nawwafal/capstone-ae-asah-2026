"""Katalog model, evaluasi, dan penyimpanan artefak.

Dua target (keduanya diprediksi untuk MINGGU DEPAN per barang):
  * Regresi      : jumlah unit terjual (permintaan)
  * Klasifikasi  : apakah barang "laris" (permintaan >= ambang P75 data training)
"""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .preprocessing import CAT_FEATURES, FEATURES, NUM_FEATURES, WINDOW

SEED = 42


# --------------------------------------------------------------------------- #
# Pipeline builder
# --------------------------------------------------------------------------- #
def _preprocessor(scale: bool) -> ColumnTransformer:
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        [("num", num, NUM_FEATURES),
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES)]
    )


def regression_models() -> dict[str, Pipeline]:
    return {
        "Ridge (alpha=10)": Pipeline([("pre", _preprocessor(True)), ("m", Ridge(alpha=10.0))]),
        "Random Forest A (depth 6, leaf 30)": Pipeline([("pre", _preprocessor(False)), ("m", RandomForestRegressor(
            n_estimators=300, max_depth=6, min_samples_leaf=30, n_jobs=2, random_state=SEED))]),
        "Random Forest B (depth 12, leaf 10)": Pipeline([("pre", _preprocessor(False)), ("m", RandomForestRegressor(
            n_estimators=300, max_depth=12, min_samples_leaf=10, n_jobs=2, random_state=SEED))]),
        "Grad. Boosting Poisson A (kecil)": Pipeline([("pre", _preprocessor(False)), ("m", HistGradientBoostingRegressor(
            loss="poisson", learning_rate=0.05, max_iter=150, max_leaf_nodes=8, min_samples_leaf=100,
            l2_regularization=1.0, random_state=SEED))]),
        "Grad. Boosting Poisson B (besar)": Pipeline([("pre", _preprocessor(False)), ("m", HistGradientBoostingRegressor(
            loss="poisson", learning_rate=0.05, max_iter=400, max_leaf_nodes=31, min_samples_leaf=20,
            random_state=SEED))]),
    }


def classification_models() -> dict[str, Pipeline]:
    return {
        "Logistic Regression (balanced)": Pipeline([("pre", _preprocessor(True)), ("m", LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=2000, random_state=SEED))]),
        "Random Forest (depth 6, leaf 30)": Pipeline([("pre", _preprocessor(False)), ("m", RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=30, class_weight="balanced",
            n_jobs=2, random_state=SEED))]),
        "Grad. Boosting (kecil)": Pipeline([("pre", _preprocessor(False)), ("m", HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=150, max_leaf_nodes=8, min_samples_leaf=100,
            l2_regularization=1.0, class_weight="balanced", random_state=SEED))]),
    }


# --------------------------------------------------------------------------- #
# Metrik
# --------------------------------------------------------------------------- #
def reg_metrics(y, pred) -> dict[str, float]:
    return {"MAE": mean_absolute_error(y, pred),
            "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
            "R2": r2_score(y, pred)}


def clf_metrics(y, proba, thr: float = 0.5) -> dict[str, float]:
    pred = (np.asarray(proba) >= thr).astype(int)
    return {"Accuracy": accuracy_score(y, pred),
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y, proba),
            "PR-AUC": average_precision_score(y, proba)}


# --------------------------------------------------------------------------- #
# Perbandingan
# --------------------------------------------------------------------------- #
def compare_regression(tr, va, te) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    rows, fitted = [], {}
    baselines = {
        "Baseline: permintaan minggu lalu": "lag_1",
        "Baseline: rata-rata 4 minggu": "roll_mean_4",
        "Baseline: rata-rata 8 minggu": "roll_mean_8",
        "Baseline: rata-rata historis barang": "hist_mean",
    }
    for name, col in baselines.items():
        rows.append({"Model": name, "Jenis": "baseline",
                     **{f"{k} (val)": v for k, v in reg_metrics(va["demand"], va[col]).items()},
                     **{f"{k} (test)": v for k, v in reg_metrics(te["demand"], te[col]).items()}})
    const = np.full(len(va), tr["demand"].mean())
    const_te = np.full(len(te), tr["demand"].mean())
    rows.append({"Model": "Baseline: konstanta (rata-rata train)", "Jenis": "baseline",
                 **{f"{k} (val)": v for k, v in reg_metrics(va["demand"], const).items()},
                 **{f"{k} (test)": v for k, v in reg_metrics(te["demand"], const_te).items()}})
    for name, pipe in regression_models().items():
        pipe.fit(tr[FEATURES], tr["demand"])
        fitted[name] = pipe
        rows.append({"Model": name, "Jenis": "ML",
                     **{f"{k} (val)": v for k, v in reg_metrics(va["demand"], pipe.predict(va[FEATURES])).items()},
                     **{f"{k} (test)": v for k, v in reg_metrics(te["demand"], pipe.predict(te[FEATURES])).items()}})
    return pd.DataFrame(rows), fitted


def compare_classification(tr, va, te, thr: int) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    ytr, yva, yte = ((d["demand"] >= thr).astype(int) for d in (tr, va, te))
    rows, fitted = [], {}
    # baseline 1: selalu "tidak laris"
    z_va, z_te = np.zeros(len(va)), np.zeros(len(te))
    rows.append({"Model": "Baseline: selalu 'tidak laris'", "Jenis": "baseline",
                 **{f"{k} (val)": v for k, v in {
                     "Accuracy": accuracy_score(yva, z_va), "Precision": 0.0, "Recall": 0.0,
                     "F1": 0.0, "ROC-AUC": 0.5, "PR-AUC": float(yva.mean())}.items()},
                 **{f"{k} (test)": v for k, v in {
                     "Accuracy": accuracy_score(yte, z_te), "Precision": 0.0, "Recall": 0.0,
                     "F1": 0.0, "ROC-AUC": 0.5, "PR-AUC": float(yte.mean())}.items()}})
    # baseline 2: aturan rata-rata 8 minggu >= ambang
    rows.append({"Model": f"Baseline: aturan rata-rata 8 minggu >= {thr}", "Jenis": "baseline",
                 **{f"{k} (val)": v for k, v in clf_metrics(yva, va["roll_mean_8"], thr).items()},
                 **{f"{k} (test)": v for k, v in clf_metrics(yte, te["roll_mean_8"], thr).items()}})
    for name, pipe in classification_models().items():
        pipe.fit(tr[FEATURES], ytr)
        fitted[name] = pipe
        pv, pt = pipe.predict_proba(va[FEATURES])[:, 1], pipe.predict_proba(te[FEATURES])[:, 1]
        rows.append({"Model": name, "Jenis": "ML",
                     **{f"{k} (val)": v for k, v in clf_metrics(yva, pv).items()},
                     **{f"{k} (test)": v for k, v in clf_metrics(yte, pt).items()}})
    return pd.DataFrame(rows), fitted


def pick_best(table: pd.DataFrame, metric: str, higher_is_better: bool) -> str:
    ml = table[table["Jenis"] == "ML"]
    col = f"{metric} (val)"
    return ml.loc[ml[col].idxmax() if higher_is_better else ml[col].idxmin(), "Model"]


# --------------------------------------------------------------------------- #
# Artefak
# --------------------------------------------------------------------------- #
def save_artifacts(out_dir: str | Path, reg: Pipeline, clf: Pipeline, metadata: dict) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(reg, out / "regressor.joblib", compress=3)
    joblib.dump(clf, out / "classifier.joblib", compress=3)
    metadata = {**metadata,
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "sklearn_version": sklearn.__version__,
                "python_version": platform.python_version(),
                "window_weeks": WINDOW,
                "features": FEATURES}
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False, default=float))
