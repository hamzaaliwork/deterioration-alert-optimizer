"""Benchmark on real PhysioNet 2012 data (12,000 ICU stays). Writes reports/bench.json.

Train on sets a+b (8,000 stays), test on set c (4,000), the challenge's own split.

1. Discrimination by hour: dynamic LightGBM vs NEWS2 (hourly) vs SAPS-I and SOFA (admission-day
   scores from the dataset).
2. Alert policies on simulated wards: NEWS2's escalation trigger (unconstrained), and top-K per
   12-hour shift for K = 1..4 ranked by the model and by NEWS2, at matched workloads.
3. Calibration (Brier, ECE) and a subgroup audit (ICU type, age band, sex) of the capacity policy.
4. Global SHAP drivers.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .data import ICU_TYPES, load
from .features import build, feature_columns
from .policy import build_ward, run_capacity, run_threshold
from .scores import news2_escalation

PARAMS = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 200,
          "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1, "num_threads": 8}


def ece(y, p, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def train(tr: pd.DataFrame, cols: list[str], seed: int = 0):
    import lightgbm as lgb

    rid = tr["record_id"].unique()
    va = set(np.random.default_rng(seed).choice(rid, len(rid) // 8, replace=False))
    a, b = tr[~tr["record_id"].isin(va)], tr[tr["record_id"].isin(va)]
    dtr = lgb.Dataset(a[cols], a["death"])
    return lgb.train(PARAMS, dtr, 2000, valid_sets=[lgb.Dataset(b[cols], b["death"], reference=dtr)],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def main(out: str = "reports/bench.json", seed: int = 0, beds: int = 24) -> dict[str, Any]:
    t0 = time.perf_counter()
    df, outcomes = load()
    feat = build(df).merge(outcomes[["record_id", "death", "set", "saps1", "sofa"]], on="record_id")
    feat = feat[feat["hour"] >= 6]
    cols = [c for c in feature_columns(feat) if c not in ("saps1", "sofa")]
    tr, te = feat[feat["set"].isin(["a", "b"])], feat[feat["set"] == "c"].copy()
    model = train(tr, cols, seed)
    te["risk"] = model.predict(te[cols])
    te["news2_trigger"] = news2_escalation(te["news2"], te)

    report: dict[str, Any] = {"cohort": {"stays": int(outcomes.shape[0]), "train_stays": int(tr["record_id"].nunique()),
                                         "test_stays": int(te["record_id"].nunique()),
                                         "mortality_test": round(float(outcomes[outcomes["set"] == "c"]["death"].mean()), 4)}}
    by_hour = {}
    for h in (12, 24, 36, 47):
        s = te[te["hour"] == h]
        row = {"model_auroc": round(roc_auc_score(s["death"], s["risk"]), 4),
               "model_auprc": round(average_precision_score(s["death"], s["risk"]), 4),
               "news2_auroc": round(roc_auc_score(s["death"], s["news2"]), 4)}
        if h >= 24:
            for sc in ("saps1", "sofa"):
                ok = s[sc].notna()
                row[f"{sc}_auroc"] = round(roc_auc_score(s["death"][ok], s[sc][ok]), 4)
        by_hour[f"hour_{h}"] = row
    report["discrimination"] = by_hour

    last = te[te["hour"] == 47]
    report["calibration_hour47"] = {"brier": round(brier_score_loss(last["death"], last["risk"]), 4),
                                    "ece": round(ece(last["death"].to_numpy(), last["risk"].to_numpy()), 4),
                                    "mean_predicted": round(float(last["risk"].mean()), 4),
                                    "observed": round(float(last["death"].mean()), 4)}

    deaths = outcomes.set_index("record_id")["death"]
    ward = build_ward(te[["record_id", "hour", "risk", "news2", "news2_trigger"]], deaths, beds=beds, seed=seed)
    policies = [run_threshold(ward, "news2_trigger")]
    for k in (1, 2, 3, 4):
        m = run_capacity(ward, "risk", k)
        n = run_capacity(ward, "news2", k)
        m["policy"], n["policy"] = f"model_top{k}_per_shift", f"news2_top{k}_per_shift"
        policies += [m, n]
    report["ward_simulation"] = {"beds": beds, "shifts": ward.shifts,
                                 "policies": [{k: v for k, v in p.items() if not k.startswith("_")} for p in policies]}

    # subgroup audit of the K=2 model policy: deaths reviewed and calibration-in-the-large per group
    audit = {}
    stays = te.groupby("record_id").agg(icu=("ICUType", "first"), age=("Age", "first"), sex=("Gender", "first"),
                                        death=("death", "first"), risk47=("risk", "last"))
    stays["age_band"] = pd.cut(stays["age"], [0, 50, 70, 200], labels=["<50", "50-70", ">70"], right=False)
    k2 = run_capacity(ward, "risk", 2)
    reviewed = set(k2["_reviewed_ids"])
    stays["reviewed"] = stays.index.isin(reviewed)
    for dim, labels in (("icu", ICU_TYPES), ("age_band", None), ("sex", {0: "female", 1: "male"})):
        rows = {}
        for key, g in stays.groupby(dim, observed=True):
            name = labels.get(int(key), str(key)) if labels else str(key)
            d = g[g["death"] == 1]
            rows[name] = {"stays": len(g), "mortality": round(float(g["death"].mean()), 4),
                          "deaths_reviewed": round(float(d["reviewed"].mean()), 4) if len(d) else None,
                          "mean_predicted_risk_h47": round(float(g["risk47"].mean()), 4)}
        audit[dim] = rows
    report["subgroup_audit_model_top2"] = {"overall_deaths_reviewed": k2["deaths_reviewed"], **audit}

    import shap

    sample = te.sample(min(4000, len(te)), random_state=seed)
    sv = shap.TreeExplainer(model).shap_values(sample[cols])
    sv = sv[1] if isinstance(sv, list) else sv
    imp = pd.Series(np.abs(sv).mean(axis=0), index=cols).sort_values(ascending=False)
    report["shap_top12"] = {k: round(float(v), 4) for k, v in imp.head(12).items()}
    report["bench_seconds"] = round(time.perf_counter() - t0, 1)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2, default=str))
    return report
