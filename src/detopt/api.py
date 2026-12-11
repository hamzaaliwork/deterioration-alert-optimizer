"""Deterioration risk service: a stay's observations in, dynamic risk + NEWS2 + reasons out.

``POST /rank`` takes the current census and returns whom the rapid-response team should see
this shift, given its capacity: the policy the benchmark evaluates.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .data import STATIC
from .features import build
from .scores import news2_escalation

MODEL_DIR = Path(os.environ.get("DETOPT_MODEL_DIR", "models"))
DYNAMIC = ["HR", "RespRate", "Temp", "GCS", "SysABP", "NISysABP", "MAP", "NIMAP", "SaO2", "FiO2", "Urine", "MechVent",
           "DiasABP", "NIDiasABP", "PaO2", "PaCO2", "pH", "HCT", "K", "Mg", "Platelets", "Glucose", "Creatinine", "BUN",
           "HCO3", "Na", "WBC", "Lactate", "ALT", "AST", "Bilirubin", "ALP", "Albumin", "TroponinT", "Cholesterol", "TroponinI"]
app = FastAPI(title="deterioration alert optimizer", version="0.1.0")


class Hour(BaseModel):
    hour: int = Field(ge=0, le=47)
    values: dict[str, float | None] = Field(default_factory=dict)


class Stay(BaseModel):
    record_id: int
    age: float
    gender: int = Field(ge=0, le=1)
    icu_type: int = Field(ge=1, le=4)
    height: float | None = None
    weight: float | None = None
    hours: list[Hour] = Field(min_length=1)


class Census(BaseModel):
    stays: list[Stay] = Field(min_length=1)
    capacity: int = Field(2, ge=1, le=50, description="reviews the team can do this shift")


@lru_cache(maxsize=1)
def _model():
    import lightgbm as lgb

    if not (MODEL_DIR / "meta.json").exists():
        raise HTTPException(503, f"no model in {MODEL_DIR}: run `detopt train`")
    return lgb.Booster(model_file=str(MODEL_DIR / "lightgbm.txt")), json.loads((MODEL_DIR / "meta.json").read_text())


def _frame(s: Stay) -> pd.DataFrame:
    bad = {k for h in s.hours for k in h.values} - set(DYNAMIC)
    if bad:
        raise HTTPException(422, f"unknown parameters: {sorted(bad)}")
    rows = []
    for h in sorted(s.hours, key=lambda h: h.hour):
        r = dict.fromkeys(DYNAMIC, np.nan)
        r.update({k: (np.nan if v is None else v) for k, v in h.values.items()})
        r.update(record_id=s.record_id, hour=h.hour, Age=s.age, Gender=s.gender, Height=s.height, ICUType=s.icu_type,
                 Weight=s.weight)
        rows.append(r)
    return pd.DataFrame(rows)[["record_id", "hour", *DYNAMIC, *STATIC]]


def _score(s: Stay) -> dict[str, Any]:
    booster, meta = _model()
    f = build(_frame(s))
    X = f[meta["columns"]]
    risk = float(booster.predict(X.tail(1))[0])
    contrib = booster.predict(X.tail(1), pred_contrib=True)[0][:-1]
    top = np.argsort(-np.abs(contrib))[:5]
    last = f.tail(1)
    return {"record_id": s.record_id, "hour": int(last["hour"].iloc[0]), "risk": round(risk, 4),
            "news2": float(last["news2"].iloc[0]), "news2_escalation": bool(news2_escalation(last["news2"], last).iloc[0]),
            "drivers": [{"feature": meta["columns"][i], "shap": round(float(contrib[i]), 4)} for i in top]}


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "model_ready": (MODEL_DIR / "meta.json").exists()}


@app.post("/risk")
def risk(s: Stay) -> dict[str, Any]:
    return _score(s)


@app.post("/rank")
def rank(c: Census) -> dict[str, Any]:
    scored = sorted((_score(s) for s in c.stays), key=lambda r: -r["risk"])
    return {"review_now": scored[: c.capacity], "deferred": [r["record_id"] for r in scored[c.capacity:]]}
