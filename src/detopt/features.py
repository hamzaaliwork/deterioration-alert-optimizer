"""Causal hourly features (data <= hour t only) for dynamic deterioration risk."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import STATIC
from .scores import news2

TRENDS = ["HR", "RespRate", "Temp", "GCS", "BP_sys", "BP_mean"]
CAP = 48


def build(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["record_id", "hour"]).reset_index(drop=True)
    df = df.assign(BP_sys=df["SysABP"].fillna(df["NISysABP"]), BP_mean=df["MAP"].fillna(df["NIMAP"]))
    rid = df["record_id"]
    dyn = [c for c in df.columns if c not in ("record_id", "hour", *STATIC)]
    measured = df[dyn].notna()
    filled = df.groupby(rid, sort=False)[dyn].ffill()
    cols: dict[str, pd.Series] = {}
    for v in dyn:
        if v == "Urine":
            continue
        cols[v] = filled[v]
        last = df["hour"].where(measured[v]).groupby(rid).ffill()
        cols[f"{v}_hrs_since"] = (df["hour"] - last).clip(upper=CAP).fillna(CAP + 1)
    urine = df["Urine"].fillna(0)
    for w in (6, 24):
        cols[f"urine_{w}h"] = urine.groupby(rid).rolling(w, min_periods=1).sum().reset_index(level=0, drop=True)
    for v in TRENDS:
        s = filled[v]
        cols[f"{v}_mean6"] = s.groupby(rid).rolling(6, min_periods=1).mean().reset_index(level=0, drop=True)
        cols[f"{v}_min12"] = s.groupby(rid).rolling(12, min_periods=1).min().reset_index(level=0, drop=True)
        cols[f"{v}_max12"] = s.groupby(rid).rolling(12, min_periods=1).max().reset_index(level=0, drop=True)
        cols[f"{v}_delta6"] = s - s.groupby(rid).shift(6)
    feat = pd.concat([df[["record_id", "hour", *STATIC]], pd.DataFrame(cols)], axis=1)
    feat["news2"] = news2(feat)
    feat["news2_max12"] = feat.groupby("record_id")["news2"].transform(lambda s: s.rolling(12, min_periods=1).max())
    feat["shock_index"] = feat["HR"] / feat["BP_sys"].replace(0, np.nan)
    feat["mech_vent_ever"] = feat.groupby("record_id")["MechVent"].transform(lambda s: s.fillna(0).cummax())
    return feat


def feature_columns(feat: pd.DataFrame) -> list[str]:
    return [c for c in feat.columns if c not in ("record_id", "hour", "death", "set")]
