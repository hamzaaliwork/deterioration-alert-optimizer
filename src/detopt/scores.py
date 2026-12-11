"""NEWS2 (Royal College of Physicians, 2017), computed hourly from the last observed values.

Adaptations to what the 2012 dataset records, stated rather than hidden:
* SpO2 -> arterial SaO2 when available (pulse oximetry is not in the dataset);
* supplemental oxygen -> FiO2 > 0.21;
* consciousness (ACVPU) -> GCS < 15 counts as "new confusion / not alert" (3 points);
* NEWS2 SpO2 scale 1 (no hypercapnic target) throughout;
* systolic BP -> invasive SysABP, falling back to non-invasive NISysABP (46% vs 58% missing).
SaO2 is 96% missing here, so the SpO2 component rarely scores: NEWS2 is handicapped on this
dataset, and the README says so next to its numbers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _band(x: pd.Series, bands: list[tuple[float, float, int]]) -> pd.Series:
    out = pd.Series(0, index=x.index, dtype=float)
    for lo, hi, pts in bands:
        out = out.where(~((x >= lo) & (x <= hi)), pts)
    return out.where(x.notna(), 0.0)


def news2(f: pd.DataFrame) -> pd.Series:
    rr = _band(f["RespRate"], [(0, 8, 3), (9, 11, 1), (12, 20, 0), (21, 24, 2), (25, 1e9, 3)])
    spo2 = _band(f["SaO2"], [(0, 91, 3), (92, 93, 2), (94, 95, 1), (96, 101, 0)])
    o2 = (f["FiO2"] > 0.21).astype(float) * 2
    sbp_val = f["SysABP"].fillna(f["NISysABP"])
    sbp = _band(sbp_val, [(0, 90, 3), (91, 100, 2), (101, 110, 1), (111, 219, 0), (220, 1e9, 3)])
    hr = _band(f["HR"], [(0, 40, 3), (41, 50, 1), (51, 90, 0), (91, 110, 1), (111, 130, 2), (131, 1e9, 3)])
    temp = _band(f["Temp"], [(0, 35.0, 3), (35.05, 36.0, 1), (36.05, 38.0, 0), (38.05, 39.0, 1), (39.05, 1e9, 2)])
    conscious = (f["GCS"] < 15).astype(float) * 3
    return (rr + spo2 + o2 + sbp + hr + temp + conscious).astype(float)


def news2_escalation(score: pd.Series, f: pd.DataFrame) -> pd.Series:
    """RCP trigger for an urgent clinical response: aggregate >= 5, or 3 in any single parameter."""
    sbp = f["SysABP"].fillna(f["NISysABP"])
    single3 = (f["RespRate"] <= 8) | (f["RespRate"] >= 25) | (f["SaO2"] <= 91) | (sbp <= 90) | \
              (sbp >= 220) | (f["HR"] <= 40) | (f["HR"] >= 131) | (f["Temp"] <= 35.0) | (f["GCS"] < 15)
    return (score >= 5) | single3.fillna(False)


def scaled(x: pd.Series) -> np.ndarray:
    return (x / 20.0).clip(0, 1).to_numpy()
