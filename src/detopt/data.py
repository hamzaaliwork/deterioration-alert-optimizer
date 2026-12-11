"""PhysioNet 2012: long (time, parameter, value) records -> one hourly row per stay for 48 h."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

STATIC = ["Age", "Gender", "Height", "ICUType", "Weight"]
ICU_TYPES = {1: "coronary_care", 2: "cardiac_surgery_recovery", 3: "medical", 4: "surgical"}
HOURS = 48


def _parse(path: Path) -> tuple[dict, pd.DataFrame]:
    df = pd.read_csv(path)
    df = df[df["Parameter"].notna() & (df["Parameter"] != "RecordID")]
    hh, mm = df["Time"].str.split(":", expand=True).astype(int).T.to_numpy()
    df = df.assign(hour=np.minimum((hh * 60 + mm) // 60, HOURS - 1), Value=df["Value"].astype(float))
    static = {p: v for p, v in zip(df["Parameter"], df["Value"], strict=True) if p in STATIC}
    dyn = df[~df["Parameter"].isin(STATIC) | (df["hour"] > 0)]
    dyn = dyn[~dyn["Parameter"].isin(STATIC)]
    # several readings in one hour: mean (urine output: sum, it is a volume)
    agg = dyn.groupby(["hour", "Parameter"])["Value"]
    wide = agg.mean().unstack()
    if "Urine" in dyn["Parameter"].values:
        wide["Urine"] = dyn[dyn["Parameter"] == "Urine"].groupby("hour")["Value"].sum()
    return static, wide


def load(raw: str | Path = "data/raw", cache: str | Path = "data/hourly.parquet") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (hourly frame, outcomes). Missing values encoded as -1 in the source become NaN."""
    cache = Path(cache)
    out_path = cache.with_name("outcomes.parquet")
    if cache.exists() and out_path.exists():
        return pd.read_parquet(cache), pd.read_parquet(out_path)
    raw = Path(raw)
    frames, outcomes = [], []
    for s in ("a", "b", "c"):
        o = pd.read_csv(raw / f"Outcomes-{s}.txt").assign(set=s)
        outcomes.append(o)
        for f in sorted((raw / f"set-{s}").glob("*.txt")):
            static, wide = _parse(f)
            wide = wide.reindex(range(HOURS))
            wide.index.name = "hour"
            wide = wide.reset_index()
            wide.insert(0, "record_id", int(f.stem))
            for k in STATIC:
                v = static.get(k, np.nan)
                wide[k] = np.nan if v == -1 else v
            frames.append(wide)
    df = pd.concat(frames, ignore_index=True)
    outcomes = pd.concat(outcomes, ignore_index=True).rename(columns={"RecordID": "record_id", "In-hospital_death": "death",
                                                                      "SAPS-I": "saps1", "SOFA": "sofa"})
    for c in ("saps1", "sofa"):
        outcomes[c] = outcomes[c].where(outcomes[c] >= 0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    outcomes.to_parquet(out_path, index=False)
    return df, outcomes
