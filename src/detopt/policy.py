"""Alert policies under a rapid-response team's real constraint: K reviews per 12-hour shift.

A threshold policy sends however many alerts the risk distribution produces, regardless of
whether anyone can act on them. A capacity policy asks: given that the team can review K
patients a shift, which K should they see?

Simulation: test stays are admitted over time onto wards (Poisson arrivals, fixed bed count),
each stay's hours mapped onto a shared clock. At the start of every shift, each policy picks
whom to review from the patients currently on the ward, skipping anyone reviewed in the last
24 h. Metrics:

* deaths reviewed - share of patients who died in hospital who were reviewed at least once;
* hours to first review - for those patients, hours from admission;
* review PPV - share of reviews spent on patients who died;
* reviews per shift - workload, including its peak (the 95th percentile).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SHIFT = 12


@dataclass
class Ward:
    timeline: pd.DataFrame       # record_id, local hour, global hour, risk columns
    deaths: dict[int, int]       # record_id -> 1/0
    shifts: int


def build_ward(scored: pd.DataFrame, deaths: pd.Series, beds: int = 24, seed: int = 0) -> Ward:
    """Admit stays one after another onto ``beds`` beds; each stay occupies its bed for 48 h."""
    rng = np.random.default_rng(seed)
    ids = scored["record_id"].unique()
    rng.shuffle(ids)
    free_at = np.zeros(beds, dtype=int)
    start = {}
    t = 0
    for rid in ids:
        t += int(rng.exponential(48 / beds))             # arrivals keep the ward roughly full
        b = int(np.argmin(free_at))
        t = max(t, int(free_at[b]))
        start[rid] = t
        free_at[b] = t + 48
    tl = scored.assign(global_hour=scored["hour"] + scored["record_id"].map(start))
    return Ward(tl, deaths.to_dict(), int(tl["global_hour"].max() // SHIFT) + 1)


def run_capacity(ward: Ward, risk_col: str, k: int, cooldown: int = 24) -> dict:
    tl = ward.timeline
    at_shift = tl[tl["global_hour"] % SHIFT == 0]
    last_review: dict[int, int] = {}
    reviews = []
    for g, cohort in at_shift.groupby("global_hour"):
        cand = cohort[[(g - last_review.get(r, -10_000)) >= cooldown for r in cohort["record_id"]]]
        pick = cand.nlargest(k, risk_col)
        for r, h in zip(pick["record_id"], pick["hour"], strict=True):
            last_review[r] = g
            reviews.append((r, h, g))
    return _summarise(ward, reviews, f"top{k}_per_shift")


def run_threshold(ward: Ward, flag_col: str, cooldown: int = 24) -> dict:
    """Unconstrained trigger: every flagged patient is reviewed (respecting the cooldown)."""
    tl = ward.timeline.sort_values("global_hour")
    last: dict[int, int] = {}
    reviews = []
    for r, h, g, f in zip(tl["record_id"], tl["hour"], tl["global_hour"], tl[flag_col], strict=True):
        if f and g - last.get(r, -10_000) >= cooldown:
            last[r] = g
            reviews.append((r, h, g))
    return _summarise(ward, reviews, flag_col)


def _summarise(ward: Ward, reviews: list[tuple[int, int, int]], name: str) -> dict:
    rv = pd.DataFrame(reviews, columns=["record_id", "hour", "global_hour"])
    deaths = {r for r, d in ward.deaths.items() if d == 1 and r in set(ward.timeline["record_id"])}
    reviewed = set(rv["record_id"]) if len(rv) else set()
    first = rv.groupby("record_id")["hour"].min() if len(rv) else pd.Series(dtype=float)
    per_shift = rv.groupby(rv["global_hour"] // SHIFT).size().reindex(range(ward.shifts), fill_value=0) if len(rv) \
        else pd.Series(0, index=range(ward.shifts))
    return {
        "policy": name,
        "deaths_reviewed": round(len(deaths & reviewed) / max(len(deaths), 1), 4),
        "median_hours_to_first_review_deaths": float(first[first.index.isin(deaths)].median()) if len(rv) else None,
        "review_ppv": round(float(rv["record_id"].isin(deaths).mean()), 4) if len(rv) else 0.0,
        "reviews_per_shift_mean": round(float(per_shift.mean()), 2),
        "reviews_per_shift_p95": float(per_shift.quantile(0.95)),
        "total_reviews": int(len(rv)),
        "_reviewed_ids": sorted(int(r) for r in reviewed),  # for audits; stripped from reports
    }
