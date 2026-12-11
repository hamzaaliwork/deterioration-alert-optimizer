import numpy as np
import pandas as pd
import pytest

from detopt.policy import Ward, run_capacity, run_threshold
from detopt.scores import news2, news2_escalation

VARS = ["RespRate", "SaO2", "FiO2", "SysABP", "NISysABP", "HR", "Temp", "GCS"]


def obs(**kw):
    row = dict.fromkeys(VARS, np.nan)
    row.update(kw)
    return pd.DataFrame([row])


@pytest.mark.parametrize("kw, expected", [
    (dict(RespRate=16, SaO2=97, FiO2=0.21, SysABP=120, HR=75, Temp=37.0, GCS=15), 0),
    (dict(RespRate=26, SaO2=90, FiO2=0.5, SysABP=88, HR=135, Temp=34.5, GCS=12), 3 + 3 + 2 + 3 + 3 + 3 + 3),
    (dict(RespRate=22, HR=95), 2 + 1),                    # unmeasured parameters score 0
    (dict(NISysABP=95), 2),                               # non-invasive BP used when invasive is missing
])
def test_news2_bands(kw, expected):
    assert news2(obs(**kw)).iloc[0] == expected


def test_escalation_single_parameter_rule():
    f = obs(HR=135)
    assert news2(f).iloc[0] == 3 and bool(news2_escalation(news2(f), f).iloc[0])
    f = obs(HR=100, RespRate=22)
    assert not bool(news2_escalation(news2(f), f).iloc[0])


def ward_fixture():
    # three patients on the ward at the same time, hours 0..23; patient 1 dies
    rows = []
    for rid, risk in ((1, 0.9), (2, 0.5), (3, 0.1)):
        for h in range(24):
            rows.append({"record_id": rid, "hour": h, "global_hour": h, "risk": risk, "flag": rid != 3})
    return Ward(pd.DataFrame(rows), {1: 1, 2: 0, 3: 0}, shifts=2)


def test_capacity_policy_reviews_top_k_with_cooldown():
    r = run_capacity(ward_fixture(), "risk", k=1)
    assert r["total_reviews"] == 2                  # shift 0 -> patient 1; shift 12 -> patient 2 (1 is cooling down)
    assert r["deaths_reviewed"] == 1.0 and r["review_ppv"] == 0.5
    assert r["_reviewed_ids"] == [1, 2]


def test_threshold_policy_counts_unconstrained_workload():
    r = run_threshold(ward_fixture(), "flag")
    assert r["total_reviews"] == 2 and r["reviews_per_shift_mean"] == 1.0


def test_features_are_causal():
    from detopt.features import build

    rows = []
    for h in range(48):
        rows.append({"record_id": 7, "hour": h, "HR": 80.0 + h, "RespRate": 18.0, "Temp": 37.0, "GCS": 15.0,
                     "SysABP": 120.0, "NISysABP": np.nan, "MAP": 80.0, "NIMAP": np.nan, "Urine": 50.0, "SaO2": np.nan,
                     "FiO2": np.nan, "MechVent": np.nan, "Age": 60, "Gender": 1, "Height": np.nan, "ICUType": 3, "Weight": 80})
    base = pd.DataFrame(rows)
    changed = base.copy()
    changed.loc[changed["hour"] >= 30, "HR"] = 200.0
    a, b = build(base), build(changed)
    pd.testing.assert_frame_equal(a[a["hour"] < 30].reset_index(drop=True), b[b["hour"] < 30].reset_index(drop=True))
