# deterioration-alert-optimizer

Early warning scores like NEWS2 are usually judged by AUROC. A rapid-response team is judged by a different number: of the patients who were going to die, how many did we see in time, given that **we can only review a few patients per shift**. This project builds a dynamic risk model on real ICU data. It then compares alerting *policies*, not just scores, on a simulated ward with a fixed review capacity.

## Data

- PhysioNet/CinC Challenge 2012: 12,000 ICU stays, open access, ODC-By 1.0.
  - Up to 48 h of irregular measurements per stay.
  - Outcome: in-hospital death, used here as the deterioration endpoint.
  - The admission-day SAPS-I and SOFA scores come with the outcomes.
- The challenge's own split: train on sets a+b (8,000 stays), test on set c (4,000 stays, 14.6% mortality).
- `scripts/fetch_data.sh` pulls the tarballs from PhysioNet's AWS mirror. Data is never committed.

## Results (set c, `reports/bench.json`)

**Discrimination improves as the stay unfolds.** NEWS2 is computed hourly from the latest observations. SAPS-I and SOFA are admission-day scores.

| hour of stay | dynamic LightGBM AUROC | AUPRC | NEWS2 | SAPS-I | SOFA |
|---|---|---|---|---|---|
| 12 | **0.822** | 0.432 | 0.631 | – | – |
| 24 | **0.847** | 0.486 | 0.673 | 0.658 | 0.636 |
| 36 | **0.862** | 0.552 | 0.702 | 0.658 | 0.636 |
| 47 | **0.868** | 0.559 | 0.715 | 0.658 | 0.636 |

At hour 47 the model is well calibrated: Brier 0.090, ECE 0.022. It slightly under-predicts (mean predicted 12.7% vs observed 14.6%).

**Policies on a simulated ward:** 24 beds, Poisson admissions, 728 twelve-hour shifts. A patient reviewed in the last 24 h is skipped.

| policy | reviews / shift (mean / p95) | deaths reviewed | median h to first review (deaths) | review PPV |
|---|---|---|---|---|
| NEWS2 escalation trigger (≥5 or any single 3) | 9.2 / **14** | 97% | 6 | 0.16 |
| top-1 by NEWS2 | 1 / 1 | 29% | 21 | 0.29 |
| top-1 by model | 1 / 1 | **45%** | 18 | **0.50** |
| top-2 by NEWS2 | 2 / 2 | 47% | 19 | 0.25 |
| top-2 by model | 2 / 2 | **66%** | 16 | **0.41** |
| top-3 by NEWS2 | 3 / 3 | 61% | 16 | 0.23 |
| top-3 by model | 3 / 3 | **79%** | 14 | **0.36** |
| top-4 by NEWS2 | 4 / 4 | 73% | 15 | 0.22 |
| top-4 by model | 4 / 4 | **88%** | 13 | **0.31** |

### What I learned

1. **The trigger works because it reviews almost everyone.** The NEWS2 escalation rule reaches 97% of deaths, but it asks for 9 reviews per shift on average and 14 at the 95th percentile. That is far more than one outreach nurse can do, and 84% of those reviews are for patients who survive. A rule the team cannot keep up with turns into alert fatigue.
2. **When capacity is fixed, ranking is what matters.** At any matched workload, ranking by the model instead of by NEWS2 reaches **15–19 percentage points more of the patients who died**, with 1.4–1.8× the PPV. Four model-ranked reviews per shift cover 88% of deaths: 91% of what the trigger covers, at 43% of its workload.
3. **The subgroup audit found a gap that the overall number hides.** Under the top-2 policy, deaths reviewed by ICU type were:

   | ICU type | stays | mortality | deaths reviewed | mean predicted risk |
   |---|---|---|---|---|
   | medical | 1,376 | 21.2% | 71% | 18.3% |
   | surgical | 1,148 | 15.4% | 71% | 13.3% |
   | coronary care | 602 | 11.8% | 55% | 10.7% |
   | cardiac surgery recovery | 874 | 5.3% | **35%** | 4.5% |

   Cardiac-surgery patients who die look like routine post-op recoveries for most of their stay. A global top-K ranking pushes them down the list behind medical patients. Per-unit capacity, or a unit-specific threshold, is the obvious fix. I report the gap rather than tune it away. By sex: 68% (female) vs 65% (male). By age: 59–70% across bands.
4. **NEWS2 is handicapped on this dataset, and I say so.** Pulse oximetry is not recorded. SaO2 (arterial) is 96% missing, so the SpO2 component rarely scores. The other adaptations are documented in `scores.py`:
   - FiO2 > 0.21 stands in for supplemental O2;
   - GCS < 15 stands in for new confusion;
   - invasive systolic BP falls back to non-invasive.

   A NEWS2 built from ward observations would do better than 0.63–0.72.

Top SHAP drivers:

- age, BUN and GCS (current and 12 h max);
- ICU type;
- urine output over 24 h and 6 h;
- weight, platelets and lactate.

## Method

- `data.py`: long-format records → 48 hourly rows per stay. Urine output is summed per hour, other variables take the hourly mean.
- `scores.py`: hourly NEWS2 and its escalation rule (aggregate ≥ 5 or any single parameter at 3).
- `features.py`: causal LOCF values, hours since last measured, 12 h min/max/delta and urine over 6 h and 24 h. A test asserts that the features at hour *t* ignore everything after *t*.
- `policy.py`: ward simulator. The threshold policy fires every flagged patient. The capacity policy reviews the top-K at each shift start, with a 24 h cooldown.
- `bench.py`: discrimination by hour, policy table, calibration, subgroup audit, SHAP.

## Run it

```bash
uv venv -p 3.12 .venv && uv pip install -p .venv/bin/python -e ".[dev]"
bash scripts/fetch_data.sh             # ~100 MB extracted
.venv/bin/detopt bench                 # ~4 min -> reports/bench.json
.venv/bin/detopt train && .venv/bin/detopt serve    # :8520
.venv/bin/pytest -m "not data"
```

- `POST /risk` scores one stay's hourly observations and returns its NEWS2 alongside.
- `POST /rank` takes the current ward census and a capacity K, and returns who to review this shift and why.

## Limits

- In-hospital death is a coarse stand-in for "deterioration that a review could have changed". Many of these deaths were expected and some were palliative.
- An ICU dataset stands in for a general ward. Ward patients are observed less often, which would hurt both scores.
- The ward is simulated: arrival process, bed count and a 24 h cooldown. The capacity ranking is the robust result. The absolute coverage numbers depend on these settings.
