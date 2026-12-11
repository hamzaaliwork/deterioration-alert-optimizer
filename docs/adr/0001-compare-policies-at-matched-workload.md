# 0001: Compare alerting policies at matched workload, not scores by AUROC

Status: accepted

## Context
The model beats NEWS2 by 0.15–0.19 AUROC, but no rapid-response team acts on AUROC. A threshold
rule's alert count is whatever the risk distribution produces. A team has a fixed number of
reviews per shift. Comparing a score at "its" threshold against a model at a different threshold
mixes ranking quality with workload.

## Decision
Simulate a ward (24 beds, Poisson admissions, 12 h shifts, 24 h review cooldown). Compare:
- NEWS2's own escalation trigger, unconstrained, with its workload reported;
- top-K per shift ranked by NEWS2 vs by the model, for K = 1..4. Both rankings then do exactly
  the same number of reviews.
Report deaths reviewed, time to first review, review PPV and workload (mean and p95). Run the
subgroup audit on the policy, not on the score.

## Consequences
The headline is a coverage gap at equal workload (+15 to +19 points), which a manager can act on.
The audit also surfaced the cardiac-surgery under-coverage (35% vs 66% overall). A score-level
audit would have missed it, because that subgroup's calibration is fine. The simulation settings
are assumptions, and the README says that absolute coverage depends on them.
