#!/usr/bin/env bash
# PhysioNet/CinC Challenge 2012 "Predicting Mortality of ICU Patients" (open access, ODC-By 1.0).
# Silva et al., Computing in Cardiology 2012. 12,000 ICU stays (sets a, b, c): up to 48 h of
# irregular measurements each, with in-hospital death, SAPS-I and SOFA in Outcomes-*.txt.
# Fetched from PhysioNet's AWS Open Data mirror; never committed (data/ is git-ignored).
set -euo pipefail
BASE=https://physionet-open.s3.amazonaws.com/challenge-2012/1.0.0
OUT=${1:-data/raw}
mkdir -p "$OUT"
for s in a b c; do
  [ -d "$OUT/set-$s" ] || { curl -sf --retry 5 "$BASE/set-$s.tar.gz" | tar -xz -C "$OUT"; }
  curl -sf --retry 5 -o "$OUT/Outcomes-$s.txt" "$BASE/Outcomes-$s.txt"
  echo "set-$s: $(ls "$OUT/set-$s" | wc -l) stays, $(($(wc -l < "$OUT/Outcomes-$s.txt") - 1)) outcomes"
done
