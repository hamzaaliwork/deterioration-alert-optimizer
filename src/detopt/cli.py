"""detopt CLI: fetch | bench | train | serve."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="detopt")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="download PhysioNet 2012 (scripts/fetch_data.sh)")
    sub.add_parser("bench", help="discrimination, ward simulation, subgroup audit -> reports/bench.json")
    t = sub.add_parser("train", help="train the serving model on sets a+b")
    t.add_argument("--out", default="models")
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8520)
    a = p.parse_args(argv)
    if a.cmd == "fetch":
        subprocess.run(["bash", "scripts/fetch_data.sh", "data/raw"], check=True)
    elif a.cmd == "bench":
        from .bench import main as bench

        r = bench()
        print(json.dumps({"discrimination": r["discrimination"], "policies": r["ward_simulation"]["policies"]}, indent=2))
    elif a.cmd == "train":
        from .bench import train
        from .data import load
        from .features import build, feature_columns

        df, outcomes = load()
        feat = build(df).merge(outcomes[["record_id", "death", "set"]], on="record_id")
        feat = feat[(feat["hour"] >= 6) & feat["set"].isin(["a", "b"])]
        cols = feature_columns(feat)
        model = train(feat, cols)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        model.save_model(str(out / "lightgbm.txt"))
        (out / "meta.json").write_text(json.dumps({"columns": cols, "trained_on": "physionet2012 sets a+b"}, indent=2))
        print(f"saved model to {out}")
    elif a.cmd == "serve":
        import uvicorn

        uvicorn.run("detopt.api:app", host="0.0.0.0", port=a.port)


if __name__ == "__main__":
    main()
