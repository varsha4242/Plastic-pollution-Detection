"""
Trains Random Forest vs XGBoost risk models and saves the winner's name in
models/risk/risk_model_meta.json.

    python train_risk_model.py                       # PROTOTYPE: synthetic rule labels
    python train_risk_model.py --labels-csv real.csv # REAL labels (recommended when you have them)

CSV columns required: plastic_count, plastic_coverage_percent, average_confidence,
is_hotspot, domain_is_water, risk_level  (risk_level in LOW/MEDIUM/HIGH/CRITICAL).

READ THIS: without --labels-csv the labels come from a hand-written rule, so a
93% accuracy only proves the model re-learned that rule.
"""
import argparse
import json

import pandas as pd

from src.risk.risk_model import train_and_compare, FEATURE_COLUMNS

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels-csv", default=None, help="CSV of real risk labels")
    args = ap.parse_args()

    if args.labels_csv:
        df = pd.read_csv(args.labels_csv)
        missing = [c for c in FEATURE_COLUMNS + ["risk_level"] if c not in df.columns]
        if missing:
            raise SystemExit(f"CSV is missing columns: {missing}")
        meta = train_and_compare(df, real_labels=True)
    else:
        meta = train_and_compare()

    print(json.dumps({k: v for k, v in meta.items() if k != "results"}, indent=2))
    for name, r in meta["results"].items():
        if "error" in r:
            print(f"{name}: {r['error']}")
        else:
            print(f"{name}: acc={r['accuracy']}  f1={r['f1_macro']}  cv_f1={r.get('cv_f1_macro_mean')}"
                  f" +/- {r.get('cv_f1_macro_std')}")
    print(f"\nBest model: {meta['best_model']}  |  mode: {meta['mode']}")
