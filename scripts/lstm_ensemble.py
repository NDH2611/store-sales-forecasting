"""Blend multiple pure-LSTM seed runs in log1p space (validation or Kaggle submission)."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from store_sales.evaluate import rmsle, validate_submission


def blend_validation(runs, out_dir):
    frames = [pd.read_csv(Path(r) / "validation_predictions.csv") for r in runs]
    base = frames[0][["date", "store_nbr", "family", "horizon", "actual"]].copy()
    log_preds = []
    for i, df in enumerate(frames):
        if len(df) != len(base):
            raise ValueError(f"Run {runs[i]} length mismatch")
        if not (
            df["date"].equals(base["date"])
            and df["store_nbr"].equals(base["store_nbr"])
            and df["family"].equals(base["family"])
        ):
            raise ValueError(f"Run {runs[i]} key order mismatch")
        log_preds.append(np.log1p(df["predicted"].to_numpy(dtype=np.float64)))
    blended = np.maximum(0.0, np.expm1(np.mean(log_preds, axis=0)))
    score_rmsle = rmsle(base["actual"].to_numpy(dtype=np.float64), blended)
    score_mae = float(np.mean(np.abs(base["actual"].to_numpy(dtype=np.float64) - blended)))
    out_dir.mkdir(parents=True, exist_ok=True)
    base["predicted"] = blended
    base.to_csv(out_dir / "validation_predictions.csv", index=False)
    info = {
        "mode": "validation_ensemble",
        "runs": [str(r) for r in runs],
        "rmsle": score_rmsle,
        "mae": score_mae,
        "n": int(len(base)),
    }
    (out_dir / "ensemble.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


def blend_submission(data_dir, runs, out_dir):
    test = pd.read_csv(Path(data_dir) / "test.csv", parse_dates=["date"])
    frames = [pd.read_csv(Path(r) / "submission.csv") for r in runs]
    ids = frames[0]["id"].copy()
    log_preds = []
    for i, df in enumerate(frames):
        if not df["id"].equals(ids):
            raise ValueError(f"Run {runs[i]} submission id mismatch")
        log_preds.append(np.log1p(df["sales"].to_numpy(dtype=np.float64)))
    blended = np.maximum(0.0, np.expm1(np.mean(log_preds, axis=0)))
    sub = pd.DataFrame({"id": ids, "sales": blended})
    validate_submission(sub, test)
    out_dir.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_dir / "submission.csv", index=False)
    info = {
        "mode": "submission_ensemble",
        "runs": [str(r) for r in runs],
        "rows": int(len(sub)),
        "min_sales": float(sub["sales"].min()),
        "max_sales": float(sub["sales"].max()),
        "mean_sales": float(sub["sales"].mean()),
    }
    (out_dir / "ensemble.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["val", "sub"], required=True)
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "val":
        blend_validation(args.runs, args.out)
    else:
        blend_submission(args.data, args.runs, args.out)


if __name__ == "__main__":
    main()
