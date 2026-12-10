"""Standalone inference & XAI-ready loader for trained PyTorch Pure DL checkpoints (lstm.pt).

Examples
--------
1) Re-run validation inference on Fold 3 checkpoint and verify exact reproduction:
   py -3.11 scripts/infer_lstm.py ^
     --checkpoint outputs/lstm_v2_fold3/lstm.pt ^
     --data data/raw ^
     --cutoff 2017-07-14 ^
     --verify-against outputs/lstm_v2_fold3/validation_predictions.csv

2) Run test-set inference (2017-08-16 .. 2017-08-31) from a checkpoint:
   py -3.11 scripts/infer_lstm.py ^
     --checkpoint outputs/lstm_v2_fold3/lstm.pt ^
     --data data/raw ^
     --mode test ^
     --out outputs/infer_lstm_test

3) Python API for TV4 (XAI / Integrated Gradients):
   from scripts.infer_lstm import load_lstm_for_inference
   model, tensors, meta = load_lstm_for_inference(
       checkpoint_path="outputs/lstm_v2_fold3/lstm.pt",
       data_dir="data/raw",
       cutoff="2017-07-14",
   )
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Allow running directly without `pip install -e .`
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from store_sales.data import load_panel  # noqa: E402
from store_sales.evaluate import prediction_frame, rmsle, score, submission  # noqa: E402
from store_sales.lstm import _build_window, _extract_extra_static, make_lstm  # noqa: E402
from store_sales.lstm_features import (  # noqa: E402
    HOLIDAY_LSTM_COLUMNS,
    compute_group_means_matrix,
    load_holiday_matrix,
    load_oil_stats,
    load_transactions_matrix,
    zero_sales_mask,
)


def describe_feature_order(panel, config: dict) -> dict:
    """Return exact ordered feature names matching _build_window() and make_lstm()."""
    cfg = config["lstm"]
    history_features = ["log1p_sales", "log1p_onpromotion", "observed_flag"]
    if bool(cfg.get("use_oil", False)):
        history_features += ["oil_price_scaled", "oil_still_missing"]
    if bool(cfg.get("use_transactions", False)):
        history_features += ["tx_log1p", "tx_observed"]
    if bool(cfg.get("use_group_means", False)):
        history_features += ["store_mean_log", "family_mean_log"]
    if bool(cfg.get("history_dow", False)):
        history_features += ["hist_dow_sin", "hist_dow_cos"]
    if bool(cfg.get("history_doy", False)):
        history_features += ["hist_doy_sin", "hist_doy_cos"]
    if bool(cfg.get("use_payday", False)):
        history_features += ["hist_is_payday", "hist_is_post_payday"]

    future_features = [
        "fut_dow_sin",
        "fut_dow_cos",
        "fut_doy_sin",
        "fut_doy_cos",
        "horizon_scaled",
        "fut_log1p_onpromotion",
    ]
    if bool(cfg.get("use_holiday", False)):
        future_features += list(HOLIDAY_LSTM_COLUMNS)
    if bool(cfg.get("use_payday", False)):
        future_features += ["fut_is_payday", "fut_is_post_payday"]
    if bool(cfg.get("use_lag364", False)):
        future_features += ["lag364_log", "lag364_obs", "lag364_week_mean"]
    if bool(cfg.get("use_rich_lags", False)):
        future_features += [
            "rich_lag_0", "rich_lag_1", "rich_lag_2", "rich_lag_3",
            "rich_mean_7", "rich_mean_14", "rich_mean_28", "rich_mean_56",
            "rich_trend_7_28", "rich_zero_rate_28", "rich_promo_lift", "rich_same_dow_mean",
        ]

    static_features = ["store_nbr_code (emb=8)", "family_code (emb=8)"]
    if bool(cfg.get("static_embeddings", False)):
        for name in panel.static_names:
            if name not in ("store_nbr", "family"):
                static_features.append(f"{name}_code (emb=4)")

    return {
        "history_features": history_features,
        "future_features": future_features,
        "static_features": static_features,
        "lookback": int(config["lookback"]),
        "horizon": int(config["horizon"]),
        "residual_anchor": bool(cfg.get("residual_anchor", False)),
        "anchor_decay": float(cfg.get("anchor_decay", 1.0)),
        "zero_window_days": int(cfg.get("zero_window_days", 0)),
    }


def load_lstm_for_inference(
    checkpoint_path: str | Path,
    data_dir: str | Path,
    config_path: str | Path | None = None,
    cutoff: str | None = None,
    device: str = "cpu",
):
    """Load trained PyTorch Forecaster + aligned input tensors for inference or XAI.

    Returns
    -------
    model : torch.nn.Module (in eval() mode on `device`)
    tensors : dict with keys:
        - history:    FloatTensor (N_series=1782, lookback, hist_dim)
        - future:     FloatTensor (N_series=1782, horizon, future_dim)
        - store:      LongTensor  (N_series=1782,)
        - family:     LongTensor  (N_series=1782,)
        - static_cat: LongTensor  (N_series=1782, n_extra_static) or None
        - anchor:     FloatTensor (N_series=1782, horizon) or None
    meta : dict (panel, config, cutoff, feature_info, tensor_shapes)
    """
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    if config_path is None:
        candidate = ckpt_path.parent / "config.json"
        if not candidate.exists():
            raise FileNotFoundError(
                f"config.json not found next to checkpoint ({candidate}); pass --config explicitly."
            )
        config_path = candidate
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))

    panel = load_panel(data_dir)
    if cutoff is None:
        cutoff = str(panel.train.date.max().date())

    cfg = config["lstm"]
    holiday_matrix = load_holiday_matrix(panel.data_dir, panel) if bool(cfg.get("use_holiday", False)) else None
    oil_bundle = load_oil_stats(panel.data_dir, cutoff) if bool(cfg.get("use_oil", False)) else None
    tx_bundle = load_transactions_matrix(panel.data_dir, panel) if bool(cfg.get("use_transactions", False)) else None
    group_means = compute_group_means_matrix(panel) if bool(cfg.get("use_group_means", False)) else None
    extra_static = _extract_extra_static(panel, config)

    hist_inf, future_inf, _, anchor_inf = _build_window(
        panel,
        cutoff,
        config["lookback"],
        config["horizon"],
        config,
        holiday_matrix=holiday_matrix,
        oil_bundle=oil_bundle,
        tx_bundle=tx_bundle,
        group_means=group_means,
    )

    torch_device = torch.device(device)
    model = make_lstm(panel, config)
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.to(torch_device)
    model.eval()

    tensors = {
        "history": torch.from_numpy(hist_inf).to(torch_device),
        "future": torch.from_numpy(future_inf).to(torch_device),
        "store": torch.from_numpy(panel.store_codes).to(torch_device),
        "family": torch.from_numpy(panel.family_codes).to(torch_device),
        "static_cat": torch.from_numpy(extra_static).to(torch_device) if extra_static is not None else None,
        "anchor": torch.from_numpy(anchor_inf).to(torch_device) if anchor_inf is not None else None,
    }

    feature_info = describe_feature_order(panel, config)
    tensor_shapes = {k: (list(v.shape) if v is not None else None) for k, v in tensors.items()}
    meta = {
        "panel": panel,
        "config": config,
        "cutoff": cutoff,
        "checkpoint": str(ckpt_path),
        "config_path": str(config_path),
        "feature_info": feature_info,
        "tensor_shapes": tensor_shapes,
    }
    return model, tensors, meta


def predict_from_loaded(model, tensors: dict, meta: dict) -> np.ndarray:
    """Run forward pass + residual anchor + inverse log1p + optional zero-window mask."""
    with torch.no_grad():
        pred_log = model(
            tensors["history"],
            tensors["future"],
            tensors["store"],
            tensors["family"],
            static_cat=tensors["static_cat"],
        )
        if tensors["anchor"] is not None:
            pred_log = pred_log + tensors["anchor"]
    prediction = np.maximum(0.0, np.expm1(pred_log.cpu().numpy().astype(np.float64))).astype(np.float32)

    zero_days = int(meta["config"]["lstm"].get("zero_window_days", 0))
    if zero_days > 0:
        inactive = zero_sales_mask(meta["panel"], meta["cutoff"], zero_days)
        prediction[inactive] = 0.0
    return prediction


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone inference for trained Pure DL lstm.pt checkpoints")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Path to lstm.pt checkpoint")
    parser.add_argument("--config", default=None, type=Path, help="Path to config.json (defaults to <ckpt_dir>/config.json)")
    parser.add_argument("--data", default=Path("data/raw"), type=Path, help="Path to Kaggle raw CSV directory")
    parser.add_argument("--mode", choices=["val", "test"], default="val", help="'val' for cutoff validation, 'test' for Kaggle test.csv")
    parser.add_argument("--cutoff", default=None, help="Last observed date (YYYY-MM-DD). Auto-detected from run.json in val mode if omitted.")
    parser.add_argument("--device", default="cpu", help="PyTorch device ('cpu' or 'cuda')")
    parser.add_argument("--out", default=None, type=Path, help="Optional output directory to save predictions CSV")
    parser.add_argument("--verify-against", default=None, type=Path, help="Optional validation_predictions.csv to verify exact reproduction")
    args = parser.parse_args()

    cutoff = args.cutoff
    if args.mode == "val" and cutoff is None:
        run_json = args.checkpoint.parent / "run.json"
        if run_json.exists():
            cutoff = json.loads(run_json.read_text(encoding="utf-8")).get("cutoff")
        if cutoff is None:
            parser.error("--cutoff is required in --mode val when run.json is absent")
    elif args.mode == "test":
        cutoff = None  # defaults to panel.train.date.max() = 2017-08-15

    model, tensors, meta = load_lstm_for_inference(
        checkpoint_path=args.checkpoint,
        data_dir=args.data,
        config_path=args.config,
        cutoff=cutoff,
        device=args.device,
    )
    preds = predict_from_loaded(model, tensors, meta)
    panel = meta["panel"]
    actual_cutoff = meta["cutoff"]

    summary = {
        "mode": args.mode,
        "checkpoint": meta["checkpoint"],
        "config_path": meta["config_path"],
        "cutoff": actual_cutoff,
        "device": args.device,
        "tensor_shapes": meta["tensor_shapes"],
        "feature_info": meta["feature_info"],
        "prediction_stats": {
            "shape": list(preds.shape),
            "min": float(preds.min()),
            "max": float(preds.max()),
            "mean": float(preds.mean()),
            "zero_count": int((preds == 0.0).sum()),
        },
    }

    if args.mode == "val":
        expected = panel.train.loc[
            (panel.train.date > pd.Timestamp(actual_cutoff))
            & (panel.train.date <= pd.Timestamp(actual_cutoff) + pd.Timedelta(days=preds.shape[1]))
        ]
        val_df = expected.merge(
            prediction_frame(panel, actual_cutoff, preds),
            on=["date", "store_nbr", "family"],
            validate="one_to_one",
        )
        val_df["horizon"] = (val_df.date - pd.Timestamp(actual_cutoff)).dt.days
        summary["val_metrics"] = {
            "rmsle": rmsle(val_df.sales, val_df.prediction),
            "mae": float(np.abs(val_df.sales - val_df.prediction).mean()),
            "n": int(len(val_df)),
        }
        if args.out is not None:
            args.out.mkdir(parents=True, exist_ok=True)
            score(panel, actual_cutoff, preds, args.out)
            prediction_frame(panel, actual_cutoff, preds).to_csv(args.out / "predictions.csv", index=False)
            summary["saved_to"] = str(args.out)

        if args.verify_against is not None:
            ref = pd.read_csv(args.verify_against, parse_dates=["date"])
            merged = ref[["id", "prediction"]].merge(
                val_df[["id", "prediction"]],
                on="id",
                suffixes=("_ref", "_new"),
                validate="one_to_one",
            )
            max_abs_diff = float(np.max(np.abs(merged["prediction_ref"] - merged["prediction_new"])))
            max_log_diff = float(
                np.max(np.abs(np.log1p(merged["prediction_ref"]) - np.log1p(merged["prediction_new"])))
            )
            summary["verification"] = {
                "reference": str(args.verify_against),
                "matched_rows": int(len(merged)),
                "max_abs_diff_sales": max_abs_diff,
                "max_abs_diff_log1p": max_log_diff,
                "exact_match": bool(max_log_diff < 1e-5),
            }
    else:
        if args.out is not None:
            args.out.mkdir(parents=True, exist_ok=True)
            sub = submission(panel, actual_cutoff, preds, args.out)
            prediction_frame(panel, actual_cutoff, preds).to_csv(args.out / "predictions.csv", index=False)
            summary["saved_to"] = str(args.out)
            summary["submission_rows"] = int(len(sub))

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
