"""XAI for a saved validation run, never fabricated training results."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_panel
from .features import tabular, window
from .models import _build_aux_context, _window_aux


def _validation_cases(panel, cutoff, horizon, prediction_path):
    """Align saved validation outcomes to the feature matrix using forecast keys."""
    required = {"date", "store_nbr", "family", "sales", "prediction"}
    validation = pd.read_csv(prediction_path, parse_dates=["date"])
    missing = required - set(validation.columns)
    if missing:
        raise ValueError(f"Validation predictions missing columns: {sorted(missing)}")
    keys = ["date", "store_nbr", "family"]
    if validation[keys].isna().any().any():
        raise ValueError("Validation predictions contain missing forecast keys")
    if validation.duplicated(keys).any():
        raise ValueError("Validation predictions contain duplicate forecast keys")

    cutoff_position = panel.position(cutoff)
    dates = panel.dates[cutoff_position + 1:cutoff_position + horizon + 1]
    if len(dates) != horizon:
        raise ValueError("Validation horizon is outside the available feature dates")
    groups = panel.groups.to_frame(index=False)
    expected = groups.iloc[np.repeat(np.arange(len(groups)), horizon)].reset_index(drop=True)
    expected["date"] = np.tile(dates, len(groups))
    expected["_row"] = np.arange(len(expected))

    aligned = expected.merge(
        validation,
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
        sort=False,
    )
    if (aligned["_merge"] != "both").any():
        missing_predictions = int((aligned["_merge"] == "left_only").sum())
        unexpected_predictions = int((aligned["_merge"] == "right_only").sum())
        raise ValueError(
            "Validation forecast keys do not match reconstructed features: "
            f"{missing_predictions} missing, {unexpected_predictions} extra"
        )
    aligned = aligned.sort_values("_row", kind="stable").reset_index(drop=True)
    expected_horizon = (aligned.date - pd.Timestamp(cutoff)).dt.days.to_numpy()
    if "horizon" in aligned:
        supplied_horizon = pd.to_numeric(aligned.horizon, errors="raise").to_numpy()
        if not np.array_equal(supplied_horizon, expected_horizon):
            raise ValueError("Saved validation horizon values disagree with cutoff and dates")
    aligned["horizon"] = expected_horizon
    aligned["prediction"] = pd.to_numeric(aligned.prediction, errors="raise")
    predictions = aligned.prediction.to_numpy(dtype=float)
    if not np.isfinite(predictions).all() or (predictions < 0).any():
        raise ValueError("Saved validation predictions must be finite and nonnegative")
    aligned["sales"] = pd.to_numeric(aligned.sales, errors="raise")
    actual = aligned.sales.dropna().to_numpy(dtype=float)
    if not np.isfinite(actual).all() or (actual < 0).any():
        raise ValueError("Observed validation sales must be finite and nonnegative")
    return aligned.drop(columns=["_row", "_merge"])


def _select_local_cases(sample, sample_values, validation_sample):
    """Select distinct representative, promotion, and large-error sample rows."""
    known = validation_sample.sales.notna().to_numpy()
    absolute_error = np.abs(
        validation_sample.prediction.to_numpy(dtype=float)
        - validation_sample.sales.fillna(0).to_numpy(dtype=float)
    )
    choices = []

    valid_rows = np.flatnonzero(known)
    if not len(valid_rows):
        raise ValueError("The SHAP sample has no rows with observed validation sales")
    median_error = float(np.median(absolute_error[valid_rows]))
    typical_order = valid_rows[np.argsort(np.abs(absolute_error[valid_rows] - median_error))]
    typical = int(typical_order[0])
    choices.append(("typical", typical, "closest sampled error to median"))

    promo_index = sample.columns.get_loc("promo_log") if "promo_log" in sample else None
    if promo_index is not None:
        promo_rows = np.flatnonzero(sample.iloc[:, promo_index].to_numpy(dtype=float) > 0)
        if len(promo_rows):
            promo_effect = np.abs(sample_values.values[promo_rows, promo_index])
            for candidate in promo_rows[np.argsort(-promo_effect)]:
                if int(candidate) not in {row for _, row, _ in choices}:
                    choices.append(("promotion", int(candidate), "positive promo_log with largest absolute SHAP"))
                    break

    large_order = valid_rows[np.argsort(-absolute_error[valid_rows])]
    for candidate in large_order:
        if int(candidate) not in {row for _, row, _ in choices}:
            choices.append(("large_error", int(candidate), "largest remaining absolute sales error"))
            break
    return choices


def _validate_prediction_match(raw_predictions, validation_predictions, tolerance=1e-5):
    """Ensure saved sales-scale predictions came from this checkpoint/sample."""
    raw_predictions = np.asarray(raw_predictions, dtype=float).reshape(-1)
    validation_predictions = np.asarray(validation_predictions, dtype=float).reshape(-1)
    if raw_predictions.shape != validation_predictions.shape:
        raise ValueError("Model and saved validation prediction counts differ")
    if not np.isfinite(raw_predictions).all() or not np.isfinite(validation_predictions).all():
        raise ValueError("Model or saved validation predictions contain NaN or infinity")
    with np.errstate(over="ignore", invalid="ignore"):
        sales_predictions = np.maximum(0.0, np.expm1(raw_predictions))
    if not np.isfinite(sales_predictions).all():
        raise ValueError("Checkpoint produced non-finite sales-scale predictions")
    if not np.allclose(sales_predictions, validation_predictions, atol=tolerance, rtol=tolerance):
        max_error = float(np.max(np.abs(sales_predictions - validation_predictions), initial=0.0))
        raise ValueError(
            "Saved validation predictions do not match this LightGBM checkpoint after "
            f"expm1 and nonnegative clipping (max_abs_error={max_error:.6g}, "
            f"tolerance={tolerance})"
        )


def _load_lightgbm_checkpoint(checkpoint):
    """Load LightGBM text checkpoints after normalizing checkout line endings in memory."""
    import lightgbm as lgb

    checkpoint = Path(checkpoint)
    try:
        with checkpoint.open("r", encoding="utf-8", newline="") as stream:
            model_text = stream.read()
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"Unable to read LightGBM checkpoint {checkpoint}: {exc}") from exc
    model_text = model_text.replace("\r\n", "\n")
    if not model_text.strip():
        raise ValueError(f"Unable to load LightGBM checkpoint {checkpoint}: file is empty")
    try:
        return lgb.Booster(model_str=model_text)
    except Exception as exc:
        raise ValueError(
            f"Unable to load LightGBM checkpoint {checkpoint}: invalid LightGBM text model: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def explain_tree(panel, run, config, cutoff, *, checkpoint=None, prediction_path=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(checkpoint) if checkpoint is not None else run / "lightgbm.txt"
    prediction_path = (
        Path(prediction_path) if prediction_path is not None
        else run / "validation_predictions.csv"
    )
    output_names = [
        "xai_global.csv", "xai_global.png", "xai_importance_bar.png",
        "xai_shap_values.csv", "xai_selected_cases.csv", "xai_metadata.json",
        "xai_example_typical.png", "xai_example_promotion.png", "xai_example_large_error.png",
        "xai_notes.txt",
    ]
    existing = [name for name in output_names if (run / name).exists()]
    if existing:
        raise FileExistsError(
            f"Refusing to overwrite existing XAI artifacts in {run}: {existing}"
        )

    hist, future, _ = window(panel, cutoff, config["lookback"], config["horizon"])
    aux_context = _build_aux_context(panel, config)
    aux = _window_aux(panel, cutoff, config["horizon"], aux_context)
    frame = tabular(panel, hist, future, config["feature_set"], aux=aux)
    model = _load_lightgbm_checkpoint(checkpoint)
    model_features = model.feature_name()
    if not model_features or len(model_features) != len(set(model_features)):
        raise ValueError("LightGBM checkpoint has an empty or duplicate feature schema")
    missing = [name for name in model_features if name not in frame.columns]
    if missing:
        raise ValueError(f"Reconstructed features missing from checkpoint schema: {missing}")
    frame = frame.loc[:, model_features]
    if frame.columns.tolist() != model_features:
        raise ValueError("Reconstructed feature names/order differ from checkpoint")

    validation = _validation_cases(panel, cutoff, config["horizon"], prediction_path)
    if len(validation) != len(frame):
        raise ValueError("Validation predictions and reconstructed feature row counts differ")
    ids = np.random.default_rng(config["seed"]).choice(len(frame), min(512, len(frame)), replace=False)
    sample = frame.iloc[ids]
    values = shap.TreeExplainer(
        model, feature_perturbation="tree_path_dependent", model_output="raw"
    )(sample)
    shap_matrix = np.asarray(values.values, dtype=float)
    if shap_matrix.shape != (len(sample), len(model_features)):
        raise ValueError(
            f"SHAP shape mismatch: expected {(len(sample), len(model_features))}, "
            f"got {shap_matrix.shape}"
        )
    shap_feature_names = list(values.feature_names) if values.feature_names is not None else []
    if shap_feature_names != model_features:
        raise ValueError("SHAP feature names/order differ from the checkpoint schema")
    raw_predictions = np.asarray(model.predict(sample, raw_score=True), dtype=float).reshape(-1)
    _validate_prediction_match(
        raw_predictions, validation.iloc[ids].prediction.to_numpy(dtype=float)
    )
    base_values = np.asarray(values.base_values, dtype=float).reshape(-1)
    if base_values.size == 1:
        base_values = np.repeat(base_values, len(sample))
    if base_values.shape != raw_predictions.shape:
        raise ValueError("SHAP base values do not match the sample row count")
    reconstructed = base_values + shap_matrix.sum(axis=1)
    additivity_error = np.abs(reconstructed - raw_predictions)
    tolerance = 1e-6
    if not np.isfinite(shap_matrix).all() or not np.isfinite(raw_predictions).all():
        raise ValueError("SHAP values or raw predictions contain NaN or infinity")
    if not np.allclose(reconstructed, raw_predictions, atol=tolerance, rtol=0):
        raise ValueError(
            "SHAP additivity check failed: "
            f"max_abs_error={additivity_error.max():.6g}, tolerance={tolerance}"
        )

    importance = pd.DataFrame({
        "feature": model_features,
        "mean_abs_shap": np.abs(shap_matrix).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    importance.to_csv(run / "xai_global.csv", index=False)
    shap.plots.beeswarm(values, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(run / "xai_global.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    shap.plots.bar(values, max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(run / "xai_importance_bar.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    sample_validation = validation.iloc[ids].reset_index(drop=True)
    sample_values = values
    selected = _select_local_cases(sample, sample_values, sample_validation)
    case_rows = []
    for case_name, sample_index, reason in selected:
        explanation_index = values[sample_index]
        shap.plots.waterfall(explanation_index, show=False)
        plt.savefig(run / f"xai_example_{case_name}.png", dpi=150, bbox_inches="tight")
        plt.close("all")

        outcome = sample_validation.iloc[sample_index]
        prediction = float(outcome.prediction)
        actual = float(outcome.sales) if pd.notna(outcome.sales) else np.nan
        case_rows.append({
            "case": case_name,
            "selection_reason": reason,
            "date": outcome.date,
            "store_nbr": outcome.store_nbr,
            "family": outcome.family,
            "horizon": int((pd.Timestamp(outcome.date) - pd.Timestamp(cutoff)).days),
            "actual_sales": actual,
            "validation_prediction_sales": prediction,
            "absolute_error_sales": abs(prediction - actual) if np.isfinite(actual) else np.nan,
            "error_direction": (
                "overprediction" if prediction > actual else "underprediction"
            ) if np.isfinite(actual) and prediction != actual else "exact_or_unscored",
            "base_value_log1p": float(base_values[sample_index]),
            "shap_sum_log1p": float(shap_matrix[sample_index].sum()),
            "model_raw_prediction_log1p": float(raw_predictions[sample_index]),
            "shap_max_abs_additivity_error": float(additivity_error[sample_index]),
        })

    pd.DataFrame(case_rows).to_csv(run / "xai_selected_cases.csv", index=False)
    key_columns = ["date", "store_nbr", "family", "horizon"]
    sample_keys = sample_validation[key_columns].reset_index(drop=True)
    shap_frame = pd.DataFrame(
        shap_matrix, columns=[f"shap_{name}" for name in model_features]
    )
    shap_frame.insert(0, "raw_prediction_log1p", raw_predictions)
    shap_frame.insert(0, "base_value_log1p", base_values)
    pd.concat([sample_keys, shap_frame], axis=1).to_csv(
        run / "xai_shap_values.csv", index=False
    )
    metadata = {
        "model": "lightgbm",
        "checkpoint": str(checkpoint),
        "cutoff": str(pd.Timestamp(cutoff).date()),
        "horizon": int(config["horizon"]),
        "feature_set": config["feature_set"],
        "feature_names": model_features,
        "sample_size": int(len(sample)),
        "sample_seed": int(config["seed"]),
        "output_scale": "raw model output on log1p(sales) scale",
        "max_abs_additivity_error": float(additivity_error.max(initial=0.0)),
        "mean_abs_additivity_error": float(additivity_error.mean()),
        "additivity_tolerance": tolerance,
        "validation_predictions": str(prediction_path),
    }
    (run / "xai_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (run/"xai_notes.txt").write_text(
        "Tree SHAP explains raw LightGBM output on the log1p(sales) scale, "
        "before expm1 and pipeline postprocessing. Global results use a fixed-seed "
        "sample of validation rows. Local cases are selected from saved validation "
        "outcomes and joined by date/store_nbr/family. "
        "Associations explain this model, not causal effects.", encoding="utf-8")


def explain_neural(panel, run, config, cutoff):
    import torch
    from .models import make_lstm

    model = make_lstm(panel, config)
    model.load_state_dict(torch.load(run/"lstm.pt", map_location="cpu", weights_only=True))
    model.eval()
    hist, future, _ = window(panel, cutoff, config["lookback"], config["horizon"])
    selected = np.random.default_rng(config["seed"]).choice(len(hist), min(24, len(hist)), replace=False)
    records, checks = [], []
    # Conditional IG: explain continuous sales/promo history and future promo.
    # Calendar, observed flags, store/family embeddings remain fixed at actual context.
    for group in selected:
        actual_h = torch.from_numpy(hist[group:group+1])
        actual_f = torch.from_numpy(future[group:group+1])
        base_h, base_f = actual_h.clone(), actual_f.clone()
        base_h[:, :, :2] = 0
        base_f[:, :, 5] = 0
        store = torch.tensor(panel.store_codes[group:group+1])
        family = torch.tensor(panel.family_codes[group:group+1])
        for horizon_index in [0, 7, 15]:
            sum_h, sum_f = torch.zeros_like(actual_h), torch.zeros_like(actual_f)
            # Midpoint quadrature; completeness residual is recorded explicitly.
            for step in range(32):
                alpha = (step+0.5)/32
                path_h = (base_h+alpha*(actual_h-base_h)).requires_grad_(True)
                path_f = (base_f+alpha*(actual_f-base_f)).requires_grad_(True)
                output = model(path_h, path_f, store, family)[0, horizon_index]
                grad_h, grad_f = torch.autograd.grad(output, (path_h, path_f))
                sum_h += grad_h.detach()/32
                sum_f += grad_f.detach()/32
            attr_h = ((actual_h-base_h)*sum_h).numpy()[0]
            attr_f = ((actual_f-base_f)*sum_f).numpy()[0]
            with torch.no_grad():
                difference = float(model(actual_h, actual_f, store, family)[0, horizon_index] -
                                   model(base_h, base_f, store, family)[0, horizon_index])
            checks.append({"group": int(group), "horizon": horizon_index+1,
                           "output_difference_log": difference,
                           "attribution_sum": float(attr_h.sum()+attr_f.sum()),
                           "completeness_residual": difference-float(attr_h.sum()+attr_f.sum())})
            for index in range(len(attr_h)):
                for channel, name in enumerate(["history_sales_log", "history_promo_log"]):
                    records.append({"store_nbr": panel.groups[group][0], "family": panel.groups[group][1],
                                    "horizon": horizon_index+1, "feature": name,
                                    "relative_day": index-len(attr_h)+1,
                                    "attribution": float(attr_h[index, channel])})
            for index in range(len(attr_f)):
                records.append({"store_nbr": panel.groups[group][0], "family": panel.groups[group][1],
                                "horizon": horizon_index+1, "feature": "future_promo_log",
                                "relative_day": index+1, "attribution": float(attr_f[index, 5])})
    pd.DataFrame(records).to_csv(run/"xai_integrated_gradients.csv", index=False)
    pd.DataFrame(checks).to_csv(run/"xai_completeness.csv", index=False)
    (run/"xai_notes.txt").write_text(
        "Conditional Integrated Gradients in raw log1p(sales) output. "
        "Zero sales/promo baseline; calendar, observation flags and identities held fixed. "
        "24 sampled series, horizons 1/8/16, 32 integration steps. "
        "Check completeness residual; repeat with alternative baseline and more steps. "
        "This does not explain categorical embeddings and is not causal evidence.", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path,
                        help="Optional LightGBM checkpoint path; defaults to RUN/lightgbm.txt")
    parser.add_argument("--validation-predictions", type=Path,
                        help="Optional keyed validation CSV; defaults to RUN/validation_predictions.csv")
    parser.add_argument("--out", type=Path,
                        help="Output directory; defaults to RUN when RUN is a directory")
    args = parser.parse_args()
    run_info_path = args.run / "run.json" if args.run.is_dir() else args.run
    output = args.out or (args.run if args.run.is_dir() else args.run.parent)
    info = json.loads(run_info_path.read_text(encoding="utf-8"))
    validation_predictions = args.validation_predictions or output / "validation_predictions.csv"
    if not validation_predictions.exists():
        parser.error("Explain a saved validation run; select report cases with known outcomes")
    panel = load_panel(args.data)
    if info["model"] == "lightgbm":
        info["config"] = {**info["config"], "_data_dir": str(args.data)}
        explain_tree(
            panel,
            output,
            info["config"],
            info["cutoff"],
            checkpoint=args.checkpoint,
            prediction_path=validation_predictions,
        )
    elif info["model"] == "lstm":
        explain_neural(panel, output, info["config"], info["cutoff"])
    else:
        parser.error("XAI starter supports lightgbm/lstm; explain baseline explicitly if it wins")


if __name__ == "__main__":
    main()
