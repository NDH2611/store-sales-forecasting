"""Train 6 diverse Non-DL branches on 4 rolling 16-day validation folds + test.

Designed for Kaggle GPU (CatBoost GPU + XGBoost CUDA + LightGBM multi-core CPU)
with automatic fallback to CPU. Completely isolated under ``hybrid_v2/``.

Usage:
    py -3.11 -m hybrid_v2.train_nondl --branch lgb_full --data-dir data/raw
    py -3.11 -m hybrid_v2.train_nondl --branch all --data-dir /kaggle/input/store-sales-time-series-forecasting
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .features import (
    TEST_START,
    build_feature_table,
    compute_recency_weights,
    get_clean_train_mask,
    get_rolling_folds,
    load_raw_tables,
    rmsle_log1p,
)

ALL_BRANCHES = (
    "lgb_full",
    "lgb_direct_horizon",
    "lgb_direct_horizon_v2",
    "cb_full",
    "cb_direct_horizon",
    "res_multi_4fold",
    "lgb_wow_cluster",
    "xgb_full",
    "xgb_direct_horizon",
)

HORIZON_BUCKETS = (
    (1, 3, 3),    # horizon 1..3  -> min_lag=3
    (4, 7, 7),    # horizon 4..7  -> min_lag=7
    (8, 11, 11),  # horizon 8..11 -> min_lag=11
    (12, 16, 16), # horizon 12..16 -> min_lag=16
)


CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def load_branch_config(branch: str, config_override: str | None = None) -> dict[str, Any]:
    """Load JSON hyperparameter config for a branch from ``hybrid_v2/configs/``."""
    cfg_path = Path(config_override) if config_override else (CONFIG_DIR / f"{branch}.json")
    if cfg_path.exists():
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    return {"branch": branch}


def _detect_cuda() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _prep_catboost_frame(df: pd.DataFrame, feature_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    X = df[feature_cols].copy()
    for c in cat_cols:
        if c in X.columns:
            X[c] = X[c].astype(str)
    return X


HIGH_CARD_CATS = {"store_family", "cluster_fam_dow"}


def _fit_predict_lgb(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_val: pd.DataFrame | None,
    y_val: np.ndarray | None,
    X_pred: pd.DataFrame,
    cat_cols: list[str],
    params: dict[str, Any],
    n_estimators: int,
    seed: int,
) -> tuple[np.ndarray, int]:
    import lightgbm as lgb

    keep_cols = [c for c in X_tr.columns if c not in HIGH_CARD_CATS]
    X_tr = X_tr[keep_cols]
    X_pred = X_pred[keep_cols]
    if X_val is not None:
        X_val = X_val[keep_cols]

    cat_in = [c for c in cat_cols if c in keep_cols]
    lgb_params: dict[str, Any] = {
        "objective": params.get("objective", "regression"),
        "metric": "rmse",
        "learning_rate": params.get("learning_rate", 0.04),
        "num_leaves": params.get("num_leaves", 95),
        "min_child_samples": params.get("min_child_samples", 40),
        "subsample": params.get("subsample", 0.8),
        "subsample_freq": params.get("subsample_freq", 1),
        "colsample_bytree": params.get("colsample_bytree", 0.75),
        "reg_alpha": params.get("reg_alpha", 1.0),
        "reg_lambda": params.get("reg_lambda", 5.0),
        "max_cat_threshold": 32,
        "cat_smooth": 20.0,
        "min_data_per_group": 50,
        "seed": seed,
        "feature_fraction_seed": seed,
        "bagging_seed": seed,
        "num_threads": int(os.environ.get("HYBRID_N_JOBS", max(1, (os.cpu_count() or 4)))),
        "verbosity": -1,
    }
    if "alpha" in params:
        lgb_params["alpha"] = float(params["alpha"])

    dtrain = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, categorical_feature=cat_in, free_raw_data=False)
    valid_sets = []
    callbacks = []
    if X_val is not None and y_val is not None:
        dval = lgb.Dataset(X_val, label=y_val, categorical_feature=cat_in, reference=dtrain, free_raw_data=False)
        valid_sets = [dval]
        callbacks = [lgb.early_stopping(stopping_rounds=100, verbose=False)]

    booster = lgb.train(
        lgb_params,
        dtrain,
        num_boost_round=n_estimators,
        valid_sets=valid_sets if valid_sets else None,
        callbacks=callbacks if callbacks else None,
    )
    best_iter = int(booster.best_iteration) if booster.best_iteration and booster.best_iteration > 0 else n_estimators
    preds = booster.predict(X_pred, num_iteration=best_iter).astype("float64")
    return preds, best_iter


def _fit_predict_cb(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_val: pd.DataFrame | None,
    y_val: np.ndarray | None,
    X_pred: pd.DataFrame,
    cat_cols: list[str],
    iterations: int,
    seed: int,
    use_gpu: bool,
    depth: int = 7,
    learning_rate: float = 0.045,
    l2_leaf_reg: float = 6.0,
    max_ctr_complexity: int | None = None,
    loss_function: str = "RMSE",
) -> tuple[np.ndarray, int]:
    from catboost import CatBoostRegressor, Pool

    cat_in = [c for c in cat_cols if c in X_tr.columns]
    tr_pool = Pool(X_tr, label=y_tr, weight=w_tr, cat_features=cat_in)
    pred_pool = Pool(X_pred, cat_features=cat_in)

    cb_params: dict[str, Any] = {
        "iterations": iterations,
        "learning_rate": learning_rate,
        "depth": depth,
        "l2_leaf_reg": l2_leaf_reg,
        "loss_function": loss_function,
        "eval_metric": "RMSE",
        "random_seed": seed,
        "verbose": 0,
        "task_type": "GPU" if use_gpu else "CPU",
    }
    if max_ctr_complexity is not None and not use_gpu:
        cb_params["max_ctr_complexity"] = int(max_ctr_complexity)
    if not use_gpu:
        cb_params["thread_count"] = int(os.environ.get("HYBRID_N_JOBS", max(1, (os.cpu_count() or 4))))

    model = CatBoostRegressor(**cb_params)
    if X_val is not None and y_val is not None:
        val_pool = Pool(X_val, label=y_val, cat_features=cat_in)
        model.fit(tr_pool, eval_set=val_pool, early_stopping_rounds=120, use_best_model=True)
        best_iter = int(model.get_best_iteration() or iterations)
    else:
        model.fit(tr_pool)
        best_iter = iterations

    preds = model.predict(pred_pool).astype("float64")
    return preds, max(best_iter, 100)


def _fit_predict_xgb(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_val: pd.DataFrame | None,
    y_val: np.ndarray | None,
    X_pred: pd.DataFrame,
    n_estimators: int,
    seed: int,
    use_gpu: bool,
    xgb_overrides: dict[str, Any] | None = None,
) -> tuple[np.ndarray, int]:
    import xgboost as xgb

    keep_cols = [c for c in X_tr.columns if c not in HIGH_CARD_CATS]
    X_tr = X_tr[keep_cols]
    X_pred = X_pred[keep_cols]
    if X_val is not None:
        X_val = X_val[keep_cols]

    ov = xgb_overrides or {}
    params: dict[str, Any] = {
        "objective": ov.get("objective", "reg:squarederror"),
        "eval_metric": "rmse",
        "n_estimators": n_estimators,
        "learning_rate": ov.get("learning_rate", 0.035),
        "max_depth": ov.get("max_depth", 7),
        "min_child_weight": ov.get("min_child_weight", 30),
        "subsample": ov.get("subsample", 0.8),
        "colsample_bytree": ov.get("colsample_bytree", 0.75),
        "reg_alpha": ov.get("reg_alpha", 1.0),
        "reg_lambda": ov.get("reg_lambda", 5.0),
        "tree_method": "hist",
        "device": "cuda" if use_gpu else "cpu",
        "enable_categorical": True,
        "max_cat_to_onehot": 8,
        "random_state": seed,
        "verbosity": 0,
    }
    if not use_gpu:
        params["n_jobs"] = int(os.environ.get("HYBRID_N_JOBS", max(1, (os.cpu_count() or 4))))
    if "huber_slope" in ov:
        params["huber_slope"] = float(ov["huber_slope"])
    if X_val is not None and y_val is not None:
        params["early_stopping_rounds"] = 100

    model = xgb.XGBRegressor(**params)
    fit_kwargs: dict[str, Any] = {"sample_weight": w_tr}
    if X_val is not None and y_val is not None:
        fit_kwargs["eval_set"] = [(X_val, y_val)]
        fit_kwargs["verbose"] = False

    model.fit(X_tr, y_tr, **fit_kwargs)
    best_iter = int(getattr(model, "best_iteration", 0) or n_estimators)
    preds = model.predict(X_pred).astype("float64")
    return preds, max(best_iter, 100)


def _select_wow_cluster_features(feature_cols: list[str], cat_cols: list[str]) -> tuple[list[str], list[str]]:
    """Focused feature subset emphasizing cluster-level & store WoW dynamics."""
    keep_prefixes = (
        "dow", "day", "month", "year", "is_", "days_", "doy_",
        "oil_", "dcoilwtico", "any_holiday",
        "log_promo", "promo_", "family_promo", "store_promo",
        "trans_", "baseline_", "trend_", "yoy_", "wow_",
        "cluster_fam_", "store_vs_cluster", "family_all_", "store_all_",
        "zero_rate_", "roll_mean_28", "roll_mean_56", "roll_med_28",
        "lag_21", "lag_28", "lag_35", "lag_42", "lag_364",
    )
    selected = [c for c in feature_cols if c in cat_cols or c.startswith(keep_prefixes)]
    cats = [c for c in cat_cols if c in selected]
    return selected, cats


def _run_standard_branch(
    branch: str,
    df: pd.DataFrame,
    feature_cols: list[str],
    cat_cols: list[str],
    n_folds: int,
    fast: bool,
    use_gpu: bool,
    cfg: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    cfg = cfg or {}
    folds = get_rolling_folds(n_folds=n_folds)
    test_mask = (df["is_test"] == 1).values
    test_df = df.loc[test_mask].copy().reset_index(drop=True)

    use_cols = list(feature_cols)
    use_cats = list(cat_cols)
    if branch == "lgb_wow_cluster":
        use_cols, use_cats = _select_wow_cluster_features(feature_cols, cat_cols)

    is_residual = branch == "res_multi_4fold"
    is_lgb_std = branch.startswith("lgb_")
    is_cb_std = branch.startswith("cb_")
    is_xgb_std = branch.startswith("xgb_")
    half_life = float(cfg.get("half_life_days", 240.0))
    full_blend = float(cfg.get("full_bag_blend", 0.60))
    raw_lgb_p = cfg.get("lgb_params") if is_residual else cfg.get("params")
    lgb_params = dict(raw_lgb_p) if isinstance(raw_lgb_p, dict) else {
        "learning_rate": 0.04,
        "num_leaves": 95 if branch != "lgb_wow_cluster" else 63,
        "min_child_samples": 40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
    }
    if fast:
        lgb_params["learning_rate"] = max(float(lgb_params.get("learning_rate", 0.04)), 0.08)

    cb_p = cfg.get("cb_params") if is_residual else cfg.get("params", {})
    cb_depth = int((cb_p or {}).get("depth", 7))
    cb_lr = float((cb_p or {}).get("learning_rate", 0.045))
    cb_l2 = float((cb_p or {}).get("l2_leaf_reg", 6.0))
    cb_loss = str((cb_p or {}).get("loss_function", "RMSE"))
    xgb_p = cfg.get("params", {}) if is_xgb_std else {}
    res_lgb_w = float(cfg.get("lgb_weight", 0.50))

    n_est_lgb = 200 if fast else int(cfg.get("n_estimators", 2500))
    n_est_cb = 250 if fast else int(cfg.get("iterations", 3000))
    n_est_xgb = 200 if fast else int(cfg.get("n_estimators", 2500))
    default_seeds = [42, 2024] if is_lgb_std else [42]
    seeds = [42] if fast else list(cfg.get("seeds", default_seeds))

    oof_frames: list[pd.DataFrame] = []
    fold_test_preds: list[np.ndarray] = []
    fold_metrics: list[dict[str, Any]] = []
    best_iters_primary: list[int] = []
    best_iters_secondary: list[int] = []

    X_test_std = test_df[use_cols]
    X_test_cb = _prep_catboost_frame(test_df, use_cols, use_cats) if (is_cb_std or is_residual) else None
    base_test = test_df["baseline_multi"].values.astype("float64")

    for fold in folds:
        tr_mask = get_clean_train_mask(df, fold.val_start)
        val_mask = ((df["date"] >= fold.val_start) & (df["date"] <= fold.val_end) & (df["is_test"] == 0)).values

        tr_df = df.loc[tr_mask]
        val_df = df.loc[val_mask]

        w_tr = compute_recency_weights(tr_df["date"], fold.val_start, half_life_days=half_life)
        y_tr = tr_df["y"].values.astype("float64")
        y_val = val_df["y"].values.astype("float64")
        base_tr = tr_df["baseline_multi"].values.astype("float64")
        base_val = val_df["baseline_multi"].values.astype("float64")

        target_tr = (y_tr - base_tr) if is_residual else y_tr
        target_val = (y_val - base_val) if is_residual else y_val

        X_tr_std = tr_df[use_cols]
        X_val_std = val_df[use_cols]

        if is_lgb_std:
            val_p_list, test_p_list = [], []
            for sd in seeds:
                p_all, b_it = _fit_predict_lgb(
                    X_tr_std, target_tr, w_tr, X_val_std, target_val,
                    pd.concat([X_val_std, X_test_std], axis=0),
                    use_cats, lgb_params, n_est_lgb, seed=sd + fold.fold_id,
                )
                val_p_list.append(p_all[: len(val_df)])
                test_p_list.append(p_all[len(val_df) :])
                best_iters_primary.append(b_it)
            val_pred = np.mean(val_p_list, axis=0)
            test_pred = np.mean(test_p_list, axis=0)

        elif is_cb_std:
            X_tr_cb = _prep_catboost_frame(tr_df, use_cols, use_cats)
            X_val_cb = _prep_catboost_frame(val_df, use_cols, use_cats)
            X_vt_cb = pd.concat([X_val_cb, X_test_cb], axis=0)
            val_p_list, test_p_list = [], []
            for sd in seeds:
                p_all, b_it = _fit_predict_cb(
                    X_tr_cb, target_tr, w_tr, X_val_cb, target_val, X_vt_cb,
                    use_cats, n_est_cb, seed=sd + fold.fold_id, use_gpu=use_gpu,
                    depth=cb_depth, learning_rate=cb_lr, l2_leaf_reg=cb_l2, loss_function=cb_loss,
                )
                val_p_list.append(p_all[: len(val_df)])
                test_p_list.append(p_all[len(val_df) :])
                best_iters_primary.append(b_it)
            val_pred = np.mean(val_p_list, axis=0)
            test_pred = np.mean(test_p_list, axis=0)

        elif is_residual:
            # 50% LightGBM Residual + 50% CatBoost Residual (if CatBoost available, else 100% LGBM Residual)
            p_lgb_all, b_lgb = _fit_predict_lgb(
                X_tr_std, target_tr, w_tr, X_val_std, target_val,
                pd.concat([X_val_std, X_test_std], axis=0),
                use_cats, lgb_params, n_est_lgb, seed=100 + fold.fold_id,
            )
            best_iters_primary.append(b_lgb)
            val_lgb = base_val + p_lgb_all[: len(val_df)]
            test_lgb = base_test + p_lgb_all[len(val_df) :]

            try:
                X_tr_cb = _prep_catboost_frame(tr_df, use_cols, use_cats)
                X_val_cb = _prep_catboost_frame(val_df, use_cols, use_cats)
                p_cb_all, b_cb = _fit_predict_cb(
                    X_tr_cb, target_tr, w_tr, X_val_cb, target_val,
                    pd.concat([X_val_cb, X_test_cb], axis=0),
                    use_cats, n_est_cb, seed=200 + fold.fold_id, use_gpu=use_gpu,
                    depth=cb_depth, learning_rate=cb_lr, l2_leaf_reg=cb_l2,
                )
                best_iters_secondary.append(b_cb)
                val_cb = base_val + p_cb_all[: len(val_df)]
                test_cb = base_test + p_cb_all[len(val_df) :]
                val_pred = res_lgb_w * val_lgb + (1.0 - res_lgb_w) * val_cb
                test_pred = res_lgb_w * test_lgb + (1.0 - res_lgb_w) * test_cb
            except ImportError:
                print("[res_multi_4fold] CatBoost not installed; using LightGBM residual only.")
                val_pred = val_lgb
                test_pred = test_lgb

        elif is_xgb_std:
            X_vt_std = pd.concat([X_val_std, X_test_std], axis=0)
            val_p_list, test_p_list = [], []
            for sd in seeds:
                p_all, b_it = _fit_predict_xgb(
                    X_tr_std, target_tr, w_tr, X_val_std, target_val, X_vt_std,
                    n_est_xgb, seed=sd + fold.fold_id, use_gpu=use_gpu, xgb_overrides=xgb_p,
                )
                val_p_list.append(p_all[: len(val_df)])
                test_p_list.append(p_all[len(val_df) :])
                best_iters_primary.append(b_it)
            val_pred = np.mean(val_p_list, axis=0)
            test_pred = np.mean(test_p_list, axis=0)
        else:
            raise ValueError(f"Unknown standard branch: {branch}")

        val_pred = np.clip(val_pred, 0.0, None)
        test_pred = np.clip(test_pred, 0.0, None)
        score = rmsle_log1p(y_val, val_pred)
        print(f"  [{branch}] Fold {fold.fold_id} ({fold.val_start.date()}..{fold.val_end.date()}): RMSLE = {score:.5f}")
        fold_metrics.append({"fold": fold.fold_id, "rmsle": score})
        fold_test_preds.append(test_pred)

        oof_part = val_df[["id", "date", "store_nbr", "family"]].copy()
        oof_part["fold_id"] = fold.fold_id
        oof_part["horizon"] = (oof_part["date"] - fold.val_start).dt.days + 1
        oof_part["y_true"] = y_val.astype("float32")
        oof_part["y_pred"] = val_pred.astype("float32")
        oof_frames.append(oof_part)

    # Full-data final fit (sees Aug 1..15!) blended 60/40 with 4-fold bagged test predictions
    full_mask = get_clean_train_mask(df, TEST_START)
    full_df = df.loc[full_mask]
    w_full = compute_recency_weights(full_df["date"], TEST_START, half_life_days=half_life)
    y_full = full_df["y"].values.astype("float64")
    base_full = full_df["baseline_multi"].values.astype("float64")
    target_full = (y_full - base_full) if is_residual else y_full
    X_full_std = full_df[use_cols]

    n_iter_1 = max(100, int(1.05 * np.median(best_iters_primary)))
    if is_lgb_std:
        full_preds = []
        for sd in seeds:
            p, _ = _fit_predict_lgb(
                X_full_std, target_full, w_full, None, None, X_test_std,
                use_cats, lgb_params, n_iter_1, seed=sd + 999,
            )
            full_preds.append(p)
        full_test_pred = np.mean(full_preds, axis=0)
    elif is_cb_std:
        X_full_cb = _prep_catboost_frame(full_df, use_cols, use_cats)
        full_preds = []
        for sd in seeds:
            p, _ = _fit_predict_cb(
                X_full_cb, target_full, w_full, None, None, X_test_cb,
                use_cats, n_iter_1, seed=sd + 999, use_gpu=use_gpu,
                depth=cb_depth, learning_rate=cb_lr, l2_leaf_reg=cb_l2, loss_function=cb_loss,
            )
            full_preds.append(p)
        full_test_pred = np.mean(full_preds, axis=0)
    elif is_residual:
        p_lgb, _ = _fit_predict_lgb(
            X_full_std, target_full, w_full, None, None, X_test_std,
            use_cats, lgb_params, n_iter_1, seed=999,
        )
        full_lgb = base_test + p_lgb
        if best_iters_secondary:
            n_iter_2 = max(100, int(1.05 * np.median(best_iters_secondary)))
            X_full_cb = _prep_catboost_frame(full_df, use_cols, use_cats)
            p_cb, _ = _fit_predict_cb(
                X_full_cb, target_full, w_full, None, None, X_test_cb,
                use_cats, n_iter_2, seed=1999, use_gpu=use_gpu,
                depth=cb_depth, learning_rate=cb_lr, l2_leaf_reg=cb_l2,
            )
            full_test_pred = res_lgb_w * full_lgb + (1.0 - res_lgb_w) * (base_test + p_cb)
        else:
            full_test_pred = full_lgb
    elif is_xgb_std:
        full_preds = []
        for sd in seeds:
            p, _ = _fit_predict_xgb(
                X_full_std, target_full, w_full, None, None, X_test_std,
                n_iter_1, seed=sd + 999, use_gpu=use_gpu, xgb_overrides=xgb_p,
            )
            full_preds.append(p)
        full_test_pred = np.mean(full_preds, axis=0)
    else:
        raise ValueError(branch)

    bag_test_pred = np.mean(fold_test_preds, axis=0)
    final_test_log1p = np.clip(full_blend * np.clip(full_test_pred, 0.0, None) + (1.0 - full_blend) * bag_test_pred, 0.0, None)

    oof_df = pd.concat(oof_frames, ignore_index=True)
    overall_oof = rmsle_log1p(oof_df["y_true"].values, oof_df["y_pred"].values)
    print(f"==> [{branch}] Overall {n_folds}-Fold OOF RMSLE = {overall_oof:.5f}")

    sub_df = pd.DataFrame({
        "id": test_df["id"].astype(int),
        "sales": np.expm1(final_test_log1p),
    }).sort_values("id").reset_index(drop=True)

    metrics = {
        "branch": branch,
        "oof_rmsle": overall_oof,
        "folds": fold_metrics,
        "median_best_iter": n_iter_1,
        "use_gpu": use_gpu,
    }
    return oof_df, sub_df, metrics


def _run_direct_horizon_branch(
    tables: dict[str, pd.DataFrame],
    n_folds: int,
    fast: bool,
    cfg: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Direct 4-bucket horizon LightGBM (fixes lag_16 bottleneck on days 1..11)."""
    cfg = cfg or {}
    folds = get_rolling_folds(n_folds=n_folds)
    half_life = float(cfg.get("half_life_days", 240.0))
    full_blend = float(cfg.get("full_bag_blend", 0.60))
    is_res = bool(cfg.get("is_residual", False))
    res_col = str(cfg.get("residual_col", "ewm_hl7"))
    buckets = [tuple(b) for b in cfg.get("horizon_buckets", HORIZON_BUCKETS)]
    lgb_params = dict(cfg.get("params", {
        "learning_rate": 0.04,
        "num_leaves": 95,
        "min_child_samples": 40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
    }))
    if fast:
        lgb_params["learning_rate"] = max(float(lgb_params.get("learning_rate", 0.04)), 0.08)
    n_est = 200 if fast else int(cfg.get("n_estimators", 2500))

    oof_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    bucket_scores: dict[str, float] = {}

    keep_from = str(cfg.get("keep_from", "2016-01-01"))
    history_start = str(cfg.get("history_start", "2015-01-01"))
    for h_lo, h_hi, min_lag in buckets:
        print(f"  [lgb_direct_horizon] Building bucket h={h_lo}..{h_hi} (min_lag={min_lag}, residual={is_res}, keep_from={keep_from})...")
        df_b, feat_cols, cat_cols = build_feature_table(tables, min_lag=min_lag, history_start=history_start, keep_from=keep_from)
        test_mask = (df_b["is_test"] == 1).values
        test_b = df_b.loc[test_mask].copy()
        test_b["horizon"] = (test_b["date"] - TEST_START).dt.days + 1
        test_b = test_b[(test_b["horizon"] >= h_lo) & (test_b["horizon"] <= h_hi)].reset_index(drop=True)
        X_test_b = test_b[feat_cols]
        base_test = np.nan_to_num(test_b[res_col].values.astype("float64"), nan=0.0) if is_res else 0.0

        fold_test_preds: list[np.ndarray] = []
        best_iters: list[int] = []
        bucket_oof_list: list[pd.DataFrame] = []

        for fold in folds:
            tr_mask = get_clean_train_mask(df_b, fold.val_start)
            val_mask = ((df_b["date"] >= fold.val_start) & (df_b["date"] <= fold.val_end) & (df_b["is_test"] == 0)).values
            val_df = df_b.loc[val_mask].copy()
            val_df["horizon"] = (val_df["date"] - fold.val_start).dt.days + 1
            val_df = val_df[(val_df["horizon"] >= h_lo) & (val_df["horizon"] <= h_hi)]

            tr_df = df_b.loc[tr_mask]
            w_tr = compute_recency_weights(tr_df["date"], fold.val_start, half_life_days=half_life)
            y_tr = tr_df["y"].values.astype("float64")
            y_val = val_df["y"].values.astype("float64")
            b_tr = np.nan_to_num(tr_df[res_col].values.astype("float64"), nan=0.0) if is_res else 0.0
            b_val = np.nan_to_num(val_df[res_col].values.astype("float64"), nan=0.0) if is_res else 0.0

            p_all, b_it = _fit_predict_lgb(
                tr_df[feat_cols], (y_tr - b_tr) if is_res else y_tr, w_tr,
                val_df[feat_cols], (y_val - b_val) if is_res else y_val,
                pd.concat([val_df[feat_cols], X_test_b], axis=0),
                cat_cols, lgb_params, n_est, seed=42 + fold.fold_id * 10 + h_lo,
            )
            best_iters.append(b_it)
            val_p = np.clip((b_val + p_all[: len(val_df)]) if is_res else p_all[: len(val_df)], 0.0, None)
            test_p = np.clip((base_test + p_all[len(val_df) :]) if is_res else p_all[len(val_df) :], 0.0, None)
            fold_test_preds.append(test_p)

            part = val_df[["id", "date", "store_nbr", "family", "horizon"]].copy()
            part["fold_id"] = fold.fold_id
            part["y_true"] = y_val.astype("float32")
            part["y_pred"] = val_p.astype("float32")
            bucket_oof_list.append(part)

        bucket_oof = pd.concat(bucket_oof_list, ignore_index=True)
        b_score = rmsle_log1p(bucket_oof["y_true"].values, bucket_oof["y_pred"].values)
        bucket_scores[f"h{h_lo}_{h_hi}"] = b_score
        print(f"    Bucket h={h_lo}..{h_hi} OOF RMSLE = {b_score:.5f}")
        oof_parts.append(bucket_oof)

        # Full-data final fit for this horizon bucket
        full_mask = get_clean_train_mask(df_b, TEST_START)
        full_df = df_b.loc[full_mask]
        w_full = compute_recency_weights(full_df["date"], TEST_START, half_life_days=half_life)
        y_full = full_df["y"].values.astype("float64")
        b_full = np.nan_to_num(full_df[res_col].values.astype("float64"), nan=0.0) if is_res else 0.0
        n_iter_full = max(100, int(1.05 * np.median(best_iters)))
        full_raw, _ = _fit_predict_lgb(
            full_df[feat_cols], (y_full - b_full) if is_res else y_full, w_full,
            None, None, X_test_b, cat_cols, lgb_params, n_iter_full, seed=999 + h_lo,
        )
        full_p = (base_test + full_raw) if is_res else full_raw
        final_p = np.clip(full_blend * np.clip(full_p, 0.0, None) + (1.0 - full_blend) * np.mean(fold_test_preds, axis=0), 0.0, None)
        test_parts.append(pd.DataFrame({"id": test_b["id"].astype(int), "sales": np.expm1(final_p)}))

    oof_df = pd.concat(oof_parts, ignore_index=True).sort_values(["fold_id", "date", "store_nbr", "family"]).reset_index(drop=True)
    sub_df = pd.concat(test_parts, ignore_index=True).sort_values("id").reset_index(drop=True)
    overall_oof = rmsle_log1p(oof_df["y_true"].values, oof_df["y_pred"].values)
    print(f"==> [lgb_direct_horizon] Overall {n_folds}-Fold OOF RMSLE = {overall_oof:.5f}")

    metrics = {
        "branch": "lgb_direct_horizon",
        "oof_rmsle": overall_oof,
        "bucket_scores": bucket_scores,
    }
    return oof_df, sub_df, metrics


def _run_cb_direct_horizon_branch(
    tables: dict[str, pd.DataFrame],
    n_folds: int,
    fast: bool,
    use_gpu: bool,
    cfg: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Direct 4-bucket or exact-16 horizon CatBoost (supports optional residual target!)."""
    cfg = cfg or {}
    folds = get_rolling_folds(n_folds=n_folds)
    half_life = float(cfg.get("half_life_days", 240.0))
    full_blend = float(cfg.get("full_bag_blend", 0.60))
    is_res = bool(cfg.get("is_residual", False))
    res_col = str(cfg.get("residual_col", "baseline_wow_ewm4"))
    buckets = [tuple(b) for b in cfg.get("horizon_buckets", HORIZON_BUCKETS)]
    cb_p = cfg.get("params", {})
    cb_depth = int(cb_p.get("depth", 7))
    cb_lr = float(cb_p.get("learning_rate", 0.05))
    cb_l2 = float(cb_p.get("l2_leaf_reg", 6.0))
    cb_loss = str(cb_p.get("loss_function", "RMSE"))
    max_ctr = cb_p.get("max_ctr_complexity", 2)
    iterations = 250 if fast else int(cfg.get("iterations", 2200))

    oof_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    bucket_scores: dict[str, float] = {}

    keep_from = str(cfg.get("keep_from", "2016-01-01"))
    history_start = str(cfg.get("history_start", "2015-01-01"))
    for h_lo, h_hi, min_lag in buckets:
        print(f"  [cb_direct_horizon] Building bucket h={h_lo}..{h_hi} (min_lag={min_lag}, residual={is_res}, loss={cb_loss}, keep_from={keep_from})...")
        df_b, feat_cols, cat_cols = build_feature_table(tables, min_lag=min_lag, history_start=history_start, keep_from=keep_from)
        test_mask = (df_b["is_test"] == 1).values
        test_b = df_b.loc[test_mask].copy()
        test_b["horizon"] = (test_b["date"] - TEST_START).dt.days + 1
        test_b = test_b[(test_b["horizon"] >= h_lo) & (test_b["horizon"] <= h_hi)].reset_index(drop=True)
        X_test_cb = _prep_catboost_frame(test_b, feat_cols, cat_cols)
        base_test = np.nan_to_num(test_b[res_col].values.astype("float64"), nan=0.0) if is_res else 0.0

        fold_test_preds: list[np.ndarray] = []
        best_iters: list[int] = []
        bucket_oof_list: list[pd.DataFrame] = []

        for fold in folds:
            tr_mask = get_clean_train_mask(df_b, fold.val_start)
            val_mask = ((df_b["date"] >= fold.val_start) & (df_b["date"] <= fold.val_end) & (df_b["is_test"] == 0)).values
            val_df = df_b.loc[val_mask].copy()
            val_df["horizon"] = (val_df["date"] - fold.val_start).dt.days + 1
            val_df = val_df[(val_df["horizon"] >= h_lo) & (val_df["horizon"] <= h_hi)]

            tr_df = df_b.loc[tr_mask]
            w_tr = compute_recency_weights(tr_df["date"], fold.val_start, half_life_days=half_life)
            y_tr = tr_df["y"].values.astype("float64")
            y_val = val_df["y"].values.astype("float64")
            b_tr = np.nan_to_num(tr_df[res_col].values.astype("float64"), nan=0.0) if is_res else 0.0
            b_val = np.nan_to_num(val_df[res_col].values.astype("float64"), nan=0.0) if is_res else 0.0

            X_tr_cb = _prep_catboost_frame(tr_df, feat_cols, cat_cols)
            X_val_cb = _prep_catboost_frame(val_df, feat_cols, cat_cols)
            p_all, b_it = _fit_predict_cb(
                X_tr_cb, (y_tr - b_tr) if is_res else y_tr, w_tr,
                X_val_cb, (y_val - b_val) if is_res else y_val,
                pd.concat([X_val_cb, X_test_cb], axis=0),
                cat_cols, iterations, seed=42 + fold.fold_id * 10 + h_lo,
                use_gpu=use_gpu, depth=cb_depth, learning_rate=cb_lr,
                l2_leaf_reg=cb_l2, max_ctr_complexity=max_ctr, loss_function=cb_loss,
            )
            best_iters.append(b_it)
            val_p = np.clip((b_val + p_all[: len(val_df)]) if is_res else p_all[: len(val_df)], 0.0, None)
            test_p = np.clip((base_test + p_all[len(val_df) :]) if is_res else p_all[len(val_df) :], 0.0, None)
            fold_test_preds.append(test_p)

            part = val_df[["id", "date", "store_nbr", "family", "horizon"]].copy()
            part["fold_id"] = fold.fold_id
            part["y_true"] = y_val.astype("float32")
            part["y_pred"] = val_p.astype("float32")
            bucket_oof_list.append(part)

        bucket_oof = pd.concat(bucket_oof_list, ignore_index=True)
        b_score = rmsle_log1p(bucket_oof["y_true"].values, bucket_oof["y_pred"].values)
        bucket_scores[f"h{h_lo}_{h_hi}"] = b_score
        print(f"    Bucket h={h_lo}..{h_hi} OOF RMSLE = {b_score:.5f} (median_iter={int(np.median(best_iters))})")
        oof_parts.append(bucket_oof)

        full_mask = get_clean_train_mask(df_b, TEST_START)
        full_df = df_b.loc[full_mask]
        w_full = compute_recency_weights(full_df["date"], TEST_START, half_life_days=half_life)
        y_full = full_df["y"].values.astype("float64")
        b_full = np.nan_to_num(full_df[res_col].values.astype("float64"), nan=0.0) if is_res else 0.0
        n_iter_full = max(100, int(1.05 * np.median(best_iters)))
        X_full_cb = _prep_catboost_frame(full_df, feat_cols, cat_cols)
        full_raw, _ = _fit_predict_cb(
            X_full_cb, (y_full - b_full) if is_res else y_full, w_full,
            None, None, X_test_cb, cat_cols, n_iter_full, seed=999 + h_lo,
            use_gpu=use_gpu, depth=cb_depth, learning_rate=cb_lr,
            l2_leaf_reg=cb_l2, max_ctr_complexity=max_ctr,
        )
        full_p = (base_test + full_raw) if is_res else full_raw
        final_p = np.clip(full_blend * np.clip(full_p, 0.0, None) + (1.0 - full_blend) * np.mean(fold_test_preds, axis=0), 0.0, None)
        test_parts.append(pd.DataFrame({"id": test_b["id"].astype(int), "sales": np.expm1(final_p)}))

    oof_df = pd.concat(oof_parts, ignore_index=True).sort_values(["fold_id", "date", "store_nbr", "family"]).reset_index(drop=True)
    sub_df = pd.concat(test_parts, ignore_index=True).sort_values("id").reset_index(drop=True)
    overall_oof = rmsle_log1p(oof_df["y_true"].values, oof_df["y_pred"].values)
    print(f"==> [cb_direct_horizon] Overall {n_folds}-Fold OOF RMSLE = {overall_oof:.5f}")

    metrics = {
        "branch": "cb_direct_horizon",
        "oof_rmsle": overall_oof,
        "bucket_scores": bucket_scores,
        "use_gpu": use_gpu,
    }
    return oof_df, sub_df, metrics


def _run_xgb_direct_horizon_branch(
    tables: dict[str, pd.DataFrame],
    n_folds: int,
    fast: bool,
    use_gpu: bool,
    cfg: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Direct 4-bucket horizon XGBoost CUDA (fast depth-wise tree diversity!)."""
    cfg = cfg or {}
    folds = get_rolling_folds(n_folds=n_folds)
    half_life = float(cfg.get("half_life_days", 240.0))
    full_blend = float(cfg.get("full_bag_blend", 0.60))
    is_res = bool(cfg.get("is_residual", False))
    res_col = str(cfg.get("residual_col", "baseline_wow_ewm4"))
    buckets = [tuple(b) for b in cfg.get("horizon_buckets", HORIZON_BUCKETS)]
    xgb_p = dict(cfg.get("params", {}))
    n_est = 200 if fast else int(cfg.get("n_estimators", 2500))

    oof_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    bucket_scores: dict[str, float] = {}

    keep_from = str(cfg.get("keep_from", "2016-01-01"))
    history_start = str(cfg.get("history_start", "2015-01-01"))
    for h_lo, h_hi, min_lag in buckets:
        print(f"  [xgb_direct_horizon] Building bucket h={h_lo}..{h_hi} (min_lag={min_lag}, residual={is_res}, keep_from={keep_from})...")
        df_b, feat_cols, _ = build_feature_table(tables, min_lag=min_lag, history_start=history_start, keep_from=keep_from)
        test_mask = (df_b["is_test"] == 1).values
        test_b = df_b.loc[test_mask].copy()
        test_b["horizon"] = (test_b["date"] - TEST_START).dt.days + 1
        test_b = test_b[(test_b["horizon"] >= h_lo) & (test_b["horizon"] <= h_hi)].reset_index(drop=True)
        X_test_b = test_b[feat_cols]
        base_test = np.nan_to_num(test_b[res_col].values.astype("float64"), nan=0.0) if is_res else 0.0

        fold_test_preds: list[np.ndarray] = []
        best_iters: list[int] = []
        bucket_oof_list: list[pd.DataFrame] = []

        for fold in folds:
            tr_mask = get_clean_train_mask(df_b, fold.val_start)
            val_mask = ((df_b["date"] >= fold.val_start) & (df_b["date"] <= fold.val_end) & (df_b["is_test"] == 0)).values
            val_df = df_b.loc[val_mask].copy()
            val_df["horizon"] = (val_df["date"] - fold.val_start).dt.days + 1
            val_df = val_df[(val_df["horizon"] >= h_lo) & (val_df["horizon"] <= h_hi)]

            tr_df = df_b.loc[tr_mask]
            w_tr = compute_recency_weights(tr_df["date"], fold.val_start, half_life_days=half_life)
            y_tr = tr_df["y"].values.astype("float64")
            y_val = val_df["y"].values.astype("float64")
            b_tr = np.nan_to_num(tr_df[res_col].values.astype("float64"), nan=0.0) if is_res else 0.0
            b_val = np.nan_to_num(val_df[res_col].values.astype("float64"), nan=0.0) if is_res else 0.0

            p_all, b_it = _fit_predict_xgb(
                tr_df[feat_cols], (y_tr - b_tr) if is_res else y_tr, w_tr,
                val_df[feat_cols], (y_val - b_val) if is_res else y_val,
                pd.concat([val_df[feat_cols], X_test_b], axis=0),
                n_est, seed=42 + fold.fold_id * 10 + h_lo, use_gpu=use_gpu, xgb_overrides=xgb_p,
            )
            best_iters.append(b_it)
            val_p = np.clip((b_val + p_all[: len(val_df)]) if is_res else p_all[: len(val_df)], 0.0, None)
            test_p = np.clip((base_test + p_all[len(val_df) :]) if is_res else p_all[len(val_df) :], 0.0, None)
            fold_test_preds.append(test_p)

            part = val_df[["id", "date", "store_nbr", "family", "horizon"]].copy()
            part["fold_id"] = fold.fold_id
            part["y_true"] = y_val.astype("float32")
            part["y_pred"] = val_p.astype("float32")
            bucket_oof_list.append(part)

        bucket_oof = pd.concat(bucket_oof_list, ignore_index=True)
        b_score = rmsle_log1p(bucket_oof["y_true"].values, bucket_oof["y_pred"].values)
        bucket_scores[f"h{h_lo}_{h_hi}"] = b_score
        print(f"    Bucket h={h_lo}..{h_hi} OOF RMSLE = {b_score:.5f} (median_iter={int(np.median(best_iters))})")
        oof_parts.append(bucket_oof)

        full_mask = get_clean_train_mask(df_b, TEST_START)
        full_df = df_b.loc[full_mask]
        w_full = compute_recency_weights(full_df["date"], TEST_START, half_life_days=half_life)
        y_full = full_df["y"].values.astype("float64")
        b_full = np.nan_to_num(full_df[res_col].values.astype("float64"), nan=0.0) if is_res else 0.0
        n_iter_full = max(100, int(1.05 * np.median(best_iters)))
        full_raw, _ = _fit_predict_xgb(
            full_df[feat_cols], (y_full - b_full) if is_res else y_full, w_full,
            None, None, X_test_b, n_iter_full, seed=999 + h_lo, use_gpu=use_gpu, xgb_overrides=xgb_p,
        )
        full_p = (base_test + full_raw) if is_res else full_raw
        final_p = np.clip(full_blend * np.clip(full_p, 0.0, None) + (1.0 - full_blend) * np.mean(fold_test_preds, axis=0), 0.0, None)
        test_parts.append(pd.DataFrame({"id": test_b["id"].astype(int), "sales": np.expm1(final_p)}))

    oof_df = pd.concat(oof_parts, ignore_index=True).sort_values(["fold_id", "date", "store_nbr", "family"]).reset_index(drop=True)
    sub_df = pd.concat(test_parts, ignore_index=True).sort_values("id").reset_index(drop=True)
    overall_oof = rmsle_log1p(oof_df["y_true"].values, oof_df["y_pred"].values)
    print(f"==> [xgb_direct_horizon] Overall {n_folds}-Fold OOF RMSLE = {overall_oof:.5f}")

    metrics = {
        "branch": "xgb_direct_horizon",
        "oof_rmsle": overall_oof,
        "bucket_scores": bucket_scores,
        "use_gpu": use_gpu,
    }
    return oof_df, sub_df, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train hybrid_v2 Non-DL branches.")
    parser.add_argument("--branch", type=str, default="all", help=f"Branch name or 'all': {ALL_BRANCHES}")
    parser.add_argument("--config", type=str, default="", help="Optional custom JSON config file (runs its branch)")
    parser.add_argument("--data-dir", type=str, default="data/raw", help="Path to raw CSV directory")
    parser.add_argument("--out-dir", type=str, default="hybrid_v2/outputs", help="Output directory")
    parser.add_argument("--folds", type=int, default=4, help="Number of rolling 16-day folds")
    parser.add_argument("--fast", action="store_true", help="Fast smoke mode (fewer trees)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_gpu = _detect_cuda()
    print(f"[hybrid_v2] CUDA GPU available: {use_gpu} | data_dir={args.data_dir} | out_dir={out_dir}")

    if args.config:
        custom_cfg = load_branch_config("", config_override=args.config)
        branches = [str(custom_cfg["branch"])]
    else:
        custom_cfg = None
        branches = list(ALL_BRANCHES) if args.branch == "all" else [b.strip() for b in args.branch.split(",")]
    tables = load_raw_tables(args.data_dir)

    def _is_direct_horizon_branch(b: str, cfg_obj: dict[str, Any]) -> bool:
        if b.startswith("dl_"):
            return False
        return ("horizon_buckets" in cfg_obj) or ("direct_horizon" in b) or ("exact16" in b)

    branch_cfgs = {
        b: (custom_cfg if custom_cfg is not None else load_branch_config(b))
        for b in branches
    }
    std_cache: dict[tuple[str, str], tuple[pd.DataFrame, list[str], list[str]]] = {}

    summary: list[dict[str, Any]] = []
    for branch in branches:
        t0 = time.time()
        cfg = branch_cfgs[branch]
        print(f"\n================ Running branch: {branch} (config: {cfg.get('description', branch)}) ================")
        if _is_direct_horizon_branch(branch, cfg) and branch.startswith("lgb_"):
            oof_df, sub_df, metrics = _run_direct_horizon_branch(tables, n_folds=args.folds, fast=args.fast, cfg=cfg)
            metrics["branch"] = branch
        elif _is_direct_horizon_branch(branch, cfg) and branch.startswith("cb_"):
            oof_df, sub_df, metrics = _run_cb_direct_horizon_branch(
                tables, n_folds=args.folds, fast=args.fast, use_gpu=use_gpu, cfg=cfg,
            )
            metrics["branch"] = branch
        elif _is_direct_horizon_branch(branch, cfg) and branch.startswith("xgb_"):
            oof_df, sub_df, metrics = _run_xgb_direct_horizon_branch(
                tables, n_folds=args.folds, fast=args.fast, use_gpu=use_gpu, cfg=cfg,
            )
            metrics["branch"] = branch
        elif branch.startswith("hurdle_"):
            from .train_hurdle import run_hurdle_branch

            oof_df, sub_df, metrics = run_hurdle_branch(
                tables, n_folds=args.folds, fast=args.fast, use_gpu=use_gpu, cfg=cfg,
            )
            metrics["branch"] = branch
        elif branch.startswith("dl_wavenet"):
            from .train_dl_wavenet import run_dl_wavenet

            oof_df, sub_df, metrics = run_dl_wavenet(tables, n_folds=args.folds, fast=args.fast, cfg=cfg)
            metrics["branch"] = branch
        elif branch.startswith(("dl_plr", "dl_dcn")):
            from .train_dl_neural_v5 import run_dl_neural_v5

            oof_df, sub_df, metrics = run_dl_neural_v5(tables, n_folds=args.folds, fast=args.fast, cfg=cfg)
            metrics["branch"] = branch
        elif branch.startswith("dl_tabular"):
            from .train_dl_tabular import run_dl_tabular

            oof_df, sub_df, metrics = run_dl_tabular(tables, n_folds=args.folds, fast=args.fast, cfg=cfg)
            metrics["branch"] = branch
        elif branch == "dl_cross_store_v2":
            from .train_dl_spatial_v2 import run_dl_cross_store_v2

            oof_df, sub_df, metrics = run_dl_cross_store_v2(
                tables, n_folds=args.folds, fast=args.fast, cfg=cfg,
            )
        else:
            h_start = str(cfg.get("history_start", "2015-01-01"))
            k_from = str(cfg.get("keep_from", "2016-01-01"))
            cache_key = (h_start, k_from)
            if cache_key not in std_cache:
                tf = time.time()
                print(f"[hybrid_v2] Building global min_lag=16 feature table (history={h_start}, keep={k_from})...")
                std_cache[cache_key] = build_feature_table(tables, min_lag=16, history_start=h_start, keep_from=k_from)
                df_tmp, fc_tmp, _ = std_cache[cache_key]
                print(f"[hybrid_v2] Feature table ready: {df_tmp.shape} ({len(fc_tmp)} features) in {time.time() - tf:.1f}s")
            df_std, feat_cols, cat_cols = std_cache[cache_key]
            oof_df, sub_df, metrics = _run_standard_branch(
                branch, df_std, feat_cols, cat_cols, n_folds=args.folds, fast=args.fast, use_gpu=use_gpu, cfg=cfg,
            )

        metrics["elapsed_sec"] = round(time.time() - t0, 1)
        oof_path = out_dir / f"oof_{branch}.csv"
        sub_path = out_dir / f"sub_{branch}.csv"
        met_path = out_dir / f"metrics_{branch}.json"

        oof_df.to_csv(oof_path, index=False)
        sub_df.to_csv(sub_path, index=False)
        met_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"Saved: {oof_path}, {sub_path} ({metrics['elapsed_sec']}s)")
        summary.append(metrics)

    print("\n================ Summary ================")
    for m in summary:
        print(f"  {m['branch']:22s} | OOF RMSLE = {m['oof_rmsle']:.5f} | {m['elapsed_sec']}s")


if __name__ == "__main__":
    main()
