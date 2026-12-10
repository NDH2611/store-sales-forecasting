"""2-Stage Zero-Inflated / Hurdle Model (P(sales > 0) * E[log1p(sales) | sales > 0]).

Directly targets the ~69.8% of total RMSLE MSE coming from zero / intermittent
sales (sales <= 20) by decoupling:
  - Stage 1 (Binary Classifier, LogLoss): P(y > 0)
  - Stage 2 (Positive-Only Regressor, RMSE on y > 0): E[y | y > 0]
  - Combined MSE-optimal forecast: y_hat = P(y > 0) * E[y | y > 0]

Uses LightGBM + CatBoost GPU ensemble for both stages on 132 v4 features
(including Croston intermittent-demand indicators), with strictly causal
4-fold rolling OOF + full-data blend.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd

from .features import (
    TEST_START,
    build_feature_table,
    compute_recency_weights,
    get_clean_train_mask,
    get_rolling_folds,
    rmsle_log1p,
)
from .train_nondl import HIGH_CARD_CATS, _fit_predict_cb, _fit_predict_lgb, _prep_catboost_frame


def _fit_predict_lgb_binary(
    X_tr: pd.DataFrame,
    y_bin_tr: np.ndarray,
    w_tr: np.ndarray,
    X_val: pd.DataFrame | None,
    y_bin_val: np.ndarray | None,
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
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": params.get("learning_rate", 0.04),
        "num_leaves": params.get("num_leaves", 63),
        "min_child_samples": params.get("min_child_samples", 40),
        "subsample": params.get("subsample", 0.8),
        "subsample_freq": 1,
        "colsample_bytree": params.get("colsample_bytree", 0.75),
        "reg_alpha": params.get("reg_alpha", 1.0),
        "reg_lambda": params.get("reg_lambda", 5.0),
        "max_cat_threshold": 32,
        "cat_smooth": 20.0,
        "seed": seed,
        "feature_fraction_seed": seed,
        "bagging_seed": seed,
        "num_threads": int(os.environ.get("HYBRID_N_JOBS", max(1, (os.cpu_count() or 4)))),
        "verbosity": -1,
    }
    dtrain = lgb.Dataset(X_tr, label=y_bin_tr, weight=w_tr, categorical_feature=cat_in, free_raw_data=False)
    valid_sets = []
    callbacks = []
    if X_val is not None and y_bin_val is not None:
        dval = lgb.Dataset(X_val, label=y_bin_val, categorical_feature=cat_in, reference=dtrain, free_raw_data=False)
        valid_sets = [dval]
        callbacks = [lgb.early_stopping(stopping_rounds=80, verbose=False)]

    booster = lgb.train(
        lgb_params,
        dtrain,
        num_boost_round=n_estimators,
        valid_sets=valid_sets if valid_sets else None,
        callbacks=callbacks if callbacks else None,
    )
    best_iter = int(booster.best_iteration) if booster.best_iteration and booster.best_iteration > 0 else n_estimators
    probs = np.clip(booster.predict(X_pred, num_iteration=best_iter).astype("float64"), 0.0, 1.0)
    return probs, max(best_iter, 50)


def _fit_predict_cb_binary(
    X_tr: pd.DataFrame,
    y_bin_tr: np.ndarray,
    w_tr: np.ndarray,
    X_val: pd.DataFrame | None,
    y_bin_val: np.ndarray | None,
    X_pred: pd.DataFrame,
    cat_cols: list[str],
    iterations: int,
    seed: int,
    use_gpu: bool,
    depth: int = 6,
    learning_rate: float = 0.05,
    l2_leaf_reg: float = 6.0,
) -> tuple[np.ndarray, int]:
    from catboost import CatBoostClassifier, Pool

    cat_in = [c for c in cat_cols if c in X_tr.columns]
    tr_pool = Pool(X_tr, label=y_bin_tr, weight=w_tr, cat_features=cat_in)
    pred_pool = Pool(X_pred, cat_features=cat_in)

    cb_params: dict[str, Any] = {
        "iterations": iterations,
        "learning_rate": learning_rate,
        "depth": depth,
        "l2_leaf_reg": l2_leaf_reg,
        "loss_function": "Logloss",
        "eval_metric": "Logloss",
        "random_seed": seed,
        "verbose": 0,
        "task_type": "GPU" if use_gpu else "CPU",
    }
    if not use_gpu:
        cb_params["thread_count"] = int(os.environ.get("HYBRID_N_JOBS", max(1, (os.cpu_count() or 4))))

    model = CatBoostClassifier(**cb_params)
    if X_val is not None and y_bin_val is not None:
        val_pool = Pool(X_val, label=y_bin_val, cat_features=cat_in)
        model.fit(tr_pool, eval_set=val_pool, early_stopping_rounds=100, use_best_model=True)
        best_iter = int(model.get_best_iteration() or iterations)
    else:
        model.fit(tr_pool)
        best_iter = iterations

    probs = np.clip(model.predict_proba(pred_pool)[:, 1].astype("float64"), 0.0, 1.0)
    return probs, max(best_iter, 50)


def run_hurdle_branch(
    tables: dict[str, pd.DataFrame],
    n_folds: int,
    fast: bool,
    use_gpu: bool,
    cfg: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Train 2-stage Zero-Inflated Hurdle model (LGBM + CatBoost) on min_lag=16."""
    cfg = cfg or {}
    folds = get_rolling_folds(n_folds=n_folds)
    min_lag = int(cfg.get("min_lag", 16))
    history_start = str(cfg.get("history_start", "2015-01-01"))
    keep_from = str(cfg.get("keep_from", "2016-01-01"))
    half_life = float(cfg.get("half_life_days", 240.0))
    full_blend = float(cfg.get("full_bag_blend", 0.85))
    cb_weight = float(cfg.get("cb_weight", 0.50))

    clf_lgb_p = dict(cfg.get("clf_lgb_params", {"learning_rate": 0.04, "num_leaves": 63, "min_child_samples": 40}))
    reg_lgb_p = dict(cfg.get("reg_lgb_params", {"learning_rate": 0.035, "num_leaves": 95, "min_child_samples": 40}))
    cb_p = dict(cfg.get("cb_params", {"depth": 7, "learning_rate": 0.045, "l2_leaf_reg": 6.0}))
    if fast:
        clf_lgb_p["learning_rate"] = 0.10
        reg_lgb_p["learning_rate"] = 0.10

    n_clf_lgb = 120 if fast else int(cfg.get("clf_n_estimators", 1800))
    n_reg_lgb = 150 if fast else int(cfg.get("reg_n_estimators", 2500))
    n_clf_cb = 150 if fast else int(cfg.get("clf_cb_iterations", 1800))
    n_reg_cb = 180 if fast else int(cfg.get("reg_cb_iterations", 2600))

    print(f"  [hurdle_v4] Building feature table (min_lag={min_lag}, keep_from={keep_from})...")
    df, feat_cols, cat_cols = build_feature_table(tables, min_lag=min_lag, history_start=history_start, keep_from=keep_from)
    test_mask = (df["is_test"] == 1).values
    test_df = df.loc[test_mask].copy().reset_index(drop=True)
    X_test_std = test_df[feat_cols]

    has_cb = True
    try:
        import catboost  # noqa: F401
    except ImportError:
        has_cb = False
        print("  [hurdle_v4] CatBoost not installed; running LightGBM-only Hurdle.")

    X_test_cb = _prep_catboost_frame(test_df, feat_cols, cat_cols) if has_cb else None

    oof_frames: list[pd.DataFrame] = []
    fold_test_preds: list[np.ndarray] = []
    fold_metrics: list[dict[str, Any]] = []
    it_clf_lgb, it_reg_lgb, it_clf_cb, it_reg_cb = [], [], [], []

    for fold in folds:
        tr_mask = get_clean_train_mask(df, fold.val_start)
        val_mask = ((df["date"] >= fold.val_start) & (df["date"] <= fold.val_end) & (df["is_test"] == 0)).values

        tr_df = df.loc[tr_mask]
        val_df = df.loc[val_mask]
        w_tr = compute_recency_weights(tr_df["date"], fold.val_start, half_life_days=half_life)
        y_tr = tr_df["y"].values.astype("float64")
        y_val = val_df["y"].values.astype("float64")
        y_bin_tr = (y_tr > 0.0).astype("float64")
        y_bin_val = (y_val > 0.0).astype("float64")

        pos_tr = y_tr > 0.0
        pos_val = y_val > 0.0

        X_tr_std = tr_df[feat_cols]
        X_val_std = val_df[feat_cols]
        X_vt_std = pd.concat([X_val_std, X_test_std], axis=0)

        # Stage 1: LGBM binary classifier P(y > 0)
        p_lgb_all, b_cl = _fit_predict_lgb_binary(
            X_tr_std, y_bin_tr, w_tr, X_val_std, y_bin_val, X_vt_std,
            cat_cols, clf_lgb_p, n_clf_lgb, seed=101 + fold.fold_id,
        )
        it_clf_lgb.append(b_cl)

        # Stage 2: LGBM positive-only regressor E[y | y > 0]
        m_lgb_all, b_rl = _fit_predict_lgb(
            X_tr_std.loc[pos_tr], y_tr[pos_tr], w_tr[pos_tr],
            X_val_std.loc[pos_val], y_val[pos_val], X_vt_std,
            cat_cols, reg_lgb_p, n_reg_lgb, seed=201 + fold.fold_id,
        )
        it_reg_lgb.append(b_rl)
        m_lgb_all = np.clip(m_lgb_all, 0.0, None)

        if has_cb:
            X_tr_cb = _prep_catboost_frame(tr_df, feat_cols, cat_cols)
            X_val_cb = _prep_catboost_frame(val_df, feat_cols, cat_cols)
            X_vt_cb = pd.concat([X_val_cb, X_test_cb], axis=0)

            p_cb_all, b_cc = _fit_predict_cb_binary(
                X_tr_cb, y_bin_tr, w_tr, X_val_cb, y_bin_val, X_vt_cb,
                cat_cols, n_clf_cb, seed=301 + fold.fold_id, use_gpu=use_gpu,
                depth=min(6, int(cb_p.get("depth", 7))),
                learning_rate=float(cb_p.get("learning_rate", 0.05)),
                l2_leaf_reg=float(cb_p.get("l2_leaf_reg", 6.0)),
            )
            it_clf_cb.append(b_cc)

            m_cb_all, b_rc = _fit_predict_cb(
                X_tr_cb.loc[pos_tr], y_tr[pos_tr], w_tr[pos_tr],
                X_val_cb.loc[pos_val], y_val[pos_val], X_vt_cb,
                cat_cols, n_reg_cb, seed=401 + fold.fold_id, use_gpu=use_gpu,
                depth=int(cb_p.get("depth", 7)),
                learning_rate=float(cb_p.get("learning_rate", 0.045)),
                l2_leaf_reg=float(cb_p.get("l2_leaf_reg", 6.0)),
            )
            it_reg_cb.append(b_rc)
            m_cb_all = np.clip(m_cb_all, 0.0, None)

            p_all = (1.0 - cb_weight) * p_lgb_all + cb_weight * p_cb_all
            m_all = (1.0 - cb_weight) * m_lgb_all + cb_weight * m_cb_all
        else:
            p_all = p_lgb_all
            m_all = m_lgb_all

        pred_all = np.clip(p_all * m_all, 0.0, None)
        val_pred = pred_all[: len(val_df)]
        test_pred = pred_all[len(val_df) :]

        score = rmsle_log1p(y_val, val_pred)
        print(f"  [hurdle_v4] Fold {fold.fold_id} ({fold.val_start.date()}..{fold.val_end.date()}): RMSLE = {score:.5f}")
        fold_metrics.append({"fold": fold.fold_id, "rmsle": score})
        fold_test_preds.append(test_pred)

        oof_part = val_df[["id", "date", "store_nbr", "family"]].copy()
        oof_part["fold_id"] = fold.fold_id
        oof_part["horizon"] = (oof_part["date"] - fold.val_start).dt.days + 1
        oof_part["y_true"] = y_val.astype("float32")
        oof_part["y_pred"] = val_pred.astype("float32")
        oof_frames.append(oof_part)

    # Full-data final fit blended with 4-fold bagged test predictions
    full_mask = get_clean_train_mask(df, TEST_START)
    full_df = df.loc[full_mask]
    w_full = compute_recency_weights(full_df["date"], TEST_START, half_life_days=half_life)
    y_full = full_df["y"].values.astype("float64")
    y_bin_full = (y_full > 0.0).astype("float64")
    pos_full = y_full > 0.0
    X_full_std = full_df[feat_cols]

    p_lgb_f, _ = _fit_predict_lgb_binary(
        X_full_std, y_bin_full, w_full, None, None, X_test_std,
        cat_cols, clf_lgb_p, max(60, int(1.05 * np.median(it_clf_lgb))), seed=901,
    )
    m_lgb_f, _ = _fit_predict_lgb(
        X_full_std.loc[pos_full], y_full[pos_full], w_full[pos_full], None, None, X_test_std,
        cat_cols, reg_lgb_p, max(80, int(1.05 * np.median(it_reg_lgb))), seed=902,
    )
    m_lgb_f = np.clip(m_lgb_f, 0.0, None)

    if has_cb:
        X_full_cb = _prep_catboost_frame(full_df, feat_cols, cat_cols)
        p_cb_f, _ = _fit_predict_cb_binary(
            X_full_cb, y_bin_full, w_full, None, None, X_test_cb,
            cat_cols, max(60, int(1.05 * np.median(it_clf_cb))), seed=903, use_gpu=use_gpu,
            depth=min(6, int(cb_p.get("depth", 7))),
            learning_rate=float(cb_p.get("learning_rate", 0.05)),
            l2_leaf_reg=float(cb_p.get("l2_leaf_reg", 6.0)),
        )
        m_cb_f, _ = _fit_predict_cb(
            X_full_cb.loc[pos_full], y_full[pos_full], w_full[pos_full], None, None, X_test_cb,
            cat_cols, max(80, int(1.05 * np.median(it_reg_cb))), seed=904, use_gpu=use_gpu,
            depth=int(cb_p.get("depth", 7)),
            learning_rate=float(cb_p.get("learning_rate", 0.045)),
            l2_leaf_reg=float(cb_p.get("l2_leaf_reg", 6.0)),
        )
        m_cb_f = np.clip(m_cb_f, 0.0, None)
        p_full = (1.0 - cb_weight) * p_lgb_f + cb_weight * p_cb_f
        m_full = (1.0 - cb_weight) * m_lgb_f + cb_weight * m_cb_f
    else:
        p_full, m_full = p_lgb_f, m_lgb_f

    full_test_pred = np.clip(p_full * m_full, 0.0, None)
    bag_test_pred = np.mean(fold_test_preds, axis=0)
    final_test_log1p = np.clip(full_blend * full_test_pred + (1.0 - full_blend) * bag_test_pred, 0.0, None)

    oof_df = pd.concat(oof_frames, ignore_index=True).sort_values(["fold_id", "date", "store_nbr", "family"]).reset_index(drop=True)
    overall_oof = rmsle_log1p(oof_df["y_true"].values, oof_df["y_pred"].values)
    print(f"==> [hurdle_v4] Overall {n_folds}-Fold OOF RMSLE = {overall_oof:.5f}")

    sub_df = pd.DataFrame({
        "id": test_df["id"].astype(int),
        "sales": np.expm1(final_test_log1p),
    }).sort_values("id").reset_index(drop=True)

    metrics = {
        "branch": str(cfg.get("branch", "hurdle_v4")),
        "oof_rmsle": overall_oof,
        "folds": fold_metrics,
        "use_gpu": use_gpu,
        "has_catboost": has_cb,
    }
    return oof_df, sub_df, metrics
