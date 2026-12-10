"""Level-2 Nonlinear Meta-Stacker (Shallow LightGBM + Ridge + Linear Simplex Blend).

Trains strictly out-of-fold (4-fold Leave-One-Fold-Out CV) on all available
``oof_*.csv`` branches in ``hybrid_v2/outputs/`` plus context features
(``horizon``, ``dow``, ``family``, ``store_nbr``, ``log_promo``, cross-model
dispersion ``pred_std / pred_min / pred_max / dl_minus_gbdt``).

Runs locally in ~15-30 seconds!

Usage:
    py -3.11 -u -m hybrid_v2.meta_level2 --out-dir hybrid_v2/outputs --data-dir data/raw
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import TEST_START, rmsle_log1p
from .stack_hybrid import _apply_test_postprocess, _solve_simplex_weights


def _build_meta_features(
    X_pred: np.ndarray,
    branches: list[str],
    meta_df: pd.DataFrame,
    promo_map: dict[tuple[pd.Timestamp, int, str], float],
) -> tuple[pd.DataFrame, list[str]]:
    """Construct compact, high-signal Level-2 meta features."""
    df = pd.DataFrame(index=np.arange(len(meta_df)))
    for i, b in enumerate(branches):
        df[f"p_{b}"] = X_pred[:, i].astype("float32")

    nondl_idx = [i for i, b in enumerate(branches) if not b.startswith("dl_")]
    dl_idx = [i for i, b in enumerate(branches) if b.startswith("dl_")]

    df["p_mean"] = X_pred.mean(axis=1).astype("float32")
    df["p_std"] = X_pred.std(axis=1).astype("float32")
    df["p_min"] = X_pred.min(axis=1).astype("float32")
    df["p_max"] = X_pred.max(axis=1).astype("float32")
    df["p_range"] = (df["p_max"] - df["p_min"]).astype("float32")

    if nondl_idx:
        df["nondl_mean"] = X_pred[:, nondl_idx].mean(axis=1).astype("float32")
        df["nondl_std"] = X_pred[:, nondl_idx].std(axis=1).astype("float32")
    if dl_idx and nondl_idx:
        df["dl_mean"] = X_pred[:, dl_idx].mean(axis=1).astype("float32")
        df["dl_minus_nondl"] = (df["dl_mean"] - df["nondl_mean"]).astype("float32")

    # Direct vs Global lag_16 difference (huge signal on days 1..7!)
    dir_idx = [i for i, b in enumerate(branches) if "direct_horizon" in b]
    glb_idx = [i for i, b in enumerate(branches) if b in {"cb_full", "lgb_full", "xgb_full"}]
    if dir_idx and glb_idx:
        df["direct_minus_global"] = (
            X_pred[:, dir_idx].mean(axis=1) - X_pred[:, glb_idx].mean(axis=1)
        ).astype("float32")

    df["horizon"] = meta_df["horizon"].values.astype("int8")
    df["dow"] = meta_df["date"].dt.dayofweek.values.astype("int8")
    df["day"] = meta_df["date"].dt.day.values.astype("int8")
    df["is_weekend"] = (df["dow"] >= 5).astype("int8")
    df["is_payday"] = ((df["day"] == 15) | meta_df["date"].dt.is_month_end.values).astype("int8")

    # Promotion feature (log1p)
    promos = [
        promo_map.get((d, int(s), str(f)), 0.0)
        for d, s, f in zip(meta_df["date"], meta_df["store_nbr"], meta_df["family"])
    ]
    df["log_promo"] = np.array(promos, dtype="float32")

    df["store_nbr"] = meta_df["store_nbr"].astype("category")
    df["family"] = meta_df["family"].astype("category")
    cat_cols = ["store_nbr", "family"]
    return df, cat_cols


def _fit_level2_lgb(
    X_tr: pd.DataFrame,
    y_res_tr: np.ndarray,
    X_va: pd.DataFrame | None,
    y_res_va: np.ndarray | None,
    X_pred: pd.DataFrame,
    cat_cols: list[str],
    n_rounds: int,
    seed: int,
) -> tuple[np.ndarray, int]:
    """Shallow, heavily regularized LightGBM learning nonlinear residual over linear stack."""
    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.025,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 150,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "reg_alpha": 5.0,
        "reg_lambda": 25.0,
        "max_cat_threshold": 16,
        "cat_smooth": 30.0,
        "seed": seed,
        "num_threads": max(1, os.cpu_count() or 4),
        "verbosity": -1,
    }
    dtr = lgb.Dataset(X_tr, label=y_res_tr, categorical_feature=cat_cols, free_raw_data=False)
    valid_sets, callbacks = None, None
    if X_va is not None and y_res_va is not None:
        dva = lgb.Dataset(X_va, label=y_res_va, categorical_feature=cat_cols, reference=dtr, free_raw_data=False)
        valid_sets = [dva]
        callbacks = [lgb.early_stopping(stopping_rounds=60, verbose=False)]

    booster = lgb.train(params, dtr, num_boost_round=n_rounds, valid_sets=valid_sets, callbacks=callbacks)
    best_it = int(booster.best_iteration) if booster.best_iteration and booster.best_iteration > 0 else n_rounds
    return booster.predict(X_pred, num_iteration=best_it).astype("float64"), best_it


def main() -> None:
    parser = argparse.ArgumentParser(description="Level-2 Nonlinear Meta-Stacker for hybrid_v2.")
    parser.add_argument("--out-dir", type=str, default="hybrid_v2/outputs")
    parser.add_argument("--data-dir", type=str, default="data/raw")
    parser.add_argument("--dl-dir", type=str, default="outputs")
    parser.add_argument("--zero-days", type=int, default=30)
    parser.add_argument("--clean-v3", action="store_true", help="Exclude stale pre-v3 branches when v3/v4 replacements exist")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    oof_files = sorted(out_dir.glob("oof_*.csv"))
    if not oof_files:
        raise FileNotFoundError(f"No oof_*.csv found in {out_dir}")

    all_names = {p.stem.replace("oof_", "", 1) for p in oof_files}
    has_cb_full_v4 = any(n.startswith("cb_full_v4") for n in all_names)

    def _is_clean_v3(name: str) -> bool:
        if any(tok in name for tok in ("_v3", "_v4", "hurdle_")) or name.startswith("dl_"):
            return True
        return (name == "cb_full") and (not has_cb_full_v4)

    branches, oof_dfs, sub_dfs = [], [], []
    for p in oof_files:
        b = p.stem.replace("oof_", "", 1)
        if args.clean_v3 and not _is_clean_v3(b):
            continue
        sp = out_dir / f"sub_{b}.csv"
        if not sp.exists():
            continue
        branches.append(b)
        oof_dfs.append(pd.read_csv(p, parse_dates=["date"]).sort_values(["fold_id", "date", "store_nbr", "family"]).reset_index(drop=True))
        sub_dfs.append(pd.read_csv(sp).sort_values("id").reset_index(drop=True))

    print(f"[meta_level2] Loaded {len(branches)} branches: {branches}")
    base_oof = oof_dfs[0][["id", "date", "store_nbr", "family", "fold_id", "horizon", "y_true"]].copy()
    X_oof = np.column_stack([df["y_pred"].values.astype("float64") for df in oof_dfs])
    y_oof = base_oof["y_true"].values.astype("float64")
    X_sub = np.column_stack([np.log1p(np.clip(df["sales"].values.astype("float64"), 0.0, None)) for df in sub_dfs])
    sub_ids = sub_dfs[0]["id"].values

    test_df = pd.read_csv(Path(args.data_dir) / "test.csv", parse_dates=["date"]).sort_values("id").reset_index(drop=True)
    test_df["horizon"] = (test_df["date"] - TEST_START).dt.days + 1
    train_raw = pd.read_csv(
        Path(args.data_dir) / "train.csv",
        parse_dates=["date"],
        usecols=["date", "store_nbr", "family", "sales", "onpromotion"],
    )

    # Build fast promo lookup for OOF dates + test dates
    min_oof_date = base_oof["date"].min()
    tr_sub = train_raw[train_raw["date"] >= min_oof_date]
    promo_map: dict[tuple[pd.Timestamp, int, str], float] = {}
    for r in tr_sub.itertuples(index=False):
        promo_map[(r.date, int(r.store_nbr), str(r.family))] = float(np.log1p(max(0.0, r.onpromotion)))
    for r in test_df.itertuples(index=False):
        promo_map[(r.date, int(r.store_nbr), str(r.family))] = float(np.log1p(max(0.0, r.onpromotion)))

    folds = sorted(base_oof["fold_id"].unique())

    # 1. Base linear simplex LOFO predictions
    lin_oof = np.zeros_like(y_oof)
    for f in folds:
        tr = (base_oof["fold_id"] != f).values
        va = (base_oof["fold_id"] == f).values
        lin_oof[va] = X_oof[va] @ _solve_simplex_weights(X_oof[tr], y_oof[tr])
    w_lin = _solve_simplex_weights(X_oof, y_oof)
    lin_sub = X_sub @ w_lin
    lin_cv = rmsle_log1p(y_oof, lin_oof)
    print(f"[Level-1 Linear Simplex] LOFO CV = {lin_cv:.5f}")

    # 2. Build Level-2 meta features (aligned categoricals!)
    M_oof, cat_cols = _build_meta_features(X_oof, branches, base_oof, promo_map)
    M_sub, _ = _build_meta_features(X_sub, branches, test_df, promo_map)
    for c in cat_cols:
        cats = M_oof[c].cat.categories
        M_sub[c] = pd.Categorical(M_sub[c], categories=cats)

    # 3. Train Level-2 Residual LightGBM strictly via 4-fold LOFO CV
    lgb_oof = np.zeros_like(y_oof)
    fold_test_res: list[np.ndarray] = []
    best_iters: list[int] = []
    seeds = [42, 102, 202]

    for f in folds:
        tr = (base_oof["fold_id"] != f).values
        va = (base_oof["fold_id"] == f).values
        y_res_tr = y_oof[tr] - lin_oof[tr]
        y_res_va = y_oof[va] - lin_oof[va]
        va_preds, te_preds = [], []
        for sd in seeds:
            p_all, b_it = _fit_level2_lgb(
                M_oof.loc[tr], y_res_tr, M_oof.loc[va], y_res_va,
                pd.concat([M_oof.loc[va], M_sub], axis=0),
                cat_cols, n_rounds=800, seed=sd + int(f),
            )
            va_preds.append(p_all[: va.sum()])
            te_preds.append(p_all[va.sum() :])
            best_iters.append(b_it)
        lgb_oof[va] = lin_oof[va] + np.mean(va_preds, axis=0)
        fold_test_res.append(np.mean(te_preds, axis=0))

    lgb_cv = rmsle_log1p(y_oof, lgb_oof)
    print(f"[Level-2 Nonlinear LGBM Meta] LOFO CV = {lgb_cv:.5f} (median_iter={int(np.median(best_iters))})")

    # Blend Level-1 Linear + Level-2 Nonlinear via LOFO CV
    best_w2, best_cv = 0.0, lin_cv
    for w2 in np.linspace(0.0, 1.0, 21):
        cand = (1.0 - w2) * lin_oof + w2 * lgb_oof
        sc = rmsle_log1p(y_oof, cand)
        if sc < best_cv - 1e-6:
            best_cv = sc
            best_w2 = float(w2)
    print(f"[Optimal L1+L2 Mix] w_level2 = {best_w2:.2f} -> LOFO CV = {best_cv:.5f} (gain vs L1: {best_cv - lin_cv:+.5f})")

    # Final full-data Level-2 fit blended 50/50 with 4-fold Level-2 bag
    n_iter_full = max(30, int(1.05 * np.median(best_iters)))
    full_res_list = []
    for sd in seeds:
        pr, _ = _fit_level2_lgb(
            M_oof, y_oof - lin_oof, None, None, M_sub, cat_cols, n_rounds=n_iter_full, seed=sd + 999
        )
        full_res_list.append(pr)
    l2_res_test = 0.5 * np.mean(full_res_list, axis=0) + 0.5 * np.mean(fold_test_res, axis=0)
    p_meta_raw = lin_sub + best_w2 * l2_res_test

    # Apply verified post-processing (30d zero-mask + Day-1 Wed-vs-Wed guard)
    p_meta_clean, nz, nc = _apply_test_postprocess(p_meta_raw, train_raw, test_df, zero_days=args.zero_days)
    print(f"[Post-Processing] Applied {args.zero_days}d zero-mask ({nz} rows) + Day-1 guard ({nc} rows)")

    # Save pure Level-2 Meta (before legacy DL v1) so downstream blends can mix cleanly
    clean_path = out_dir / "sub_hybrid_level2_clean.csv"
    pd.DataFrame({"id": sub_ids.astype(int), "sales": np.expm1(np.clip(p_meta_clean, 0.0, None))}).to_csv(clean_path, index=False)

    # Add legacy dl_cross_store v1 if present (tcn optimal weight is 0.00% vs v3 Non-DL!)
    dl_dir = Path(args.dl_dir)
    cs_path = dl_dir / "sub_cross_store.csv"
    has_dl_oof = any(b.startswith("dl_") for b in branches)
    if cs_path.exists():
        cs = np.log1p(pd.read_csv(cs_path).sort_values("id")["sales"].values.astype("float64"))
        # When dl_v2 is already inside p_meta_clean (~3.7%), add 8% dl_v1 (total ~11.4% DL, 0% weak TCN).
        p_final = (0.92 * p_meta_clean + 0.08 * cs) if has_dl_oof else (0.89 * p_meta_clean + 0.11 * cs)
    else:
        p_final = p_meta_clean

    out_path = out_dir / "sub_hybrid_level2_meta.csv"
    sub_out = pd.DataFrame({"id": sub_ids.astype(int), "sales": np.expm1(np.clip(p_final, 0.0, None))})
    sub_out.to_csv(out_path, index=False)
    print(f"Saved Level-2 Meta Hybrid: {out_path} (mean={sub_out['sales'].mean():.2f}, zeros={(sub_out['sales']==0).sum()})")

    report = {
        "branches": branches,
        "level1_lofo_rmsle": round(lin_cv, 5),
        "level2_lofo_rmsle": round(lgb_cv, 5),
        "optimal_w_level2": round(best_w2, 2),
        "final_lofo_rmsle": round(best_cv, 5),
        "median_iter": n_iter_full,
    }
    (out_dir / "meta_level2_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
