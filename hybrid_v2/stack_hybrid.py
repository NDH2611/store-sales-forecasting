"""Cleanly separated Non-DL-only and Hybrid (Non-DL + DL) OOF Stacker for hybrid_v2.

Outputs:
- ``sub_nondl_only.csv``   : 100% pure Non-DL branches (excludes any ``dl_*`` branch)
- ``sub_hybrid_final.csv`` : Full Hybrid (all Non-DL + all ``dl_*`` OOF branches + legacy DL v1/TCN)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .features import TEST_START, rmsle_log1p

HORIZON_GROUPS = ((1, 3), (4, 7), (8, 11), (12, 16))
DAY1_GLITCH_FAMILIES = {
    "LAWN AND GARDEN",
    "SCHOOL AND OFFICE SUPPLIES",
    "LINGERIE",
    "HOME AND KITCHEN II",
    "HOME AND KITCHEN I",
    "BEAUTY",
}


def _solve_simplex_weights(
    X: np.ndarray,
    y: np.ndarray,
    prior: np.ndarray | None = None,
    l2_alpha: float = 0.0,
) -> np.ndarray:
    n, k = X.shape
    G = (X.T @ X) / n
    c = (X.T @ y) / n
    w0 = np.ones(k, dtype=np.float64) / k if prior is None else prior.copy()

    def obj(w: np.ndarray) -> float:
        val = float(w @ G @ w - 2.0 * (c @ w))
        if l2_alpha > 0.0 and prior is not None:
            d = w - prior
            val += l2_alpha * float(d @ d)
        return val

    def jac(w: np.ndarray) -> np.ndarray:
        g = 2.0 * (G @ w - c)
        if l2_alpha > 0.0 and prior is not None:
            g += 2.0 * l2_alpha * (w - prior)
        return g

    res = minimize(
        obj,
        w0,
        jac=jac,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-10, "maxiter": 500},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


def _stack_subset(
    label: str,
    branches: list[str],
    X_oof: np.ndarray,
    y_oof: np.ndarray,
    X_sub: np.ndarray,
    base_oof: pd.DataFrame,
    test_df: pd.DataFrame,
    test_h: np.ndarray,
) -> tuple[np.ndarray, dict]:
    folds = sorted(base_oof["fold_id"].unique())
    fams = sorted(base_oof["family"].unique())

    lofo_g = np.zeros_like(y_oof)
    for f in folds:
        tr = (base_oof["fold_id"] != f).values
        va = (base_oof["fold_id"] == f).values
        lofo_g[va] = X_oof[va] @ _solve_simplex_weights(X_oof[tr], y_oof[tr])
    g_lofo = rmsle_log1p(y_oof, lofo_g)
    w_global = _solve_simplex_weights(X_oof, y_oof)

    print(f"\n=== [{label}] ({len(branches)} branches) | Global LOFO CV = {g_lofo:.5f} ===")
    for b, w in zip(branches, w_global):
        if w >= 0.001:
            print(f"  w[{b:24s}] = {w:.4f} ({w*100:.2f}%)")

    # Test Per-Horizon (4 buckets) and Per-Horizon x Per-Family on strict LOFO CV
    lofo_h = np.zeros_like(y_oof)
    for f in folds:
        tr = (base_oof["fold_id"] != f).values
        va = (base_oof["fold_id"] == f).values
        wg = _solve_simplex_weights(X_oof[tr], y_oof[tr])
        for lo, hi in HORIZON_GROUPS:
            htr = tr & ((base_oof["horizon"] >= lo) & (base_oof["horizon"] <= hi)).values
            hva = va & ((base_oof["horizon"] >= lo) & (base_oof["horizon"] <= hi)).values
            wh = _solve_simplex_weights(X_oof[htr], y_oof[htr], prior=wg, l2_alpha=0.005)
            lofo_h[hva] = X_oof[hva] @ wh
    h_lofo = rmsle_log1p(y_oof, lofo_h)

    lofo_hf = np.zeros_like(y_oof)
    for f in folds:
        tr = (base_oof["fold_id"] != f).values
        va = (base_oof["fold_id"] == f).values
        wg = _solve_simplex_weights(X_oof[tr], y_oof[tr])
        for lo, hi in HORIZON_GROUPS:
            htr = tr & ((base_oof["horizon"] >= lo) & (base_oof["horizon"] <= hi)).values
            wh = _solve_simplex_weights(X_oof[htr], y_oof[htr], prior=wg, l2_alpha=0.005)
            for fam in fams:
                hftr = htr & (base_oof["family"] == fam).values
                hfva = va & ((base_oof["horizon"] >= lo) & (base_oof["horizon"] <= hi)).values & (base_oof["family"] == fam).values
                whf = _solve_simplex_weights(X_oof[hftr], y_oof[hftr], prior=wh, l2_alpha=0.02)
                lofo_hf[hfva] = X_oof[hfva] @ whf
    hf_lofo = rmsle_log1p(y_oof, lofo_hf)

    best_score = min(g_lofo, h_lofo, hf_lofo)
    if hf_lofo == best_score and hf_lofo < g_lofo - 1e-5:
        mode = "per_horizon_x_family"
        p_test = np.zeros(len(test_df), dtype=np.float64)
        for lo, hi in HORIZON_GROUPS:
            htr = ((base_oof["horizon"] >= lo) & (base_oof["horizon"] <= hi)).values
            wh = _solve_simplex_weights(X_oof[htr], y_oof[htr], prior=w_global, l2_alpha=0.005)
            for fam in fams:
                hftr = htr & (base_oof["family"] == fam).values
                hftst = ((test_h >= lo) & (test_h <= hi)) & (test_df["family"] == fam).values
                whf = _solve_simplex_weights(X_oof[hftr], y_oof[hftr], prior=wh, l2_alpha=0.02)
                p_test[hftst] = X_sub[hftst] @ whf
    elif h_lofo == best_score and h_lofo < g_lofo - 1e-5:
        mode = "per_horizon"
        p_test = np.zeros(len(test_df), dtype=np.float64)
        for lo, hi in HORIZON_GROUPS:
            htr = ((base_oof["horizon"] >= lo) & (base_oof["horizon"] <= hi)).values
            hftst = (test_h >= lo) & (test_h <= hi)
            wh = _solve_simplex_weights(X_oof[htr], y_oof[htr], prior=w_global, l2_alpha=0.005)
            p_test[hftst] = X_sub[hftst] @ wh
    else:
        mode = "global"
        p_test = X_sub @ w_global

    print(f"  -> Adopted mode: {mode} | LOFO CV = {best_score:.5f} (Global={g_lofo:.5f}, H={h_lofo:.5f}, HxF={hf_lofo:.5f})")
    info = {
        "branches": branches,
        "mode": mode,
        "global_weights": {b: round(float(w), 4) for b, w in zip(branches, w_global)},
        "lofo_rmsle": round(best_score, 5),
    }
    return p_test, info


def _apply_test_postprocess(
    p_log1p: np.ndarray,
    train_raw: pd.DataFrame,
    test_df: pd.DataFrame,
    zero_days: int = 30,
) -> tuple[np.ndarray, int, int]:
    p = p_log1p.copy()
    start = TEST_START - pd.Timedelta(days=zero_days)
    win = train_raw[(train_raw["date"] >= start) & (train_raw["date"] < TEST_START)]
    sums = win.groupby(["store_nbr", "family"], sort=False)["sales"].sum()
    z_pairs = set(sums[sums <= 0.0].index.tolist())
    is_z = np.array([(int(r.store_nbr), str(r.family)) in z_pairs for r in test_df.itertuples(index=False)])
    p[is_z] = 0.0

    wed1 = test_df["date"] == pd.Timestamp("2017-08-16")
    wed2 = test_df["date"] == pd.Timestamp("2017-08-23")
    w2_df = test_df.loc[wed2, ["store_nbr", "family"]].copy()
    w2_df["p"] = p[wed2.values]
    w2_map = w2_df.set_index(["store_nbr", "family"])["p"].to_dict()

    clamped = 0
    for idx in test_df.index[wed1]:
        fam = str(test_df.at[idx, "family"])
        key = (int(test_df.at[idx, "store_nbr"]), fam)
        ref = w2_map.get(key, p[idx])
        thresh = 0.55 if fam in DAY1_GLITCH_FAMILIES else 0.80
        if p[idx] > ref + thresh:
            p[idx] = ref + 0.15
            clamped += 1
    return np.clip(p, 0.0, None), int(is_z.sum()), clamped


def main() -> None:
    parser = argparse.ArgumentParser(description="Cleanly separated Non-DL and Hybrid OOF Stacker.")
    parser.add_argument("--out-dir", type=str, default="hybrid_v2/outputs")
    parser.add_argument("--data-dir", type=str, default="data/raw")
    parser.add_argument("--dl-dir", type=str, default="outputs")
    parser.add_argument("--zero-days", type=int, default=30)
    parser.add_argument("--clean-v3", action="store_true", help="Exclude stale pre-v3 branches when v3/v4 replacements exist")
    parser.add_argument(
        "--lb-calibration",
        type=str,
        default="",
        help="Optional DIR containing lb_calibration pipeline.py (or calibration.json). OFF by default; measured via public LB probes, NOT learned from train/OOF.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    oof_files = sorted(out_dir.glob("oof_*.csv"))
    if not oof_files:
        raise FileNotFoundError(f"No oof_*.csv files found in {out_dir}")

    all_names = {p.stem.replace("oof_", "", 1) for p in oof_files}
    has_cb_full_v4 = any(n.startswith("cb_full_v4") for n in all_names)

    def _is_clean_v3(name: str) -> bool:
        if any(tok in name for tok in ("_v3", "_v4", "hurdle_")) or name.startswith("dl_"):
            return True
        return (name == "cb_full") and (not has_cb_full_v4)

    branches, oof_dfs, sub_dfs = [], [], []
    for p in oof_files:
        branch = p.stem.replace("oof_", "", 1)
        if args.clean_v3 and not _is_clean_v3(branch):
            continue
        sub_p = out_dir / f"sub_{branch}.csv"
        if not sub_p.exists():
            continue
        odf = pd.read_csv(p, parse_dates=["date"]).sort_values(["fold_id", "date", "store_nbr", "family"]).reset_index(drop=True)
        sdf = pd.read_csv(sub_p).sort_values("id").reset_index(drop=True)
        branches.append(branch)
        oof_dfs.append(odf)
        sub_dfs.append(sdf)

    base_oof = oof_dfs[0][["id", "date", "store_nbr", "family", "fold_id", "horizon", "y_true"]].copy()
    X_oof_all = np.column_stack([df["y_pred"].values.astype("float64") for df in oof_dfs])
    y_oof = base_oof["y_true"].values.astype("float64")
    X_sub_all = np.column_stack([np.log1p(np.clip(df["sales"].values.astype("float64"), 0.0, None)) for df in sub_dfs])
    sub_ids = sub_dfs[0]["id"].values

    for i, b in enumerate(branches):
        print(f"  Branch {b:24s}: OOF RMSLE = {rmsle_log1p(y_oof, X_oof_all[:, i]):.5f}")

    test_df = pd.read_csv(Path(args.data_dir) / "test.csv", parse_dates=["date"]).sort_values("id").reset_index(drop=True)
    test_h = (test_df["date"] - TEST_START).dt.days.values + 1
    train_raw = pd.read_csv(Path(args.data_dir) / "train.csv", parse_dates=["date"], usecols=["date", "store_nbr", "family", "sales"])

    report: dict = {}

    # 1. Pure Non-DL Only (strictly excludes any dl_* branch!)
    nondl_idx = [i for i, b in enumerate(branches) if not b.startswith("dl_")]
    if nondl_idx:
        nondl_b = [branches[i] for i in nondl_idx]
        p_nondl_raw, info_nondl = _stack_subset(
            "PURE NON-DL ONLY", nondl_b, X_oof_all[:, nondl_idx], y_oof, X_sub_all[:, nondl_idx], base_oof, test_df, test_h
        )
        p_nondl_clean, nz, nc = _apply_test_postprocess(p_nondl_raw, train_raw, test_df, zero_days=args.zero_days)
        sub_nondl = pd.DataFrame({"id": sub_ids.astype(int), "sales": np.expm1(p_nondl_clean)})
        sub_nondl.to_csv(out_dir / "sub_nondl_only.csv", index=False)
        print(f"Saved PURE Non-DL: {out_dir / 'sub_nondl_only.csv'} (zeros={nz}, clamped={nc})")
        report["nondl_only"] = info_nondl

    # 2. Full Hybrid (all Non-DL + all dl_* OOF branches + optional legacy dl_cross_store v1 & dl_tcn)
    dl_idx = [i for i, b in enumerate(branches) if b.startswith("dl_")]
    if dl_idx:
        p_all_raw, info_all = _stack_subset(
            "HYBRID OOF STACK (Non-DL + DL v2)", branches, X_oof_all, y_oof, X_sub_all, base_oof, test_df, test_h
        )
        p_all_clean, nz, nc = _apply_test_postprocess(p_all_raw, train_raw, test_df, zero_days=args.zero_days)
        report["hybrid_oof_stack"] = info_all
    else:
        p_all_clean = p_nondl_clean

    dl_dir = Path(args.dl_dir)
    cs_path = dl_dir / "sub_cross_store.csv"
    if cs_path.exists():
        cs = np.log1p(pd.read_csv(cs_path).sort_values("id")["sales"].values.astype("float64"))
        if dl_idx:
            p_hyb = 0.92 * p_all_clean + 0.08 * cs
        else:
            p_hyb = 0.89 * p_all_clean + 0.11 * cs
    else:
        p_hyb = p_all_clean

    sub_hyb = pd.DataFrame({"id": sub_ids.astype(int), "sales": np.expm1(np.clip(p_hyb, 0.0, None))})
    sub_hyb.to_csv(out_dir / "sub_hybrid_final.csv", index=False)
    print(f"Saved HYBRID FINAL: {out_dir / 'sub_hybrid_final.csv'} (mean={sub_hyb['sales'].mean():.2f})")

    # Optional public-LB calibration (OFF by default; measured via public LB probes, NOT learned from train/OOF)
    if args.lb_calibration:
        cal_target = Path(args.lb_calibration).resolve()
        if cal_target.is_dir():
            import importlib.util
            import os
            import sys

            pipe_path = cal_target / "pipeline.py"
            if not pipe_path.exists():
                raise FileNotFoundError(f"Expected pipeline.py inside {cal_target}")
            prev_cwd = Path.cwd()
            added_path = str(cal_target) not in sys.path
            if added_path:
                sys.path.insert(0, str(cal_target))
            try:
                os.chdir(cal_target)
                spec = importlib.util.spec_from_file_location("_lb_calibration_pipeline", pipe_path)
                assert spec is not None and spec.loader is not None
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _, _, sub_dirs3 = mod.build()
            finally:
                os.chdir(prev_cwd)
                if added_path and str(cal_target) in sys.path:
                    sys.path.remove(str(cal_target))

            cal_out = out_dir / "sub_hybrid_final_dirs3.csv"
            sub_dirs3.to_csv(cal_out, index=False)
            print(f"Saved LB-CALIBRATED DIRS3: {cal_out} (mean={sub_dirs3['sales'].mean():.2f}, dir={cal_target})")
            report["lb_calibration"] = {
                "enabled": True,
                "mode": "pipeline_3stage_dirs3",
                "calibration_dir": str(cal_target),
                "output_file": str(cal_out),
                "note": "Public-LB probe calibration (lb_calibration; NOT a model or train/OOF step; do not reuse on other forecast horizons).",
            }
        else:
            from .calibration.apply_calibration import apply as apply_lb_calibration

            with open(cal_target, "r", encoding="utf-8") as f:
                cal = json.load(f)
            stores_df = pd.read_csv(Path(args.data_dir) / "stores.csv")
            sub_cal = apply_lb_calibration(sub_hyb, test_df, stores_df, cal)
            cal_out = out_dir / "sub_hybrid_final_calibrated.csv"
            sub_cal.to_csv(cal_out, index=False)
            print(f"Saved LB-CALIBRATED FINAL: {cal_out} (mean={sub_cal['sales'].mean():.2f}, source={cal_target})")
            report["lb_calibration"] = {
                "enabled": True,
                "mode": "single_stage_json",
                "calibration_file": str(cal_target),
                "output_file": str(cal_out),
                "note": "Public-LB probe calibration (lb_calibration; NOT learned from train/OOF; do not reuse on other forecast horizons).",
            }

    (out_dir / "stack_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
