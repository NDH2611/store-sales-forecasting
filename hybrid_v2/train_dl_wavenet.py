"""Multi-Horizon Gated Dilated 1D-CNN (WaveNet) + 16-Day Self-Attention Seq2Seq.

Truly orthogonal 3D sequence architecture (NOT a 2D tabular row model):
- Encoder: 5-layer Gated Dilated 1D-CNN (dilations 1, 2, 4, 8, 16) reading 84
  consecutive historical days of centered log1p(sales), zero/closed masks,
  promotions, calendar/payday/holidays, store transactions, and oil.
- Decoder: 16-day future sequence of known covariates (promotions, gated promo,
  calendar/payday/holidays, oil, and horizon-matched 1-year YoY seasonal jump
  curve `lag_364 - base_364`) fused with Entity Embeddings and refined by a
  2-layer Transformer Encoder across the 16 future days so all horizons share
  trajectory coherence.
- Target: predicts 16-day delta relative to causal 14-day anchor `base` under
  exact recency-weighted MSE loss (FP16 AMP, zero Huber bias, closed-day masked).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .features import (
    EARTHQUAKE_END,
    EARTHQUAKE_START,
    HORIZON,
    TEST_START,
    _build_holiday_features,
    _build_oil_features,
    get_rolling_folds,
    rmsle_log1p,
)


def _prepare_sequence_tensors(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Build aligned (T, N_series, ...) tensors from 2014-01-01 .. 2017-08-31."""
    train = tables["train"].copy()
    test = tables["test"].copy()
    stores = tables["stores"].copy()

    hist_start = pd.Timestamp("2014-01-01")
    train = train[train["date"] >= hist_start].copy()
    test["sales"] = np.nan
    df = pd.concat([train, test], ignore_index=True)

    all_dates = pd.date_range(hist_start, df["date"].max(), freq="D")
    store_ids = sorted(stores["store_nbr"].unique())
    fam_ids = sorted(df["family"].unique())
    S, F = len(store_ids), len(fam_ids)
    N = S * F
    T = len(all_dates)

    grid = pd.MultiIndex.from_product([store_ids, fam_ids, all_dates], names=["store_nbr", "family", "date"]).to_frame(index=False)
    df = grid.merge(df, on=["store_nbr", "family", "date"], how="left")
    df = df.merge(stores, on="store_nbr", how="left")
    df["is_test"] = (df["date"] >= TEST_START).astype("int8")
    df["is_missing"] = (df["id"].isna() & (df["is_test"] == 0)).astype("int8")
    df.loc[df["is_missing"] == 1, "sales"] = 0.0
    df["onpromotion"] = df["onpromotion"].fillna(0.0).astype("float32")

    # Closed store-days masked cleanly
    st_sum = df.groupby(["store_nbr", "date"], sort=False)["sales"].transform("sum")
    df["is_closed"] = ((df["is_test"] == 0) & (st_sum <= 0.0)).astype("int8")
    df["y"] = np.log1p(df["sales"].clip(lower=0)).astype("float32")

    # Calendar + oil + holidays
    oil_df = _build_oil_features(tables["oil"], all_dates)
    nat_df, reg_df, loc_df = _build_holiday_features(tables["holidays"], stores, all_dates)
    df = df.merge(oil_df[["date", "dcoilwtico"]], on="date", how="left")
    df = df.merge(nat_df[["date", "is_nat_holiday"]], on="date", how="left")
    df = df.merge(reg_df, on=["date", "state"], how="left")
    df = df.merge(loc_df, on=["date", "city"], how="left")
    df["any_holiday"] = (
        (df["is_nat_holiday"].fillna(0) > 0)
        | (df["is_reg_holiday"].fillna(0) > 0)
        | (df["is_loc_holiday"].fillna(0) > 0)
    ).astype("float32")

    # Store transactions (causal normalized log_tx)
    tx_grid = pd.MultiIndex.from_product([store_ids, all_dates], names=["store_nbr", "date"]).to_frame(index=False)
    tx = tx_grid.merge(tables["transactions"], on=["store_nbr", "date"], how="left")
    tx["log_tx"] = np.log1p(tx["transactions"].fillna(0.0).clip(lower=0)).astype("float32")
    tx_mu = float(tx.loc[tx["date"] < TEST_START, "log_tx"].mean())
    tx_sd = float(tx.loc[tx["date"] < TEST_START, "log_tx"].std()) + 1e-6
    tx["log_tx_n"] = ((tx["log_tx"] - tx_mu) / tx_sd).astype("float32")
    df = df.merge(tx[["store_nbr", "date", "log_tx_n"]], on=["store_nbr", "date"], how="left")

    # Sort strictly by (store_nbr, family, date) -> reshape (N, T)
    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    y_mat = df["y"].values.reshape(N, T).astype("float32")
    closed_mat = df["is_closed"].values.reshape(N, T).astype("float32")
    promo_mat = np.log1p(df["onpromotion"].values).reshape(N, T).astype("float32")
    hol_mat = df["any_holiday"].values.reshape(N, T).astype("float32")
    tx_mat = df["log_tx_n"].fillna(0.0).values.reshape(N, T).astype("float32")
    id_mat = df["id"].fillna(-1).values.reshape(N, T).astype("int64")

    # Oil normalized (T,)
    oil_vals = oil_df.sort_values("date")["dcoilwtico"].values.astype("float32")
    oil_n = ((oil_vals - oil_vals.mean()) / (oil_vals.std() + 1e-6)).astype("float32")

    # Date features (T, 6): dow_sin, dow_cos, doy_sin, doy_cos, is_weekend, is_payday
    dt = pd.Series(all_dates).dt
    dow = dt.dayofweek.values.astype("float32")
    doy = dt.dayofyear.values.astype("float32")
    day = dt.day.values
    is_payday = ((day == 15) | dt.is_month_end.values).astype("float32")
    is_wknd = (dow >= 5).astype("float32")
    cal_t = np.stack([
        np.sin(2.0 * np.pi * dow / 7.0),
        np.cos(2.0 * np.pi * dow / 7.0),
        np.sin(2.0 * np.pi * doy / 365.25),
        np.cos(2.0 * np.pi * doy / 365.25),
        is_wknd,
        is_payday,
        oil_n,
    ], axis=1).astype("float32")  # (T, 7)

    # Static categoricals per series (N, 6)
    s_meta = df.iloc[::T][["store_nbr", "family", "city", "state", "type", "cluster"]].reset_index(drop=True)
    static_codes, static_cards = [], []
    for c in ["store_nbr", "family", "city", "state", "type", "cluster"]:
        cat = s_meta[c].astype("category")
        static_codes.append(cat.cat.codes.values.astype("int64"))
        static_cards.append(int(cat.cat.categories.size))
    static_mat = np.stack(static_codes, axis=1)  # (N, 6)

    is_eq = ((all_dates >= EARTHQUAKE_START) & (all_dates <= EARTHQUAKE_END)).astype("bool")
    is_ny = ((all_dates.month == 1) & (all_dates.day == 1)).astype("bool")

    return {
        "dates": all_dates,
        "date_to_idx": {d: i for i, d in enumerate(all_dates)},
        "store_nbrs": s_meta["store_nbr"].values.astype("int64"),
        "families": s_meta["family"].values.astype(str),
        "y": y_mat,              # (N, T)
        "closed": closed_mat,    # (N, T)
        "promo": promo_mat,      # (N, T)
        "hol": hol_mat,          # (N, T)
        "tx": tx_mat,            # (N, T)
        "cal": cal_t,            # (T, 7)
        "ids": id_mat,           # (N, T)
        "static": static_mat,    # (N, 6)
        "static_cards": static_cards,
        "is_bad_day": is_eq | is_ny,
    }


def _build_origin_arrays(
    tens: dict[str, Any],
    origin_idx: int,
    lookback: int = 84,
    horizon: int = HORIZON,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build (X_past [N, L, C_p], X_fut [N, H, C_f], base [N], y_fut [N, H], valid [N, H])."""
    y = tens["y"]
    closed = tens["closed"]
    promo = tens["promo"]
    hol = tens["hol"]
    tx = tens["tx"]
    cal = tens["cal"]
    N = y.shape[0]

    p_lo, p_hi = origin_idx - lookback, origin_idx
    f_lo, f_hi = origin_idx, origin_idx + horizon

    y_p = y[:, p_lo:p_hi]          # (N, L)
    c_p = closed[:, p_lo:p_hi]     # (N, L)
    # Causal 14-day anchor ignoring closed store-days
    y_14 = np.where(c_p[:, -14:] > 0.5, np.nan, y_p[:, -14:])
    with np.errstate(all="ignore"):
        base = np.nanmean(y_14, axis=1)
    base = np.nan_to_num(base, nan=0.0).astype("float32")  # (N,)

    # Zero-rate over last 28 days (for promo gating!)
    y_28 = np.where(c_p[:, -28:] > 0.5, np.nan, y_p[:, -28:])
    with np.errstate(all="ignore"):
        z28 = np.nanmean((y_28 <= 0.0).astype("float32"), axis=1)
    z28 = np.nan_to_num(z28, nan=0.0).astype("float32")  # (N,)

    y_p_cent = np.where(c_p > 0.5, 0.0, y_p - base[:, None]).astype("float32")
    is_zero_p = ((y_p <= 0.0) & (c_p < 0.5)).astype("float32")
    cal_p = np.broadcast_to(cal[p_lo:p_hi][None, :, :], (N, lookback, cal.shape[1]))
    X_past = np.concatenate([
        y_p_cent[:, :, None],
        is_zero_p[:, :, None],
        c_p[:, :, None],
        promo[:, p_lo:p_hi, None],
        hol[:, p_lo:p_hi, None],
        tx[:, p_lo:p_hi, None],
        cal_p,
    ], axis=2).astype("float32")  # (N, L, 13)

    # Horizon-matched 1-year YoY seasonal jump curve: y[f-364] - base[origin-364]
    if origin_idx >= 364 + 14:
        y_yoy = y[:, f_lo - 364 : f_hi - 364]
        c_yoy = closed[:, f_lo - 364 : f_hi - 364]
        y_yoy_14 = np.where(closed[:, origin_idx - 364 - 14 : origin_idx - 364] > 0.5, np.nan, y[:, origin_idx - 364 - 14 : origin_idx - 364])
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            b_yoy = np.nanmean(y_yoy_14, axis=1)
        b_yoy = np.nan_to_num(b_yoy, nan=0.0).astype("float32")
        yoy_jump = np.where(c_yoy > 0.5, 0.0, y_yoy - b_yoy[:, None]).astype("float32")
    else:
        yoy_jump = np.zeros((N, horizon), dtype="float32")

    p_fut = promo[:, f_lo:f_hi]
    p_gated = (p_fut * (1.0 - z28[:, None])).astype("float32")
    h_pos = np.broadcast_to((np.arange(horizon, dtype="float32") / max(1, horizon - 1))[None, :], (N, horizon))
    cal_f = np.broadcast_to(cal[f_lo:f_hi][None, :, :], (N, horizon, cal.shape[1]))
    base_rep = np.broadcast_to(base[:, None], (N, horizon))
    z28_rep = np.broadcast_to(z28[:, None], (N, horizon))

    X_fut = np.concatenate([
        p_fut[:, :, None],
        p_gated[:, :, None],
        hol[:, f_lo:f_hi, None],
        yoy_jump[:, :, None],
        h_pos[:, :, None],
        base_rep[:, :, None],
        z28_rep[:, :, None],
        cal_f,
    ], axis=2).astype("float32")  # (N, H, 14)

    y_fut = y[:, f_lo:f_hi].astype("float32")
    bad_f = tens["is_bad_day"][f_lo:f_hi][None, :]
    valid = ((closed[:, f_lo:f_hi] < 0.5) & (~bad_f) & (~np.isnan(y_fut))).astype("float32")
    y_fut = np.nan_to_num(y_fut, nan=0.0).astype("float32")
    return X_past, X_fut, base, y_fut, valid


def _make_wavenet_model(
    c_past: int,
    c_fut: int,
    static_cards: list[int],
    cfg: dict[str, Any],
):
    import torch
    from torch import nn

    d_model = int(cfg.get("d_model", 128))
    dropout = float(cfg.get("dropout", 0.15))
    emb_dims = [min(20, max(4, int(round(1.6 * c ** 0.56)))) for c in static_cards]

    class GatedDilatedBlock(nn.Module):
        def __init__(self, dilation: int) -> None:
            super().__init__()
            self.pad = dilation * 2  # causal kernel_size=3
            self.conv_f = nn.Conv1d(d_model, d_model, kernel_size=3, dilation=dilation)
            self.conv_g = nn.Conv1d(d_model, d_model, kernel_size=3, dilation=dilation)
            self.proj = nn.Conv1d(d_model, d_model, kernel_size=1)
            self.norm = nn.LayerNorm(d_model)
            self.drop = nn.Dropout(dropout)

        def forward(self, x):  # x: (B, C, L)
            xp = torch.nn.functional.pad(x, (self.pad, 0))
            h = torch.tanh(self.conv_f(xp)) * torch.sigmoid(self.conv_g(xp))
            h = self.drop(self.proj(h))
            out = (x + h).transpose(1, 2)
            return self.norm(out).transpose(1, 2), h

    class WaveNetSeq2Seq(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embs = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(static_cards, emb_dims)])
            s_dim = sum(emb_dims)
            self.past_in = nn.Linear(c_past + s_dim, d_model)
            self.blocks = nn.ModuleList([GatedDilatedBlock(d) for d in (1, 2, 4, 8, 16)])
            self.enc_norm = nn.LayerNorm(d_model * 2)

            self.fut_in = nn.Linear(c_fut + s_dim + d_model * 2, d_model)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            self.dec_attn = nn.TransformerEncoder(enc_layer, num_layers=2)
            self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

        def forward(self, x_past, x_fut, s_cat, base):  # (B, L, Cp), (B, H, Cf), (B, 6), (B,)
            B, L, _ = x_past.shape
            H = x_fut.shape[1]
            se = torch.cat([e(s_cat[:, i]) for i, e in enumerate(self.embs)], dim=1)  # (B, s_dim)

            xp = self.past_in(torch.cat([x_past, se.unsqueeze(1).expand(B, L, -1)], dim=-1))
            h = xp.transpose(1, 2)  # (B, D, L)
            skip_sum = 0.0
            for blk in self.blocks:
                h, sk = blk(h)
                skip_sum = skip_sum + sk
            # Summary: last step of skip_sum + mean of last 14 days
            ctx = self.enc_norm(torch.cat([skip_sum[:, :, -1], skip_sum[:, :, -14:].mean(dim=2)], dim=1))  # (B, 2D)

            dec_in = torch.cat([
                x_fut,
                se.unsqueeze(1).expand(B, H, -1),
                ctx.unsqueeze(1).expand(B, H, -1),
            ], dim=-1)
            dh = self.dec_attn(self.fut_in(dec_in))
            delta = self.head(dh).squeeze(-1)  # (B, H)
            return base.unsqueeze(1) + delta

    return WaveNetSeq2Seq()


def _fit_one_cutoff(
    tens: dict[str, Any],
    cutoff_idx: int,
    test_idx: int,
    cfg: dict[str, Any],
    seeds: list[int],
    val_idx: int | None = None,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Train WaveNet Seq2Seq on rolling origins strictly < cutoff_idx - horizon."""
    import torch

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    lookback = int(cfg.get("lookback", 84))
    horizon = HORIZON
    train_days = int(cfg.get("train_days", 540))
    stride = int(cfg.get("stride", 3))
    half_life = float(cfg.get("half_life_days", 220.0))
    epochs = int(cfg.get("epochs", 16))
    bs = int(cfg.get("batch_size", 1024))
    lr = float(cfg.get("learning_rate", 1.5e-3))
    wd = float(cfg.get("weight_decay", 1e-4))

    max_orig = cutoff_idx - horizon
    min_orig = max(364 + 14, max_orig - train_days)
    origins = list(range(min_orig, max_orig + 1, stride))
    if max_orig not in origins and max_orig >= min_orig:
        origins.append(max_orig)

    # Pre-build training tensors across origins (fast, ~180 origins x 1782 series = 320k windows)
    xp_list, xf_list, b_list, y_list, v_list, w_list, s_list = [], [], [], [], [], [], []
    static_mat = tens["static"]
    N = static_mat.shape[0]
    for orig in origins:
        xp, xf, b, yf, vf = _build_origin_arrays(tens, orig, lookback=lookback, horizon=horizon)
        age = float(cutoff_idx - orig)
        rw = float(0.5 ** (age / half_life))
        xp_list.append(xp)
        xf_list.append(xf)
        b_list.append(b)
        y_list.append(yf)
        v_list.append(vf)
        w_list.append(np.full(N, rw, dtype="float32"))
        s_list.append(static_mat)

    X_p = np.concatenate(xp_list, axis=0)
    X_f = np.concatenate(xf_list, axis=0)
    B_tr = np.concatenate(b_list, axis=0)
    Y_tr = np.concatenate(y_list, axis=0)
    V_tr = np.concatenate(v_list, axis=0)
    W_tr = np.concatenate(w_list, axis=0)
    W_tr /= float(W_tr.mean())
    S_tr = np.concatenate(s_list, axis=0)

    # Validation & test windows
    xp_te, xf_te, b_te, _, _ = _build_origin_arrays(tens, test_idx, lookback=lookback, horizon=horizon)
    if val_idx is not None:
        xp_va, xf_va, b_va, y_va, _ = _build_origin_arrays(tens, val_idx, lookback=lookback, horizon=horizon)
    else:
        xp_va = xf_va = b_va = y_va = None

    c_past, c_fut = X_p.shape[2], X_f.shape[2]
    val_preds_seeds, test_preds_seeds = [], []

    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        if use_cuda:
            torch.cuda.manual_seed_all(sd)

        model = _make_wavenet_model(c_past, c_fut, tens["static_cards"], cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        steps = max(1, epochs * int(np.ceil(len(B_tr) / bs)))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

        def infer(xp_a: np.ndarray, xf_a: np.ndarray, b_a: np.ndarray) -> np.ndarray:
            model.eval()
            outs = []
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_cuda):
                for i in range(0, len(b_a), 2048):
                    p = model(
                        torch.from_numpy(xp_a[i : i + 2048]).to(device),
                        torch.from_numpy(xf_a[i : i + 2048]).to(device),
                        torch.from_numpy(static_mat[i : i + 2048]).to(device),
                        torch.from_numpy(b_a[i : i + 2048]).to(device),
                    )
                    outs.append(p.float().cpu().numpy())
            return np.clip(np.concatenate(outs, axis=0).astype("float64"), 0.0, None)

        best_sc = 1e9
        best_va = None
        best_te = None

        for ep in range(1, epochs + 1):
            model.train()
            perm = np.random.permutation(len(B_tr))
            for i in range(0, len(perm), bs):
                idx = perm[i : i + bs]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    pred = model(
                        torch.from_numpy(X_p[idx]).to(device),
                        torch.from_numpy(X_f[idx]).to(device),
                        torch.from_numpy(S_tr[idx]).to(device),
                        torch.from_numpy(B_tr[idx]).to(device),
                    )
                    yt = torch.from_numpy(Y_tr[idx]).to(device)
                    vt = torch.from_numpy(V_tr[idx]).to(device)
                    wt = torch.from_numpy(W_tr[idx]).to(device).unsqueeze(1)
                    # Exact weighted MSE loss on valid non-closed days!
                    sq = (pred - yt) ** 2 * vt * wt
                    loss = sq.sum() / (vt * wt).sum().clamp(min=1.0)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                sched.step()

            if val_idx is not None and xp_va is not None:
                pv = infer(xp_va, xf_va, b_va)
                sc = rmsle_log1p(y_va.reshape(-1), pv.reshape(-1))
                if sc < best_sc:
                    best_sc = sc
                    best_va = pv
                    best_te = infer(xp_te, xf_te, b_te)

        if val_idx is None:
            best_te = infer(xp_te, xf_te, b_te)
        if best_va is not None:
            val_preds_seeds.append(best_va)
        test_preds_seeds.append(best_te)

    val_out = np.mean(val_preds_seeds, axis=0) if val_preds_seeds else None
    test_out = np.mean(test_preds_seeds, axis=0)
    return val_out, test_out


def run_dl_wavenet(
    tables: dict[str, pd.DataFrame],
    n_folds: int,
    fast: bool,
    cfg: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    cfg = dict(cfg or {})
    branch = str(cfg.get("branch", "dl_wavenet_seq2seq_v5"))
    if fast:
        cfg["epochs"] = 2
        cfg["train_days"] = 60
        cfg["stride"] = 10
    oof_seeds = [42] if fast else list(cfg.get("oof_seeds", [42, 2024]))
    final_seeds = [42] if fast else list(cfg.get("final_seeds", [42, 102, 202]))
    full_blend = float(cfg.get("full_bag_blend", 0.80))

    print(f"  [{branch}] Preparing 3D sequence tensors (2014..2017)...")
    tens = _prepare_sequence_tensors(tables)
    d2i = tens["date_to_idx"]
    test_idx = d2i[TEST_START]
    folds = get_rolling_folds(n_folds=n_folds)

    oof_frames, fold_tests, fold_metrics = [], [], []
    N = len(tens["store_nbrs"])

    for fold in folds:
        v_idx = d2i[fold.val_start]
        val_p, te_p = _fit_one_cutoff(tens, cutoff_idx=v_idx, test_idx=test_idx, cfg=cfg, seeds=oof_seeds, val_idx=v_idx)
        assert val_p is not None
        y_va = tens["y"][:, v_idx : v_idx + HORIZON].astype("float64")
        sc = rmsle_log1p(y_va.reshape(-1), val_p.reshape(-1))
        print(f"  [{branch}] Fold {fold.fold_id} ({fold.val_start.date()}..{fold.val_end.date()}): RMSLE = {sc:.5f}")
        fold_metrics.append({"fold": fold.fold_id, "rmsle": sc})
        fold_tests.append(te_p)

        # Unroll (N, 16) back into standard OOF DataFrame format
        f_dates = tens["dates"][v_idx : v_idx + HORIZON]
        part = pd.DataFrame({
            "id": tens["ids"][:, v_idx : v_idx + HORIZON].reshape(-1),
            "date": np.tile(f_dates.values, N),
            "store_nbr": np.repeat(tens["store_nbrs"], HORIZON),
            "family": np.repeat(tens["families"], HORIZON),
            "fold_id": fold.fold_id,
            "horizon": np.tile(np.arange(1, HORIZON + 1, dtype="int32"), N),
            "y_true": y_va.reshape(-1).astype("float32"),
            "y_pred": val_p.reshape(-1).astype("float32"),
        })
        oof_frames.append(part)

    # Full-data final fit (cutoff = TEST_START) blended with 4-fold bagged test predictions
    _, full_te = _fit_one_cutoff(tens, cutoff_idx=test_idx, test_idx=test_idx, cfg=cfg, seeds=final_seeds, val_idx=None)
    final_log = np.clip(full_blend * full_te + (1.0 - full_blend) * np.mean(fold_tests, axis=0), 0.0, None)

    oof_df = pd.concat(oof_frames, ignore_index=True).sort_values(["fold_id", "date", "store_nbr", "family"]).reset_index(drop=True)
    sub_df = pd.DataFrame({
        "id": tens["ids"][:, test_idx : test_idx + HORIZON].reshape(-1).astype(int),
        "sales": np.expm1(final_log.reshape(-1)),
    }).sort_values("id").reset_index(drop=True)

    overall = rmsle_log1p(oof_df["y_true"].values, oof_df["y_pred"].values)
    print(f"==> [{branch}] Overall {n_folds}-Fold OOF RMSLE = {overall:.5f}")
    return oof_df, sub_df, {"branch": branch, "oof_rmsle": overall, "folds": fold_metrics}
