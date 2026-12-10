"""Standalone Cross-Store Spatial Transformer v2 (PyTorch GPU, leak-free).

Upgrades over v1 (0.39550):
- 450-day history (captures Aug 2016 seasonal surge), excluding earthquake & Jan 1.
- Adds YoY lag_364 / lag_357 / yoy_slope, store transactions (14d), oil level & trend,
  and active-gated promotion channels (immune to dead-series promo glitches).
- Outputs 4-fold rolling OOF predictions aligned 1-to-1 with hybrid_v2 Non-DL branches
  so Per-Horizon x Per-Family stacking blends Non-DL and DL v2 automatically!
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from .features import (
    EARTHQUAKE_END,
    EARTHQUAKE_START,
    HORIZON,
    TEST_START,
    get_rolling_folds,
    rmsle_log1p,
)


def _prepare_spatial_tensors(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Build dense daily arrays indexed by (store_idx, family_idx, day_idx)."""
    train = tables["train"].copy()
    test = tables["test"].copy()
    stores = tables["stores"].copy()
    oil = tables["oil"].copy()
    holidays = tables["holidays"].copy()
    transactions = tables["transactions"].copy()

    # Load from 2015-01-01 so lag_364 is available for all 2016..2017 origins
    start_ts = pd.Timestamp("2015-01-01")
    train = train[train["date"] >= start_ts].copy()
    test["sales"] = np.nan

    all_dates = pd.date_range(start_ts, test["date"].max(), freq="D")
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    n_days = len(all_dates)

    store_ids = sorted(stores["store_nbr"].unique().tolist())
    families = sorted(train["family"].unique().tolist())
    n_stores = len(store_ids)
    n_fams = len(families)
    s_to_i = {s: i for i, s in enumerate(store_ids)}
    f_to_i = {f: i for i, f in enumerate(families)}

    # Dense sales (NaN on test / missing), log_sales (0-filled for history), promo, observed mask
    sales = np.full((n_stores, n_fams, n_days), np.nan, dtype=np.float32)
    promo = np.zeros((n_stores, n_fams, n_days), dtype=np.float32)

    tr_s = train["store_nbr"].map(s_to_i).values
    tr_f = train["family"].map(f_to_i).values
    tr_d = train["date"].map(date_to_idx).values
    sales[tr_s, tr_f, tr_d] = np.maximum(0.0, train["sales"].values.astype(np.float32))
    promo[tr_s, tr_f, tr_d] = np.log1p(np.maximum(0.0, train["onpromotion"].values.astype(np.float32)))

    te_s = test["store_nbr"].map(s_to_i).values
    te_f = test["family"].map(f_to_i).values
    te_d = test["date"].map(date_to_idx).values
    promo[te_s, te_f, te_d] = np.log1p(np.maximum(0.0, test["onpromotion"].values.astype(np.float32)))

    observed = np.isfinite(sales).astype(np.float32)
    log_sales = np.log1p(np.nan_to_num(sales, nan=0.0)).astype(np.float32)

    # Store transactions (n_stores, n_days)
    tx = np.zeros((n_stores, n_days), dtype=np.float32)
    tx_sub = transactions[transactions["date"] >= start_ts]
    if len(tx_sub) > 0:
        tx_s = tx_sub["store_nbr"].map(s_to_i).values
        tx_d = tx_sub["date"].map(date_to_idx).values
        valid_tx = pd.notna(tx_s) & pd.notna(tx_d)
        tx[tx_s[valid_tx].astype(int), tx_d[valid_tx].astype(int)] = np.log1p(
            np.maximum(0.0, tx_sub["transactions"].values[valid_tx].astype(np.float32))
        )
    # Normalize transactions per store using pre-test mean/std
    test_start_idx = date_to_idx[TEST_START]
    tx_mean = tx[:, :test_start_idx].mean(axis=1, keepdims=True)
    tx_std = tx[:, :test_start_idx].std(axis=1, keepdims=True) + 1e-4
    tx_norm = ((tx - tx_mean) / tx_std).astype(np.float32)

    # Oil (n_days, 2): normalized level & 28d diff
    oil_df = pd.DataFrame({"date": all_dates}).merge(oil, on="date", how="left").sort_values("date")
    oil_val = oil_df["dcoilwtico"].interpolate(method="linear").bfill().ffill().values.astype(np.float32)
    oil_norm = ((oil_val - oil_val[:test_start_idx].mean()) / (oil_val[:test_start_idx].std() + 1e-4)).astype(np.float32)
    oil_diff28 = np.zeros_like(oil_norm)
    oil_diff28[28:] = oil_norm[28:] - oil_norm[:-28]

    # Holidays (n_stores, n_days)
    h = holidays[holidays["transferred"] == False].copy()  # noqa: E712
    hol_mat = np.zeros((n_stores, n_days), dtype=np.float32)
    nat_dates = set(h[(h["locale"] == "National") & (h["type"].isin(["Holiday", "Transfer", "Additional", "Bridge"]))]["date"])
    for d in nat_dates:
        if d in date_to_idx:
            hol_mat[:, date_to_idx[d]] = 1.0
    st_meta = stores.set_index("store_nbr")
    for s_idx, s_nbr in enumerate(store_ids):
        city = st_meta.at[s_nbr, "city"]
        state = st_meta.at[s_nbr, "state"]
        loc_d = h[((h["locale"] == "Local") & (h["locale_name"] == city)) | ((h["locale"] == "Regional") & (h["locale_name"] == state))]
        for d in loc_d["date"]:
            if d in date_to_idx:
                hol_mat[s_idx, date_to_idx[d]] = 1.0

    # Calendar arrays (n_days,)
    dow = all_dates.dayofweek.values
    day = all_dates.day.values
    doy = all_dates.dayofyear.values
    is_month_end = all_dates.is_month_end
    is_payday = ((day == 15) | is_month_end).astype(np.float32)
    days_in_m = all_dates.days_in_month.values
    days_to_pay = np.where(day <= 15, 15 - day, days_in_m - day).astype(np.float32) / 15.0
    dow_sin = np.sin(2.0 * np.pi * dow / 7.0).astype(np.float32)
    dow_cos = np.cos(2.0 * np.pi * dow / 7.0).astype(np.float32)
    doy_sin = np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32)
    doy_cos = np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32)

    # Static categoricals per store: city, state, type, cluster
    city_codes = pd.Categorical(st_meta.loc[store_ids, "city"]).codes.astype(np.int64)
    state_codes = pd.Categorical(st_meta.loc[store_ids, "state"]).codes.astype(np.int64)
    type_codes = pd.Categorical(st_meta.loc[store_ids, "type"]).codes.astype(np.int64)
    cluster_codes = pd.Categorical(st_meta.loc[store_ids, "cluster"]).codes.astype(np.int64)
    static_store = np.stack([city_codes, state_codes, type_codes, cluster_codes], axis=-1)  # (S, 4)

    return {
        "all_dates": all_dates,
        "date_to_idx": date_to_idx,
        "store_ids": store_ids,
        "families": families,
        "s_to_i": s_to_i,
        "f_to_i": f_to_i,
        "n_stores": n_stores,
        "n_fams": n_fams,
        "sales": sales,
        "log_sales": log_sales,
        "observed": observed,
        "promo": promo,
        "tx_norm": tx_norm,
        "oil_norm": oil_norm,
        "oil_diff28": oil_diff28,
        "hol_mat": hol_mat,
        "is_payday": is_payday,
        "days_to_pay": days_to_pay,
        "dow_sin": dow_sin,
        "dow_cos": dow_cos,
        "doy_sin": doy_sin,
        "doy_cos": doy_cos,
        "static_store": static_store,
    }


def _build_origin_sample(
    data: dict[str, Any],
    origin_idx: int,
    lookback: int,
    horizon: int,
    anchor_decay: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build (feats[F, S, D], target[F, S, H], anchor[F, S, H], valid[F, S]) for one origin."""
    S, F = data["n_stores"], data["n_fams"]
    log_s = data["log_sales"]
    obs = data["observed"]
    promo = data["promo"]

    # History slice [origin - lookback, origin)
    h_start = origin_idx - lookback
    hist_y = log_s[:, :, h_start:origin_idx]       # (S, F, L)
    hist_p = promo[:, :, h_start:origin_idx]       # (S, F, L)
    hist_o = obs[:, :, h_start:origin_idx]         # (S, F, L)

    # Future slice [origin, origin + H)
    f_end = origin_idx + horizon
    fut_p = promo[:, :, origin_idx:f_end]          # (S, F, H)
    fut_y = log_s[:, :, origin_idx:f_end]          # (S, F, H)
    fut_valid = (obs[:, :, origin_idx:f_end].sum(axis=-1) == horizon).astype(np.float32)  # (S, F)

    # Recency-weighted same-DOW anchor (S, F, H)
    anchor = np.zeros((S, F, horizon), dtype=np.float32)
    n_weeks = lookback // 7
    w_wk = np.array([anchor_decay ** k for k in range(n_weeks)], dtype=np.float32)
    for h_step in range(horizon):
        # Match same DOW from history
        lags = [origin_idx - 7 * (k + 1) + (h_step % 7) for k in range(n_weeks)]
        # Ensure strictly < origin_idx
        lags = [lg - 7 if lg >= origin_idx else lg for lg in lags]
        vals = np.stack([log_s[:, :, lg] for lg in lags], axis=-1)  # (S, F, W)
        msk = np.stack([obs[:, :, lg] for lg in lags], axis=-1)
        ws = (msk * w_wk[None, None, :]).sum(axis=-1)
        fallback = hist_y[:, :, -28:].mean(axis=-1)
        anchor[:, :, h_step] = np.where(ws > 0, (vals * msk * w_wk[None, None, :]).sum(axis=-1) / np.maximum(ws, 1e-6), fallback)

    # Summary statistics over history (S, F, 10)
    mean_7 = hist_y[:, :, -7:].mean(axis=-1)
    mean_14 = hist_y[:, :, -14:].mean(axis=-1)
    mean_28 = hist_y[:, :, -28:].mean(axis=-1)
    mean_56 = hist_y.mean(axis=-1)
    std_28 = hist_y[:, :, -28:].std(axis=-1)
    zero_28 = (hist_y[:, :, -28:] <= 0.0).mean(axis=-1).astype(np.float32)
    zero_56 = (hist_y <= 0.0).mean(axis=-1).astype(np.float32)
    trend_7_28 = mean_7 - mean_28
    trend_14_56 = mean_14 - mean_56
    p_mean_28 = hist_p[:, :, -28:].mean(axis=-1)
    summary = np.stack(
        [mean_7, mean_14, mean_28, mean_56, std_28, zero_28, zero_56, trend_7_28, trend_14_56, p_mean_28],
        axis=-1,
    )

    # Active-gated future promo (blocks dead-series Aug 16 glitch!)
    fut_p_gated = fut_p * (1.0 - zero_28[:, :, None])
    fut_p_diff = fut_p - p_mean_28[:, :, None]

    # YoY lag_364, lag_357, yoy_slope for each future step (S, F, H)
    yoy_364 = log_s[:, :, origin_idx - 364 : f_end - 364] if origin_idx >= 364 else np.zeros((S, F, horizon), dtype=np.float32)
    yoy_357 = log_s[:, :, origin_idx - 357 : f_end - 357] if origin_idx >= 357 else np.zeros((S, F, horizon), dtype=np.float32)
    yoy_slope = yoy_357 - yoy_364

    # Future calendar & holiday & oil (S, F, H)
    hol_f = np.broadcast_to(data["hol_mat"][:, None, origin_idx:f_end], (S, F, horizon))
    pay_f = np.broadcast_to(data["is_payday"][None, None, origin_idx:f_end], (S, F, horizon))
    d2p_f = np.broadcast_to(data["days_to_pay"][None, None, origin_idx:f_end], (S, F, horizon))
    dsin_f = np.broadcast_to(data["dow_sin"][None, None, origin_idx:f_end], (S, F, horizon))
    dcos_f = np.broadcast_to(data["dow_cos"][None, None, origin_idx:f_end], (S, F, horizon))
    ysin_f = np.broadcast_to(data["doy_sin"][None, None, origin_idx:f_end], (S, F, horizon))
    ycos_f = np.broadcast_to(data["doy_cos"][None, None, origin_idx:f_end], (S, F, horizon))
    oil_f = np.broadcast_to(data["oil_norm"][None, None, origin_idx:f_end], (S, F, horizon))
    oild_f = np.broadcast_to(data["oil_diff28"][None, None, origin_idx:f_end], (S, F, horizon))

    # Recent 14 days of sales, promo, obs, and store transactions
    rec_y = hist_y[:, :, -14:]
    rec_p = hist_p[:, :, -14:]
    rec_o = hist_o[:, :, -14:]
    rec_tx = np.broadcast_to(data["tx_norm"][:, None, origin_idx - 14 : origin_idx], (S, F, 14))

    # Concatenate all per-series features -> (S, F, feat_dim)
    feats_sf = np.concatenate(
        [
            anchor,
            fut_p,
            fut_p_gated,
            fut_p_diff,
            yoy_364,
            yoy_slope,
            hol_f,
            pay_f,
            d2p_f,
            dsin_f,
            dcos_f,
            ysin_f,
            ycos_f,
            oil_f,
            oild_f,
            summary,
            rec_y,
            rec_p,
            rec_o,
            rec_tx,
        ],
        axis=-1,
    ).astype(np.float32)

    # Transpose to (F, S, ...) so each batch element is 1 family with 54 store tokens!
    return (
        feats_sf.transpose(1, 0, 2),
        fut_y.transpose(1, 0, 2),
        anchor.transpose(1, 0, 2),
        fut_valid.T,
    )


def _make_model(n_stores: int, n_fams: int, static_cards: list[int], feat_dim: int, cfg: dict[str, Any]):
    import torch
    from torch import nn

    d_model = int(cfg.get("d_model", 192))
    n_heads = int(cfg.get("attn_heads", 6))
    attn_layers = int(cfg.get("attn_layers", 3))
    dropout = float(cfg.get("dropout", 0.15))
    horizon = int(cfg.get("horizon", HORIZON))

    class CrossStoreTransformerV2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.store_emb = nn.Embedding(n_stores, 12)
            self.fam_emb = nn.Embedding(n_fams, 12)
            self.st_embs = nn.ModuleList([nn.Embedding(c, 4) for c in static_cards])
            in_dim = feat_dim + 24 + 4 * len(static_cards)

            self.proj = nn.Sequential(
                nn.Linear(in_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=attn_layers)
            self.head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Dropout(dropout),
                nn.Linear(d_model, horizon),
            )

        def forward(self, x, s_ids, f_ids, st_cat):
            parts = [x, self.store_emb(s_ids), self.fam_emb(f_ids)]
            for idx, emb in enumerate(self.st_embs):
                parts.append(emb(st_cat[:, :, idx]))
            h = self.proj(torch.cat(parts, dim=-1))
            h = self.encoder(h)
            return self.head(h)

    return CrossStoreTransformerV2()


def _fit_one_cutoff(
    data: dict[str, Any],
    cutoff_ts: pd.Timestamp,
    cfg: dict[str, Any],
    seeds: list[int],
    fast: bool,
) -> np.ndarray:
    """Train multi-seed CrossStoreTransformerV2 strictly before cutoff_ts and predict [cutoff, cutoff+16)."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    lookback = int(cfg.get("lookback", 56))
    horizon = int(cfg.get("horizon", HORIZON))
    train_days = 120 if fast else int(cfg.get("train_days", 450))
    stride = 4 if fast else int(cfg.get("stride", 1))
    anchor_decay = float(cfg.get("anchor_decay", 0.55))
    recency_hl = float(cfg.get("recency_half_life_days", 180.0))
    epochs = 4 if fast else int(cfg.get("epochs", 22))
    batch_size = int(cfg.get("batch_size", 64))
    lr = float(cfg.get("learning_rate", 0.0012))
    weight_decay = float(cfg.get("weight_decay", 2e-4))
    zero_win = int(cfg.get("zero_window_days", 28))

    d2i = data["date_to_idx"]
    cutoff_idx = d2i[cutoff_ts]
    # Latest training origin whose full 16-day target ends strictly before cutoff_ts
    max_origin = cutoff_idx - horizon
    min_origin = max(365, max_origin - train_days)
    all_dates = data["all_dates"]

    S, F = data["n_stores"], data["n_fams"]
    store_grid = np.broadcast_to(np.arange(S, dtype=np.int64)[None, :], (F, S)).copy()
    fam_grid = np.broadcast_to(np.arange(F, dtype=np.int64)[:, None], (F, S)).copy()
    st_grid = np.broadcast_to(data["static_store"][None, :, :], (F, S, 4)).copy()
    static_cards = [int(data["static_store"][:, i].max()) + 1 for i in range(4)]

    feat_list, y_list, anc_list, msk_list, w_list = [], [], [], [], []
    s_list, f_list, st_list = [], [], []

    for orig_idx in range(min_origin, max_origin + 1, stride):
        orig_dt = all_dates[orig_idx]
        end_dt = all_dates[orig_idx + horizon - 1]
        # Exclude earthquake window and Jan 1 store closures
        if not (end_dt < EARTHQUAKE_START or orig_dt > EARTHQUAKE_END):
            continue
        if any((all_dates[orig_idx + k].month == 1 and all_dates[orig_idx + k].day == 1) for k in range(horizon)):
            continue

        feats, target, anchor, valid = _build_origin_sample(data, orig_idx, lookback, horizon, anchor_decay)
        if not valid.any():
            continue
        age_days = max(0.0, float(cutoff_idx - orig_idx))
        w_val = float(0.5 ** (age_days / recency_hl)) if recency_hl > 0 else 1.0

        feat_list.append(feats)
        y_list.append(target)
        anc_list.append(anchor)
        msk_list.append(valid)
        w_list.append(np.full(F, w_val, dtype=np.float32))
        s_list.append(store_grid)
        f_list.append(fam_grid)
        st_list.append(st_grid)

    X = np.concatenate(feat_list, axis=0)
    Y = np.concatenate(y_list, axis=0)
    A = np.concatenate(anc_list, axis=0)
    M = np.concatenate(msk_list, axis=0)
    W = np.concatenate(w_list, axis=0)
    W = (W / float(W.mean())).astype(np.float32)
    S_id = np.concatenate(s_list, axis=0)
    F_id = np.concatenate(f_list, axis=0)
    ST = np.concatenate(st_list, axis=0)

    # Inference features at cutoff_idx
    inf_x, _, inf_a, _ = _build_origin_sample(data, cutoff_idx, lookback, horizon, anchor_decay)
    feat_dim = X.shape[-1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(S_id),
        torch.from_numpy(F_id),
        torch.from_numpy(ST),
        torch.from_numpy(Y),
        torch.from_numpy(A),
        torch.from_numpy(M),
        torch.from_numpy(W),
    )

    inf_x_t = torch.from_numpy(inf_x).to(device)
    inf_s_t = torch.from_numpy(store_grid).to(device)
    inf_f_t = torch.from_numpy(fam_grid).to(device)
    inf_st_t = torch.from_numpy(st_grid).to(device)

    seed_preds = []
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(sd)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
        model = _make_model(S, F, static_cards, feat_dim, cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

        model.train()
        for _ in range(epochs):
            for bx, bs, bf, bst, by, ba, bm, bw in loader:
                bx, bs, bf, bst = bx.to(device), bs.to(device), bf.to(device), bst.to(device)
                by, ba, bm, bw = by.to(device), ba.to(device), bm.to(device), bw.to(device)
                opt.zero_grad(set_to_none=True)
                pred_res = model(bx, bs, bf, bst)
                pred = ba + pred_res
                sq = (pred - by) ** 2
                w_eff = bm[:, :, None] * bw[:, None, None]
                loss = (sq * w_eff).sum() / (w_eff.sum() * horizon + 1e-6)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            p_res = model(inf_x_t, inf_s_t, inf_f_t, inf_st_t).cpu().numpy()
        seed_preds.append(np.clip(inf_a + p_res, 0.0, None))

    pred_fs = np.mean(seed_preds, axis=0)  # (F, S, H)

    # Apply causal trailing zero_window_days mask
    if zero_win > 0:
        hist_win = data["log_sales"][:, :, cutoff_idx - zero_win : cutoff_idx]  # (S, F, W)
        is_zero_sf = (hist_win.sum(axis=-1) <= 0.0).T  # (F, S)
        pred_fs[is_zero_sf, :] = 0.0

    return pred_fs  # (F, S, H) in log1p space


def run_dl_cross_store_v2(
    tables: dict[str, pd.DataFrame],
    n_folds: int,
    fast: bool,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Train CrossStoreTransformerV2 on 4 rolling folds + final test cutoff."""
    import torch

    t0 = time.time()
    use_gpu = bool(torch.cuda.is_available())
    print(f"  [dl_cross_store_v2] Preparing dense spatial tensors (GPU={use_gpu})...")
    data = _prepare_spatial_tensors(tables)
    folds = get_rolling_folds(n_folds=n_folds)

    oof_seeds = [42] if fast else [int(s) for s in cfg.get("oof_seeds", [42, 102])]
    final_seeds = [42] if fast else [int(s) for s in cfg.get("final_seeds", [42, 102, 202, 302, 402])]

    train_df = tables["train"]
    test_df = tables["test"].sort_values("id").reset_index(drop=True)
    s_to_i = data["s_to_i"]
    f_to_i = data["f_to_i"]

    oof_frames: list[pd.DataFrame] = []
    fold_metrics: list[dict[str, Any]] = []

    for fold in folds:
        ft0 = time.time()
        pred_fsh = _fit_one_cutoff(data, fold.val_start, cfg, seeds=oof_seeds, fast=fast)
        val_rows = train_df[(train_df["date"] >= fold.val_start) & (train_df["date"] <= fold.val_end)].copy()
        s_idx = val_rows["store_nbr"].map(s_to_i).values
        f_idx = val_rows["family"].map(f_to_i).values
        h_idx = (val_rows["date"] - fold.val_start).dt.days.values
        y_true = np.log1p(np.maximum(0.0, val_rows["sales"].values.astype(np.float64)))
        y_pred = pred_fsh[f_idx, s_idx, h_idx].astype(np.float64)

        sc = rmsle_log1p(y_true, y_pred)
        print(f"  [dl_cross_store_v2] Fold {fold.fold_id} ({fold.val_start.date()}..{fold.val_end.date()}): RMSLE = {sc:.5f} ({time.time() - ft0:.1f}s)")
        fold_metrics.append({"fold": fold.fold_id, "rmsle": sc})

        part = val_rows[["id", "date", "store_nbr", "family"]].copy()
        part["fold_id"] = fold.fold_id
        part["horizon"] = h_idx + 1
        part["y_true"] = y_true.astype(np.float32)
        part["y_pred"] = y_pred.astype(np.float32)
        oof_frames.append(part)

    # Final 5-seed fit at TEST_START (2017-08-16)
    ft0 = time.time()
    test_fsh = _fit_one_cutoff(data, TEST_START, cfg, seeds=final_seeds, fast=fast)
    ts_idx = test_df["store_nbr"].map(s_to_i).values
    tf_idx = test_df["family"].map(f_to_i).values
    th_idx = (test_df["date"] - TEST_START).dt.days.values
    test_log1p = test_fsh[tf_idx, ts_idx, th_idx].astype(np.float64)
    print(f"  [dl_cross_store_v2] Final {len(final_seeds)}-seed fit done in {time.time() - ft0:.1f}s")

    oof_df = pd.concat(oof_frames, ignore_index=True).sort_values(["fold_id", "date", "store_nbr", "family"]).reset_index(drop=True)
    overall_oof = rmsle_log1p(oof_df["y_true"].values, oof_df["y_pred"].values)
    print(f"==> [dl_cross_store_v2] Overall {n_folds}-Fold OOF RMSLE = {overall_oof:.5f} (total {time.time() - t0:.1f}s)")

    sub_df = pd.DataFrame({
        "id": test_df["id"].astype(int),
        "sales": np.expm1(np.clip(test_log1p, 0.0, None)),
    }).sort_values("id").reset_index(drop=True)

    metrics = {
        "branch": "dl_cross_store_v2",
        "oof_rmsle": overall_oof,
        "folds": fold_metrics,
        "use_gpu": use_gpu,
    }
    return oof_df, sub_df, metrics
