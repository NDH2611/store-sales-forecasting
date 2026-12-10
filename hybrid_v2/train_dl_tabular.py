"""Tabular ResNet + Entity Embeddings on the 132 leak-free v4 features (Direct-Horizon buckets).

Why: 21 GBDT branches are >0.98 correlated. A smooth neural learner on the *same*
feature table gives a structurally different error profile for stacking.

Per horizon bucket (h_lo..h_hi, min_lag) we rebuild the feature table with that
min_lag (so there is no lag leakage for any horizon in the bucket), train an
MLP-ResNet with embeddings for every categorical column, and score only rows of
the bucket in each rolling fold. Fully causal, same folds as the other branches.
"""

from __future__ import annotations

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

DEFAULT_BUCKETS = [[1, 3, 3], [4, 7, 7], [8, 11, 11], [12, 16, 16]]


def _build_matrices(
    df: pd.DataFrame, feat_cols: list[str], cat_cols: list[str]
) -> tuple[np.ndarray, np.ndarray, list[int], list[str]]:
    num_cols = [c for c in feat_cols if c not in cat_cols]
    X_num = df[num_cols].to_numpy(dtype="float32", copy=True)
    codes, cards = [], []
    for c in cat_cols:
        cc = df[c].cat.codes.to_numpy(dtype="int64") + 1  # 0 = unknown
        codes.append(cc)
        cards.append(int(df[c].cat.categories.size) + 1)
    X_cat = np.stack(codes, axis=1) if codes else np.zeros((len(df), 0), dtype="int64")
    return X_num, X_cat, cards, num_cols


def _make_net(n_num: int, cards: list[int], width: int, n_blocks: int, dropout: float):
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, width * 2),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(width * 2, width),
            )

        def forward(self, x):  # noqa: ANN001
            return x + self.net(x)

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            dims = [min(24, max(4, int(round(1.6 * c ** 0.56)))) for c in cards]
            self.embs = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(cards, dims)])
            self.inp = nn.Linear(n_num + sum(dims), width)
            self.blocks = nn.Sequential(*[Block() for _ in range(n_blocks)])
            self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

        def forward(self, xn, xc):  # noqa: ANN001
            parts = [xn] + [e(xc[:, i]) for i, e in enumerate(self.embs)]
            h = self.inp(torch.cat(parts, dim=1))
            return self.head(self.blocks(h)).squeeze(-1)

    return Net()


def _fit_predict(
    Xn_tr, Xc_tr, y_tr, w_tr, Xn_val, Xc_val, y_val, Xn_pred, Xc_pred,
    cards, cfg, seed, fixed_epochs=None,
):
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    width = int(cfg.get("width", 256))
    model = _make_net(Xn_tr.shape[1], cards, width, int(cfg.get("n_blocks", 4)), float(cfg.get("dropout", 0.15))).to(device)
    epochs = fixed_epochs or int(cfg.get("epochs", 14))
    bs = int(cfg.get("batch_size", 4096))
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("learning_rate", 2e-3)), weight_decay=float(cfg.get("weight_decay", 1e-4)))
    steps = epochs * int(np.ceil(len(y_tr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(cfg.get("learning_rate", 2e-3)), total_steps=steps, pct_start=0.15)

    t_xn = torch.from_numpy(Xn_tr).to(device)
    t_xc = torch.from_numpy(Xc_tr).to(device)
    t_y = torch.from_numpy(y_tr.astype("float32")).to(device)
    t_w = torch.from_numpy(w_tr.astype("float32")).to(device)

    def predict(Xn, Xc):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(Xn), 16384):
                a = torch.from_numpy(Xn[i : i + 16384]).to(device)
                b = torch.from_numpy(Xc[i : i + 16384]).to(device)
                out.append(model(a, b).float().cpu().numpy())
        return np.concatenate(out).astype("float64")

    best_score, best_ep, best_pred = 1e9, epochs, None
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(t_y), device=device)
        for i in range(0, len(perm), bs):
            idx = perm[i : i + bs]
            opt.zero_grad(set_to_none=True)
            pred = model(t_xn[idx], t_xc[idx])
            loss = (t_w[idx] * torch.nn.functional.huber_loss(pred, t_y[idx], reduction="none", delta=1.0)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
        if Xn_val is not None and fixed_epochs is None:
            pv = np.clip(predict(Xn_val, Xc_val), 0.0, None)
            sc = rmsle_log1p(y_val, pv)
            if sc < best_score:
                best_score, best_ep = sc, ep
                best_pred = predict(np.concatenate([Xn_val, Xn_pred]), np.concatenate([Xc_val, Xc_pred]))
    if fixed_epochs is not None or best_pred is None:
        return predict(Xn_pred, Xc_pred), epochs
    return best_pred, best_ep


def run_dl_tabular(
    tables: dict[str, pd.DataFrame], n_folds: int, fast: bool, cfg: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    cfg = dict(cfg or {})
    if fast:
        cfg["epochs"] = 2
    folds = get_rolling_folds(n_folds=n_folds)
    buckets = [tuple(b) for b in cfg.get("horizon_buckets", DEFAULT_BUCKETS)]
    if fast:
        buckets = buckets[-1:]
    seeds = [42] if fast else list(cfg.get("seeds", [42, 2024, 7]))
    half_life = float(cfg.get("half_life_days", 240.0))
    full_blend = float(cfg.get("full_bag_blend", 0.85))
    keep_from = str(cfg.get("keep_from", "2016-01-01"))
    history_start = str(cfg.get("history_start", "2015-01-01"))

    oof_parts, test_parts, bucket_scores = [], [], {}
    for h_lo, h_hi, min_lag in buckets:
        print(f"  [dl_tabular] bucket h={h_lo}..{h_hi} (min_lag={min_lag})")
        df, feat_cols, cat_cols = build_feature_table(tables, min_lag=min_lag, history_start=history_start, keep_from=keep_from)
        X_num, X_cat, cards, _ = _build_matrices(df, feat_cols, cat_cols)

        test_mask = (df["is_test"] == 1).values
        test_h = (df["date"] - TEST_START).dt.days.values + 1
        te_idx = np.where(test_mask & (test_h >= h_lo) & (test_h <= h_hi))[0]
        fold_test, epochs_used, bucket_oof = [], [], []

        for fold in folds:
            tr_mask = get_clean_train_mask(df, fold.val_start)
            val_mask = ((df["date"] >= fold.val_start) & (df["date"] <= fold.val_end) & (df["is_test"] == 0)).values
            val_h = (df["date"] - fold.val_start).dt.days.values + 1
            val_mask &= (val_h >= h_lo) & (val_h <= h_hi)
            tr_idx, va_idx = np.where(tr_mask)[0], np.where(val_mask)[0]

            mu = np.nanmean(X_num[tr_idx], axis=0)
            sd = np.nanstd(X_num[tr_idx], axis=0) + 1e-6

            def prep(ix):
                z = (X_num[ix] - mu) / sd
                return np.clip(np.nan_to_num(z, nan=0.0), -6.0, 6.0).astype("float32")

            y_all = df["y"].values.astype("float64")
            w_tr = compute_recency_weights(df["date"].iloc[tr_idx], fold.val_start, half_life_days=half_life)
            preds_v, preds_t = [], []
            for sd_i in seeds:
                p, ep = _fit_predict(
                    prep(tr_idx), X_cat[tr_idx], y_all[tr_idx], w_tr,
                    prep(va_idx), X_cat[va_idx], y_all[va_idx],
                    prep(te_idx), X_cat[te_idx], cards, cfg, seed=sd_i + fold.fold_id,
                )
                preds_v.append(p[: len(va_idx)])
                preds_t.append(p[len(va_idx) :])
                epochs_used.append(ep)
            val_p = np.clip(np.mean(preds_v, axis=0), 0.0, None)
            fold_test.append(np.clip(np.mean(preds_t, axis=0), 0.0, None))
            part = df.iloc[va_idx][["id", "date", "store_nbr", "family"]].copy()
            part["fold_id"] = fold.fold_id
            part["horizon"] = (part["date"] - fold.val_start).dt.days + 1
            part["y_true"] = y_all[va_idx].astype("float32")
            part["y_pred"] = val_p.astype("float32")
            bucket_oof.append(part)

        b_oof = pd.concat(bucket_oof, ignore_index=True)
        b_score = rmsle_log1p(b_oof["y_true"].values, b_oof["y_pred"].values)
        bucket_scores[f"h{h_lo}_{h_hi}"] = b_score
        print(f"    bucket h={h_lo}..{h_hi} OOF RMSLE = {b_score:.5f} (median_epoch={int(np.median(epochs_used))})")
        oof_parts.append(b_oof)

        # Full-data fit, fixed epochs = median best epoch
        full_idx = np.where(get_clean_train_mask(df, TEST_START))[0]
        mu = np.nanmean(X_num[full_idx], axis=0)
        sd = np.nanstd(X_num[full_idx], axis=0) + 1e-6
        prep_f = lambda ix: np.clip(np.nan_to_num((X_num[ix] - mu) / sd, nan=0.0), -6.0, 6.0).astype("float32")  # noqa: E731
        w_full = compute_recency_weights(df["date"].iloc[full_idx], TEST_START, half_life_days=half_life)
        n_ep = max(3, int(round(np.median(epochs_used))))
        fulls = []
        for sd_i in seeds:
            p, _ = _fit_predict(
                prep_f(full_idx), X_cat[full_idx], y_all[full_idx], w_full,
                None, None, None, prep_f(te_idx), X_cat[te_idx], cards, cfg, seed=900 + sd_i, fixed_epochs=n_ep,
            )
            fulls.append(np.clip(p, 0.0, None))
        final = np.clip(full_blend * np.mean(fulls, axis=0) + (1 - full_blend) * np.mean(fold_test, axis=0), 0.0, None)
        test_parts.append(pd.DataFrame({"id": df.iloc[te_idx]["id"].astype(int).values, "sales": np.expm1(final)}))

    oof_df = pd.concat(oof_parts, ignore_index=True).sort_values(["fold_id", "date", "store_nbr", "family"]).reset_index(drop=True)
    sub_df = pd.concat(test_parts, ignore_index=True).sort_values("id").reset_index(drop=True)
    overall = rmsle_log1p(oof_df["y_true"].values, oof_df["y_pred"].values)
    print(f"==> [dl_tabular] Overall OOF RMSLE = {overall:.5f}")
    return oof_df, sub_df, {"branch": str(cfg.get("branch", "dl_tabular_v4")), "oof_rmsle": overall, "bucket_scores": bucket_scores}
