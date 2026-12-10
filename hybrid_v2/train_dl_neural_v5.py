"""Next-gen PyTorch Tabular Neural Architectures (Exact MSE Loss, FP16 AMP, Zero Bias):

1. ``plr_swiglu``: Periodic Numerical Embeddings (PLR, Gorishniy et al. NeurIPS 2022)
   + Entity Embeddings + SwiGLU Residual Blocks. Supports Exact-16 horizons and
   optional Short-Anchor Residual target (``y - ewm_hl7``).
2. ``dcn_v2``: Deep & Cross Network v2 (explicit multiplicative feature crosses
   ``x0 * (W x_l + b) + x_l`` in parallel with a deep SiLU MLP) + Entity Embeddings.

Fixes both weaknesses of ``dl_tabular_v4``:
- Replaces asymmetric ``huber_loss`` (which caused +0.012 upward bias on test)
  with exact weighted ``MSE`` loss (mathematically unbiased for RMSLE!).
- Adds Exact-16 horizon granularity (fixes +0.0076 gap at h=1) and AMP FP16
  for 2x speedup on Kaggle GPU T4 x2.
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
from .train_dl_tabular import _build_matrices


def _make_neural_model(
    arch: str,
    n_num: int,
    cards: list[int],
    cfg: dict[str, Any],
):
    import torch
    from torch import nn

    width = int(cfg.get("width", 320))
    n_blocks = int(cfg.get("n_blocks", 4))
    dropout = float(cfg.get("dropout", 0.15))
    emb_dims = [min(24, max(4, int(round(1.6 * c ** 0.56)))) for c in cards]

    if arch == "plr_swiglu":
        n_freq = int(cfg.get("plr_freqs", 8))
        plr_sigma = float(cfg.get("plr_sigma", 0.5))

        class PLREmbedding(nn.Module):
            """Periodic Linear-ReLU embedding for continuous features (NeurIPS 2022)."""

            def __init__(self) -> None:
                super().__init__()
                self.freqs = nn.Parameter(torch.randn(n_num, n_freq) * plr_sigma)
                self.proj = nn.Linear(n_num * (2 * n_freq + 1), width)

            def forward(self, x):  # noqa: ANN001
                angles = 2.0 * np.pi * x.unsqueeze(-1) * self.freqs.unsqueeze(0)
                periodic = torch.cat([x, torch.sin(angles).flatten(1), torch.cos(angles).flatten(1)], dim=1)
                return torch.nn.functional.silu(self.proj(periodic))

        class SwiGLUBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.norm = nn.LayerNorm(width)
                self.w_gate = nn.Linear(width, width * 2)
                self.drop = nn.Dropout(dropout)
                self.w_out = nn.Linear(width, width)

            def forward(self, x):  # noqa: ANN001
                u, v = self.w_gate(self.norm(x)).chunk(2, dim=-1)
                h = torch.nn.functional.silu(u) * v
                return x + self.w_out(self.drop(h))

        class PLRSwiGLUNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.plr = PLREmbedding()
                self.embs = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(cards, emb_dims)])
                self.cat_proj = nn.Linear(sum(emb_dims), width) if emb_dims else None
                self.fuse = nn.Linear(width * 2 if emb_dims else width, width)
                self.blocks = nn.Sequential(*[SwiGLUBlock() for _ in range(n_blocks)])
                self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

            def forward(self, xn, xc):  # noqa: ANN001
                hn = self.plr(xn)
                if self.cat_proj is not None:
                    hc = torch.cat([e(xc[:, i]) for i, e in enumerate(self.embs)], dim=1)
                    h = self.fuse(torch.cat([hn, torch.nn.functional.silu(self.cat_proj(hc))], dim=1))
                else:
                    h = hn
                return self.head(self.blocks(h)).squeeze(-1)

        return PLRSwiGLUNet()

    if arch == "dcn_v2":
        n_cross = int(cfg.get("n_cross", 4))
        cross_rank = int(cfg.get("cross_rank", 64))

        class LowRankCrossLayer(nn.Module):
            def __init__(self, dim: int) -> None:
                super().__init__()
                self.u = nn.Linear(dim, cross_rank, bias=False)
                self.v = nn.Linear(cross_rank, dim, bias=True)
                self.norm = nn.LayerNorm(dim)

            def forward(self, x0, xl):  # noqa: ANN001
                return self.norm(xl + x0 * self.v(self.u(xl)))

        class DCNv2Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embs = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(cards, emb_dims)])
                in_dim = n_num + sum(emb_dims)
                self.in_norm = nn.LayerNorm(in_dim)
                self.cross_layers = nn.ModuleList([LowRankCrossLayer(in_dim) for _ in range(n_cross)])
                deep = [nn.Linear(in_dim, width), nn.LayerNorm(width), nn.SiLU(), nn.Dropout(dropout)]
                for _ in range(n_blocks - 1):
                    deep += [nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(), nn.Dropout(dropout)]
                self.deep = nn.Sequential(*deep)
                self.head = nn.Sequential(nn.LayerNorm(in_dim + width), nn.Linear(in_dim + width, 1))

            def forward(self, xn, xc):  # noqa: ANN001
                x0 = self.in_norm(torch.cat([xn] + [e(xc[:, i]) for i, e in enumerate(self.embs)], dim=1))
                xl = x0
                for layer in self.cross_layers:
                    xl = layer(x0, xl)
                hd = self.deep(x0)
                return self.head(torch.cat([xl, hd], dim=1)).squeeze(-1)

        return DCNv2Net()

    raise ValueError(f"Unknown neural arch: {arch}")


def _fit_predict_mse(
    arch: str,
    Xn_tr: np.ndarray,
    Xc_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    Xn_val: np.ndarray | None,
    Xc_val: np.ndarray | None,
    y_val: np.ndarray | None,
    base_val: np.ndarray | None,
    Xn_pred: np.ndarray,
    Xc_pred: np.ndarray,
    cards: list[int],
    cfg: dict[str, Any],
    seed: int,
    fixed_epochs: int | None = None,
) -> tuple[np.ndarray, int]:
    import torch

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    model = _make_neural_model(arch, Xn_tr.shape[1], cards, cfg).to(device)
    epochs = fixed_epochs or int(cfg.get("epochs", 12))
    bs = int(cfg.get("batch_size", 4096))
    lr = float(cfg.get("learning_rate", 1.8e-3))
    wd = float(cfg.get("weight_decay", 1e-4))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = max(1, epochs * int(np.ceil(len(y_tr) / bs)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    t_xn = torch.from_numpy(Xn_tr).to(device)
    t_xc = torch.from_numpy(Xc_tr).to(device)
    t_y = torch.from_numpy(y_tr.astype("float32")).to(device)
    t_w = torch.from_numpy(w_tr.astype("float32")).to(device)

    def predict(Xn: np.ndarray, Xc: np.ndarray) -> np.ndarray:
        model.eval()
        out = []
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_cuda):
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
            with torch.amp.autocast("cuda", enabled=use_cuda):
                pred = model(t_xn[idx], t_xc[idx])
                # Exact weighted MSE loss -> mathematically unbiased for RMSLE!
                loss = (t_w[idx] * (pred - t_y[idx]) ** 2).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

        if Xn_val is not None and y_val is not None and fixed_epochs is None:
            pv_raw = predict(Xn_val, Xc_val)
            pv = np.clip((base_val + pv_raw) if base_val is not None else pv_raw, 0.0, None)
            yt = (base_val + y_val) if base_val is not None else y_val
            sc = rmsle_log1p(yt, pv)
            if sc < best_score:
                best_score, best_ep = sc, ep
                best_pred = predict(np.concatenate([Xn_val, Xn_pred]), np.concatenate([Xc_val, Xc_pred]))

    if fixed_epochs is not None or best_pred is None:
        return predict(Xn_pred, Xc_pred), epochs
    return best_pred, best_ep


def run_dl_neural_v5(
    tables: dict[str, pd.DataFrame],
    n_folds: int,
    fast: bool,
    cfg: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    cfg = dict(cfg or {})
    if fast:
        cfg["epochs"] = 2
    arch = str(cfg.get("arch", "plr_swiglu"))
    branch = str(cfg.get("branch", f"dl_{arch}"))
    is_res = bool(cfg.get("is_residual", False))
    res_col = str(cfg.get("residual_col", "ewm_hl7"))
    folds = get_rolling_folds(n_folds=n_folds)
    buckets = [tuple(b) for b in cfg.get("horizon_buckets", [[1, 3, 3], [4, 7, 7], [8, 11, 11], [12, 16, 16]])]
    if fast:
        buckets = buckets[-1:]
    seeds = [42] if fast else list(cfg.get("seeds", [42, 2024]))
    half_life = float(cfg.get("half_life_days", 240.0))
    full_blend = float(cfg.get("full_bag_blend", 0.85))
    keep_from = str(cfg.get("keep_from", "2016-01-01"))
    history_start = str(cfg.get("history_start", "2014-01-01"))
    drop_year = bool(cfg.get("drop_year", False))

    oof_parts, test_parts, bucket_scores = [], [], {}
    for h_lo, h_hi, min_lag in buckets:
        print(f"  [{branch}] bucket h={h_lo}..{h_hi} (min_lag={min_lag}, arch={arch}, res={is_res}, keep={keep_from}, drop_year={drop_year})")
        df, feat_cols, cat_cols = build_feature_table(tables, min_lag=min_lag, history_start=history_start, keep_from=keep_from)
        if drop_year:
            feat_cols = [c for c in feat_cols if c != "year"]
        X_num, X_cat, cards, _ = _build_matrices(df, feat_cols, cat_cols)

        y_all = df["y"].values.astype("float64")
        base_all = np.nan_to_num(df[res_col].values.astype("float64"), nan=0.0) if is_res else None
        test_mask = (df["is_test"] == 1).values
        test_h = (df["date"] - TEST_START).dt.days.values + 1
        te_idx = np.where(test_mask & (test_h >= h_lo) & (test_h <= h_hi))[0]
        base_te = base_all[te_idx] if base_all is not None else None

        fold_test, epochs_used, bucket_oof = [], [], []
        for fold in folds:
            tr_mask = get_clean_train_mask(df, fold.val_start)
            val_mask = ((df["date"] >= fold.val_start) & (df["date"] <= fold.val_end) & (df["is_test"] == 0)).values
            val_h = (df["date"] - fold.val_start).dt.days.values + 1
            val_mask &= (val_h >= h_lo) & (val_h <= h_hi)
            tr_idx, va_idx = np.where(tr_mask)[0], np.where(val_mask)[0]

            mu = np.nanmean(X_num[tr_idx], axis=0)
            sd = np.nanstd(X_num[tr_idx], axis=0) + 1e-6

            def prep(ix: np.ndarray) -> np.ndarray:
                z = (X_num[ix] - mu) / sd
                return np.clip(np.nan_to_num(z, nan=0.0), -6.0, 6.0).astype("float32")

            w_tr = compute_recency_weights(df["date"].iloc[tr_idx], fold.val_start, half_life_days=half_life)
            b_tr = base_all[tr_idx] if base_all is not None else None
            b_va = base_all[va_idx] if base_all is not None else None
            t_tr = (y_all[tr_idx] - b_tr) if b_tr is not None else y_all[tr_idx]
            t_va = (y_all[va_idx] - b_va) if b_va is not None else y_all[va_idx]

            preds_v, preds_t = [], []
            for sd_i in seeds:
                p, ep = _fit_predict_mse(
                    arch, prep(tr_idx), X_cat[tr_idx], t_tr, w_tr,
                    prep(va_idx), X_cat[va_idx], t_va, b_va,
                    prep(te_idx), X_cat[te_idx], cards, cfg, seed=sd_i + fold.fold_id * 10 + h_lo,
                )
                pv_raw, pt_raw = p[: len(va_idx)], p[len(va_idx) :]
                preds_v.append((b_va + pv_raw) if b_va is not None else pv_raw)
                preds_t.append((base_te + pt_raw) if base_te is not None else pt_raw)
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
        print(f"    bucket h={h_lo}..{h_hi} OOF RMSLE = {b_score:.5f} (median_ep={int(np.median(epochs_used))})")
        oof_parts.append(b_oof)

        full_idx = np.where(get_clean_train_mask(df, TEST_START))[0]
        mu = np.nanmean(X_num[full_idx], axis=0)
        sd = np.nanstd(X_num[full_idx], axis=0) + 1e-6

        def prep_f(ix: np.ndarray) -> np.ndarray:
            z = (X_num[ix] - mu) / sd
            return np.clip(np.nan_to_num(z, nan=0.0), -6.0, 6.0).astype("float32")

        w_full = compute_recency_weights(df["date"].iloc[full_idx], TEST_START, half_life_days=half_life)
        b_full = base_all[full_idx] if base_all is not None else None
        t_full = (y_all[full_idx] - b_full) if b_full is not None else y_all[full_idx]
        n_ep = max(3, int(round(np.median(epochs_used))))
        fulls = []
        for sd_i in seeds:
            p_raw, _ = _fit_predict_mse(
                arch, prep_f(full_idx), X_cat[full_idx], t_full, w_full,
                None, None, None, None, prep_f(te_idx), X_cat[te_idx],
                cards, cfg, seed=900 + sd_i + h_lo, fixed_epochs=n_ep,
            )
            fulls.append(np.clip((base_te + p_raw) if base_te is not None else p_raw, 0.0, None))
        final = np.clip(full_blend * np.mean(fulls, axis=0) + (1.0 - full_blend) * np.mean(fold_test, axis=0), 0.0, None)
        test_parts.append(pd.DataFrame({"id": df.iloc[te_idx]["id"].astype(int).values, "sales": np.expm1(final)}))

    oof_df = pd.concat(oof_parts, ignore_index=True).sort_values(["fold_id", "date", "store_nbr", "family"]).reset_index(drop=True)
    sub_df = pd.concat(test_parts, ignore_index=True).sort_values("id").reset_index(drop=True)
    overall = rmsle_log1p(oof_df["y_true"].values, oof_df["y_pred"].values)
    print(f"==> [{branch}] Overall OOF RMSLE = {overall:.5f}")
    return oof_df, sub_df, {"branch": branch, "oof_rmsle": overall, "bucket_scores": bucket_scores}
