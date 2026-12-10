"""Cross-Family and Cross-Store Spatial Transformer models (100% PyTorch DL, leak-free)."""
import numpy as np
import pandas as pd

from .features import origin_dates
from .lstm_features import (
    append_future_holiday,
    append_future_payday,
    append_future_rich_lags,
    compute_log_anchor,
    load_holiday_matrix,
    lstm_base_window,
    zero_sales_mask,
)


def _grid_permutation(panel):
    """Return (order, inv_order, n_stores, n_families) mapping flat groups to (n_stores, n_families)."""
    n_stores = int(panel.store_codes.max()) + 1
    n_families = int(panel.family_codes.max()) + 1
    if len(panel.groups) != n_stores * n_families:
        raise ValueError(
            f"Spatial DL requires full store x family grid, got {len(panel.groups)} != {n_stores}*{n_families}"
        )
    order = np.lexsort((panel.family_codes, panel.store_codes))
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))
    return order, inv_order, n_stores, n_families


def _build_token_features(panel, origin, lookback, horizon, config, holiday_matrix=None):
    """Build compact leak-free per-series token features (n_groups, feat_dim), target, anchor."""
    cfg = config["lstm"]
    hist, future, target = lstm_base_window(panel, origin, lookback, horizon)
    if holiday_matrix is not None:
        future = append_future_holiday(panel, origin, horizon, future, holiday_matrix)
    if bool(cfg.get("use_payday", True)):
        future = append_future_payday(panel, origin, horizon, future)
    future_rich = append_future_rich_lags(panel, origin, lookback, horizon, future)

    # Split rich future into per-step varying features and broadcast 8-dim summary (last 8 channels)
    summary = future_rich[:, 0, -8:]  # (n_groups, 8)
    per_step = future_rich[:, :, :-8].reshape(len(panel.groups), -1)  # (n_groups, horizon * F)

    recent_days = min(14, lookback)
    recent_sales = hist[:, -recent_days:, 0]  # (n_groups, 14)
    recent_promo = hist[:, -recent_days:, 1]  # (n_groups, 14)
    recent_obs = hist[:, -recent_days:, 2]    # (n_groups, 14)

    feats = np.concatenate(
        [per_step, summary, recent_sales, recent_promo, recent_obs], axis=1
    ).astype(np.float32)

    anchor_decay = float(cfg.get("anchor_decay", 0.55))
    anchor = (
        compute_log_anchor(panel, origin, lookback, horizon, decay=anchor_decay)
        if bool(cfg.get("residual_anchor", True))
        else np.zeros((len(panel.groups), horizon), dtype=np.float32)
    )
    return feats, target, anchor


def make_spatial_transformer(panel, config, feat_dim):
    import torch
    from torch import nn

    cfg = config["lstm"]
    d_model = int(cfg.get("d_model", 128))
    n_heads = int(cfg.get("attn_heads", 4))
    attn_layers = int(cfg.get("attn_layers", 2))
    dropout = float(cfg.get("dropout", 0.1))
    horizon = int(config["horizon"])
    use_static_emb = bool(cfg.get("static_embeddings", True))

    extra_static_dims = []
    if use_static_emb:
        for i, name in enumerate(panel.static_names):
            if name in ("store_nbr", "family"):
                continue
            card = int(panel.static[:, i].max()) + 1
            extra_static_dims.append((i, card, 4))

    class SpatialTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.store = nn.Embedding(int(panel.store_codes.max()) + 1, 8)
            self.family = nn.Embedding(int(panel.family_codes.max()) + 1, 8)
            self.extra_indices = [idx for idx, _, _ in extra_static_dims]
            self.extra_embs = nn.ModuleList(
                [nn.Embedding(card, dim) for _, card, dim in extra_static_dims]
            )
            static_dim = 16 + sum(dim for _, _, dim in extra_static_dims)

            self.token_proj = nn.Sequential(
                nn.Linear(feat_dim + static_dim, d_model),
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
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=attn_layers)
            self.head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Dropout(dropout),
                nn.Linear(d_model, horizon),
            )

        def forward(self, feats, store_ids, family_ids, static_cat=None):
            # feats: (B, T, feat_dim), store_ids/family_ids: (B, T)
            parts = [feats, self.store(store_ids), self.family(family_ids)]
            if self.extra_indices:
                for col_pos, emb in enumerate(self.extra_embs):
                    parts.append(emb(static_cat[:, :, col_pos]))
            x = self.token_proj(torch.cat(parts, dim=-1))
            x = self.transformer(x)
            return self.head(x)  # (B, T, horizon)

    return SpatialTransformer()


def fit_spatial_dl(panel, cutoff, config, output):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    cfg = config["lstm"]
    mode = str(cfg["encoder_type"]).lower()
    if mode not in {"cross_family", "cross_store"}:
        raise ValueError(f"Unsupported spatial mode: {mode}")

    order, inv_order, n_stores, n_families = _grid_permutation(panel)
    use_holiday = bool(cfg.get("use_holiday", True))
    holiday_matrix = None
    if use_holiday:
        if panel.data_dir is None:
            raise ValueError("panel.data_dir is required when lstm.use_holiday is True")
        holiday_matrix = load_holiday_matrix(panel.data_dir, panel)

    use_static_emb = bool(cfg.get("static_embeddings", True))
    extra_cols = [
        i for i, name in enumerate(panel.static_names) if name not in ("store_nbr", "family")
    ]
    extra_static = (
        panel.static[:, extra_cols].astype(np.int64)[order].reshape(n_stores, n_families, -1)
        if (use_static_emb and extra_cols)
        else None
    )
    store_grid = panel.store_codes[order].reshape(n_stores, n_families)
    family_grid = panel.family_codes[order].reshape(n_stores, n_families)

    if mode == "cross_store":
        # Transpose so axis 0 = family (33), axis 1 = store tokens (54)
        store_grid = store_grid.T.copy()
        family_grid = family_grid.T.copy()
        if extra_static is not None:
            extra_static = extra_static.transpose(1, 0, 2).copy()

    def _to_spatial(arr):
        g = arr[order].reshape(n_stores, n_families, -1)
        if mode == "cross_store":
            g = g.transpose(1, 0, 2)
        return g

    origins = origin_dates(panel, cutoff, config)
    recency_hl = float(cfg.get("recency_half_life_days", 180.0))
    cutoff_ts = pd.Timestamp(cutoff)

    feat_list, y_list, mask_list, anchor_list, w_list = [], [], [], [], []
    store_list, fam_list, static_list = [], [], []

    for origin in origins:
        feats, target, anchor = _build_token_features(
            panel, origin, config["lookback"], config["horizon"], config, holiday_matrix
        )
        valid = np.isfinite(target).all(axis=1).astype(np.float32)
        if not valid.any():
            continue
        f_g = _to_spatial(feats)
        t_g = _to_spatial(np.log1p(np.maximum(0.0, np.nan_to_num(target, nan=0.0)))).astype(
            np.float32
        )
        a_g = _to_spatial(anchor).astype(np.float32)
        m_g = _to_spatial(valid[:, None]).squeeze(-1).astype(np.float32)  # (B0, T)

        b0 = f_g.shape[0]
        age_days = max(0.0, float((cutoff_ts - pd.Timestamp(origin)).days))
        w_val = float(0.5 ** (age_days / recency_hl)) if recency_hl > 0 else 1.0

        feat_list.append(f_g)
        y_list.append(t_g)
        mask_list.append(m_g)
        anchor_list.append(a_g)
        w_list.append(np.full(b0, w_val, dtype=np.float32))
        store_list.append(store_grid)
        fam_list.append(family_grid)
        if extra_static is not None:
            static_list.append(extra_static)

    if not feat_list:
        raise ValueError("No complete training windows for spatial DL")

    X_feat = np.concatenate(feat_list, axis=0)
    Y_log = np.concatenate(y_list, axis=0)
    M_valid = np.concatenate(mask_list, axis=0)
    A_log = np.concatenate(anchor_list, axis=0)
    W_rec = np.concatenate(w_list, axis=0)
    W_rec = (W_rec / float(W_rec.mean())).astype(np.float32)
    S_ids = np.concatenate(store_list, axis=0)
    F_ids = np.concatenate(fam_list, axis=0)

    tensors = [
        torch.from_numpy(X_feat),
        torch.from_numpy(S_ids),
        torch.from_numpy(F_ids),
        torch.from_numpy(Y_log),
        torch.from_numpy(M_valid),
        torch.from_numpy(A_log),
        torch.from_numpy(W_rec),
    ]
    has_static = extra_static is not None
    if has_static:
        tensors.append(torch.from_numpy(np.concatenate(static_list, axis=0)))

    dataset = TensorDataset(*tensors)
    feat_dim = X_feat.shape[-1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = int(cfg.get("batch_size", 64))
    epochs = int(cfg.get("epochs", 18))
    lr = float(cfg.get("learning_rate", 0.0015))
    weight_decay = float(cfg.get("weight_decay", 1e-4))
    raw_seeds = cfg.get("seeds")
    seeds = [int(s) for s in raw_seeds] if raw_seeds else [int(config["seed"])]

    # Inference tensors at cutoff
    inf_feats, _, inf_anchor = _build_token_features(
        panel, cutoff, config["lookback"], config["horizon"], config, holiday_matrix
    )
    inf_f_t = torch.from_numpy(_to_spatial(inf_feats))
    inf_s_t = torch.from_numpy(store_grid)
    inf_fam_t = torch.from_numpy(family_grid)
    inf_st_t = torch.from_numpy(extra_static) if has_static else None
    inf_a_t = torch.from_numpy(_to_spatial(inf_anchor).astype(np.float32))

    all_curves = []
    pred_logs = []

    for seed_idx, seed in enumerate(seeds):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
        model = make_spatial_transformer(panel, config, feat_dim).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
            if bool(cfg.get("cosine_lr", True))
            else None
        )

        for epoch in range(epochs):
            model.train()
            total_loss = 0.0
            total_weight = 0.0
            for batch in loader:
                items = [x.to(device) for x in batch]
                b_feat, b_s, b_f, b_y, b_mask, b_anc, b_w = items[:7]
                b_st = items[7] if has_static else None

                optimizer.zero_grad()
                pred = model(b_feat, b_s, b_f, static_cat=b_st) + b_anc
                sq = ((pred - b_y) ** 2).mean(dim=-1)  # (B, T)
                eff_w = b_mask * b_w[:, None]
                denom = eff_w.sum().clamp_min(1.0)
                loss = (sq * eff_w).sum() / denom
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += float(loss.detach()) * float(denom.detach())
                total_weight += float(denom.detach())

            if scheduler is not None:
                scheduler.step()

            row = {
                "epoch": epoch + 1,
                "train_mse_log": total_loss / max(total_weight, 1.0),
                "val_loss": float("nan"),
            }
            if len(seeds) > 1:
                row["seed"] = seed
            all_curves.append(row)
            print(row, flush=True)

        state = model.cpu().state_dict()
        if len(seeds) == 1:
            torch.save(state, output / "lstm.pt")
        else:
            torch.save(state, output / f"lstm_seed{seed}.pt")
            if seed_idx == 0:
                torch.save(state, output / "lstm.pt")

        model.eval()
        with torch.no_grad():
            pred_log = (model(inf_f_t, inf_s_t, inf_fam_t, static_cat=inf_st_t) + inf_a_t).numpy()
        if mode == "cross_store":
            pred_log = pred_log.transpose(1, 0, 2)  # back to (n_stores, n_families, H)
        flat_log = pred_log.reshape(len(panel.groups), config["horizon"])[inv_order]
        pred_logs.append(flat_log.astype(np.float64))

    pd.DataFrame(all_curves).to_csv(output / "learning_curve.csv", index=False)
    blended_log = np.mean(pred_logs, axis=0)
    prediction = np.maximum(0.0, np.expm1(blended_log)).astype(np.float32)

    zero_days = int(cfg.get("zero_window_days", 28))
    if zero_days > 0:
        inactive = zero_sales_mask(panel, cutoff, zero_days)
        prediction[inactive] = 0.0
    return prediction
