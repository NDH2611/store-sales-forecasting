"""LSTM forecasting model with leak-free inner temporal validation and optional auxiliary features."""
import numpy as np
import pandas as pd

from .features import origin_dates
from .lstm_features import (
    HOLIDAY_LSTM_COLUMNS,
    append_future_holiday,
    append_future_lag364,
    append_future_payday,
    append_future_rich_lags,
    append_history_dow,
    append_history_doy,
    append_history_group_means,
    append_history_oil,
    append_history_payday,
    append_history_transactions,
    compute_group_means_matrix,
    compute_log_anchor,
    load_holiday_matrix,
    load_oil_stats,
    load_transactions_matrix,
    lstm_base_window,
    zero_sales_mask,
)

EARTHQUAKE_START = pd.Timestamp("2016-04-16")
EARTHQUAKE_END = pd.Timestamp("2016-05-15")


def make_lstm(panel, config):
    import torch
    from torch import nn

    cfg = config["lstm"]
    use_holiday = bool(cfg.get("use_holiday", False))
    use_oil = bool(cfg.get("use_oil", False))
    use_payday = bool(cfg.get("use_payday", False))
    use_lag364 = bool(cfg.get("use_lag364", False))
    use_rich_lags = bool(cfg.get("use_rich_lags", False))
    use_transactions = bool(cfg.get("use_transactions", False))
    use_group_means = bool(cfg.get("use_group_means", False))
    history_dow = bool(cfg.get("history_dow", False))
    history_doy = bool(cfg.get("history_doy", False))
    use_static_emb = bool(cfg.get("static_embeddings", False))
    encoder_type = str(cfg.get("encoder_type", "lstm")).lower()
    if encoder_type not in {"lstm", "tcn", "tide", "tft_gru"}:
        raise ValueError(f"Unsupported lstm.encoder_type: {encoder_type}")
    decoder_type = str(cfg.get("decoder_type", "mlp")).lower()
    if decoder_type not in {"mlp", "seq2seq"}:
        raise ValueError(f"Unsupported lstm.decoder_type: {decoder_type}")
    if encoder_type in {"tcn", "tide", "tft_gru"} and decoder_type == "seq2seq":
        raise ValueError(f"encoder_type='{encoder_type}' only supports decoder_type='mlp'")
    bidir_decoder = bool(cfg.get("bidirectional_decoder", False))
    num_layers = int(cfg.get("num_layers", 1))
    dropout = float(cfg.get("dropout", 0.0))
    use_layer_norm = bool(cfg.get("layer_norm", False))

    hist_dim = (
        3
        + (2 if use_oil else 0)
        + (2 if use_transactions else 0)
        + (2 if use_group_means else 0)
        + (2 if history_dow else 0)
        + (2 if history_doy else 0)
        + (2 if use_payday else 0)
    )
    future_dim = (
        6
        + (len(HOLIDAY_LSTM_COLUMNS) if use_holiday else 0)
        + (2 if use_payday else 0)
        + (3 if use_lag364 else 0)
        + (12 if use_rich_lags else 0)
    )

    extra_static_dims = []
    if use_static_emb:
        for i, name in enumerate(panel.static_names):
            if name in ("store_nbr", "family"):
                continue
            card = int(panel.static[:, i].max()) + 1
            extra_static_dims.append((i, card, 4))

    class CausalConvBlock(nn.Module):
        def __init__(self, in_ch, out_ch, kernel_size, dilation, drop):
            super().__init__()
            self.pad = (kernel_size - 1) * dilation
            self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)
            self.norm1 = nn.GroupNorm(1, out_ch)
            self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, dilation=dilation)
            self.norm2 = nn.GroupNorm(1, out_ch)
            self.act = nn.GELU()
            self.drop = nn.Dropout(drop)
            self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

        def forward(self, x):
            h = torch.nn.functional.pad(x, (self.pad, 0))
            h = self.drop(self.act(self.norm1(self.conv1(h))))
            h = torch.nn.functional.pad(h, (self.pad, 0))
            h = self.drop(self.act(self.norm2(self.conv2(h))))
            return self.act(h + self.skip(x))

    class ResMLPBlock(nn.Module):
        def __init__(self, in_dim, hidden_dim, out_dim, drop):
            super().__init__()
            self.fc1 = nn.Linear(in_dim, hidden_dim)
            self.act = nn.GELU()
            self.drop = nn.Dropout(drop)
            self.fc2 = nn.Linear(hidden_dim, out_dim)
            self.norm = nn.LayerNorm(out_dim)
            self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

        def forward(self, x):
            h = self.fc2(self.drop(self.act(self.fc1(x))))
            return self.norm(h + self.skip(x))

    class Forecaster(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder_type = encoder_type
            self.decoder_type = decoder_type
            self.bidir_decoder = bidir_decoder
            self.store = nn.Embedding(int(panel.store_codes.max()) + 1, 8)
            self.family = nn.Embedding(int(panel.family_codes.max()) + 1, 8)
            self.extra_indices = [idx for idx, _, _ in extra_static_dims]
            self.extra_embs = nn.ModuleList(
                [nn.Embedding(card, dim) for _, card, dim in extra_static_dims]
            )
            extra_dim_total = sum(dim for _, _, dim in extra_static_dims)
            static_dim = 16 + extra_dim_total

            hidden = cfg["hidden_size"]
            lstm_dropout = dropout if num_layers > 1 else 0.0
            if encoder_type == "tft_gru":
                d_model = int(cfg.get("d_model", hidden))
                n_heads = int(cfg.get("attn_heads", 4))
                attn_layers = int(cfg.get("attn_layers", 2))
                self.encoder = nn.GRU(
                    hist_dim,
                    hidden,
                    num_layers=num_layers,
                    dropout=lstm_dropout,
                    batch_first=True,
                )
                token_in = future_dim + hidden + static_dim
                self.token_proj = nn.Sequential(
                    nn.Linear(token_in, d_model),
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
                self.horizon_attn = nn.TransformerEncoder(enc_layer, num_layers=attn_layers)
                self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
                self.decoder = None
            elif encoder_type == "tide":
                proj_dim = int(cfg.get("tide_proj_dim", 16))
                dec_dim = int(cfg.get("tide_dec_dim", 16))
                lookback = int(config["lookback"])
                horizon = int(config["horizon"])
                self.future_proj = ResMLPBlock(future_dim, proj_dim * 2, proj_dim, dropout)
                enc_in = lookback * hist_dim + horizon * proj_dim + static_dim
                self.encoder = nn.Sequential(
                    ResMLPBlock(enc_in, hidden, hidden, dropout),
                    ResMLPBlock(hidden, hidden, hidden, dropout),
                )
                self.dense_decoder = ResMLPBlock(hidden, hidden, horizon * dec_dim, dropout)
                temp_hidden = max(32, hidden // 2)
                self.temporal_decoder = nn.Sequential(
                    ResMLPBlock(dec_dim + future_dim, temp_hidden, temp_hidden, dropout),
                    nn.Linear(temp_hidden, 1),
                )
                self.linear_skip = nn.Linear(lookback, horizon)
                nn.init.zeros_(self.linear_skip.weight)
                nn.init.zeros_(self.linear_skip.bias)
                self.decoder = None
                self.head = None
            elif encoder_type == "tcn":
                dilations = cfg.get("tcn_dilations", [1, 2, 4, 8])
                kernel_size = int(cfg.get("tcn_kernel_size", 3))
                blocks = []
                in_ch = hist_dim
                for d in dilations:
                    blocks.append(CausalConvBlock(in_ch, hidden, kernel_size, int(d), dropout))
                    in_ch = hidden
                self.encoder = nn.Sequential(*blocks)
                enc_out_dim = hidden * 2
            else:
                self.encoder = nn.LSTM(
                    hist_dim,
                    hidden,
                    num_layers=num_layers,
                    dropout=lstm_dropout,
                    batch_first=True,
                )
                enc_out_dim = hidden

            if encoder_type not in {"tide", "tft_gru"}:
                if decoder_type == "seq2seq":
                    self.decoder = nn.LSTM(
                        future_dim + static_dim,
                        hidden,
                        num_layers=num_layers,
                        dropout=lstm_dropout,
                        batch_first=True,
                        bidirectional=bidir_decoder,
                    )
                    dec_out_dim = hidden * (2 if bidir_decoder else 1)
                    layers = []
                    if use_layer_norm:
                        layers.append(nn.LayerNorm(dec_out_dim))
                    if dropout > 0.0:
                        layers.append(nn.Dropout(dropout))
                    layers.append(nn.Linear(dec_out_dim, 1))
                    self.head = nn.Sequential(*layers)
                else:
                    self.decoder = None
                    in_features = enc_out_dim + static_dim + future_dim * config["horizon"]
                    layers = [nn.Linear(in_features, hidden)]
                    if use_layer_norm:
                        layers.append(nn.LayerNorm(hidden))
                    layers.append(nn.ReLU())
                    if dropout > 0.0:
                        layers.append(nn.Dropout(dropout))
                    layers.append(nn.Linear(hidden, config["horizon"]))
                    self.head = nn.Sequential(*layers)

        def _static_vector(self, store, family, static_cat=None):
            parts = [self.store(store), self.family(family)]
            if self.extra_indices:
                if static_cat is None:
                    raise ValueError("static_cat is required when static_embeddings=True")
                for col_pos, emb in enumerate(self.extra_embs):
                    parts.append(emb(static_cat[:, col_pos]))
            return torch.cat(parts, dim=1)

        def forward(self, history, future, store, family, static_cat=None):
            static_vec = self._static_vector(store, family, static_cat=static_cat)
            if self.encoder_type == "tft_gru":
                _, hidden = self.encoder(history)
                ctx = torch.cat([hidden[-1], static_vec], dim=1)
                ctx_seq = ctx.unsqueeze(1).expand(-1, future.shape[1], -1)
                tokens = self.token_proj(torch.cat([future, ctx_seq], dim=-1))
                attended = self.horizon_attn(tokens)
                return self.head(attended).squeeze(-1)

            if self.encoder_type == "tide":
                horizon = future.shape[1]
                f_proj = self.future_proj(future)
                enc_in = torch.cat([history.flatten(1), f_proj.flatten(1), static_vec], dim=1)
                enc = self.encoder(enc_in)
                dec = self.dense_decoder(enc).view(history.shape[0], horizon, -1)
                temp_in = torch.cat([dec, future], dim=-1)
                out = self.temporal_decoder(temp_in).squeeze(-1)
                return out + self.linear_skip(history[:, :, 0])

            if self.encoder_type == "tcn":
                feats = self.encoder(history.transpose(1, 2))  # (B, hidden, L)
                enc_vec = torch.cat([feats[:, :, -1], feats.mean(dim=-1)], dim=1)
                inputs = torch.cat([enc_vec, static_vec, future.flatten(1)], dim=1)
                return self.head(inputs)

            _, (hidden, cell) = self.encoder(history)
            if self.decoder_type == "seq2seq":
                horizon = future.shape[1]
                static_seq = static_vec.unsqueeze(1).expand(-1, horizon, -1)
                dec_in = torch.cat([future, static_seq], dim=-1)
                if self.bidir_decoder:
                    h0 = hidden.repeat_interleave(2, dim=0)
                    c0 = cell.repeat_interleave(2, dim=0)
                    dec_out, _ = self.decoder(dec_in, (h0, c0))
                else:
                    dec_out, _ = self.decoder(dec_in, (hidden, cell))
                return self.head(dec_out).squeeze(-1)
            inputs = torch.cat([hidden[-1], static_vec, future.flatten(1)], dim=1)
            return self.head(inputs)

    return Forecaster()


def _extract_extra_static(panel, config):
    if not bool(config["lstm"].get("static_embeddings", False)):
        return None
    cols = [
        i for i, name in enumerate(panel.static_names)
        if name not in ("store_nbr", "family")
    ]
    if not cols:
        return None
    return panel.static[:, cols].astype(np.int64)


def _build_window(
    panel, origin, lookback, horizon, config,
    holiday_matrix=None, oil_bundle=None, tx_bundle=None, group_means=None,
):
    cfg = config["lstm"]
    hist, future, target = lstm_base_window(panel, origin, lookback, horizon)
    if oil_bundle is not None:
        oil_df, oil_mean, oil_std = oil_bundle
        hist = append_history_oil(panel, origin, lookback, hist, oil_df, oil_mean, oil_std)
    if tx_bundle is not None:
        hist = append_history_transactions(panel, origin, lookback, hist, tx_bundle)
    if group_means is not None:
        hist = append_history_group_means(panel, origin, lookback, hist, group_means)
    if bool(cfg.get("history_dow", False)):
        hist = append_history_dow(panel, origin, lookback, hist)
    if bool(cfg.get("history_doy", False)):
        hist = append_history_doy(panel, origin, lookback, hist)
    if bool(cfg.get("use_payday", False)):
        hist = append_history_payday(panel, origin, lookback, hist)
    if holiday_matrix is not None:
        future = append_future_holiday(panel, origin, horizon, future, holiday_matrix)
    if bool(cfg.get("use_payday", False)):
        future = append_future_payday(panel, origin, horizon, future)
    if bool(cfg.get("use_lag364", False)):
        future = append_future_lag364(panel, origin, horizon, future)
    if bool(cfg.get("use_rich_lags", False)):
        future = append_future_rich_lags(panel, origin, lookback, horizon, future)
    anchor_decay = float(cfg.get("anchor_decay", 1.0))
    anchor = (
        compute_log_anchor(panel, origin, lookback, horizon, decay=anchor_decay)
        if bool(cfg.get("residual_anchor", False))
        else None
    )
    return hist, future, target, anchor


def _overlaps_earthquake(origin, horizon):
    """True if target window [origin+1d, origin+horizon] overlaps Ecuador's Apr 2016 earthquake."""
    target_start = pd.Timestamp(origin) + pd.Timedelta(days=1)
    target_end = pd.Timestamp(origin) + pd.Timedelta(days=horizon)
    return target_start <= EARTHQUAKE_END and target_end >= EARTHQUAKE_START


def _collect_windows(
    panel, origins, lookback, horizon, config,
    holiday_matrix=None, oil_bundle=None, tx_bundle=None, group_means=None,
    extra_static=None, cutoff=None, recency_half_life=0.0,
):
    histories, futures, targets, stores, families, statics, anchors, weights = (
        [], [], [], [], [], [], [], []
    )
    use_anchor = bool(config["lstm"].get("residual_anchor", False))
    use_weights = recency_half_life > 0.0 and cutoff is not None
    cutoff_ts = pd.Timestamp(cutoff) if cutoff is not None else None
    for origin in origins:
        hist, future, target, anchor = _build_window(
            panel, origin, lookback, horizon, config,
            holiday_matrix=holiday_matrix,
            oil_bundle=oil_bundle,
            tx_bundle=tx_bundle,
            group_means=group_means,
        )
        valid = np.isfinite(target).all(axis=1)
        if not valid.any():
            continue
        n_valid = int(valid.sum())
        histories.append(hist[valid])
        futures.append(future[valid])
        targets.append(np.log1p(target[valid]))
        stores.append(panel.store_codes[valid])
        families.append(panel.family_codes[valid])
        if extra_static is not None:
            statics.append(extra_static[valid])
        if use_anchor:
            anchors.append(anchor[valid])
        if use_weights:
            age_days = max(0.0, float((cutoff_ts - pd.Timestamp(origin)).days))
            w = float(0.5 ** (age_days / recency_half_life))
            weights.append(np.full(n_valid, w, dtype=np.float32))
    if not histories:
        return None
    out = [np.concatenate(x) for x in [histories, futures, stores, families, targets]]
    out.append(np.concatenate(statics) if extra_static is not None else None)
    out.append(np.concatenate(anchors) if use_anchor else None)
    if use_weights:
        w_arr = np.concatenate(weights)
        w_arr = (w_arr / float(w_arr.mean())).astype(np.float32)
        out.append(w_arr)
    else:
        out.append(None)
    return out


def _split_inner_origins(origins, horizon, use_inner_val=True):
    """Split origins strictly before cutoff: last origin as inner val, prior non-overlapping as train."""
    if not use_inner_val or len(origins) < 2:
        return origins, []
    val_origin = origins[-1]
    gap = pd.Timedelta(days=horizon)
    train_origins = [o for o in origins[:-1] if o + gap <= val_origin]
    if not train_origins:
        return origins, []
    return train_origins, [val_origin]


def _make_dataset_tensors(arrays):
    import torch

    # arrays = [hist, future, store, family, y, extra_static_or_None, anchor_or_None, weights_or_None]
    tensors = [torch.from_numpy(x) for x in arrays[:5]]
    has_static = arrays[5] is not None
    has_anchor = arrays[6] is not None
    has_weights = len(arrays) > 7 and arrays[7] is not None
    if has_static:
        tensors.append(torch.from_numpy(arrays[5]))
    if has_anchor:
        tensors.append(torch.from_numpy(arrays[6]))
    if has_weights:
        tensors.append(torch.from_numpy(arrays[7]))
    return tensors, has_static, has_anchor, has_weights


def _forward_batch(model, batch, device, has_static, has_anchor, has_weights=False):
    items = [x.to(device) for x in batch]
    history, future, store, family, y = items[:5]
    idx = 5
    static_cat = items[idx] if has_static else None
    if has_static:
        idx += 1
    anchor = items[idx] if has_anchor else None
    if has_anchor:
        idx += 1
    sample_w = items[idx] if has_weights else None
    pred = model(history, future, store, family, static_cat=static_cat)
    if anchor is not None:
        pred = pred + anchor
    return pred, y, sample_w


def fit_lstm(panel, cutoff, config, output):
    if str(config["lstm"].get("encoder_type", "lstm")).lower() in {"cross_family", "cross_store"}:
        from .spatial_dl import fit_spatial_dl

        return fit_spatial_dl(panel, cutoff, config, output)

    import torch
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    cfg = config["lstm"]
    use_holiday = bool(cfg.get("use_holiday", False))
    use_oil = bool(cfg.get("use_oil", False))
    use_transactions = bool(cfg.get("use_transactions", False))
    use_group_means = bool(cfg.get("use_group_means", False))

    holiday_matrix = None
    if use_holiday:
        if panel.data_dir is None:
            raise ValueError("panel.data_dir is required when lstm.use_holiday is True")
        holiday_matrix = load_holiday_matrix(panel.data_dir, panel)

    oil_bundle = None
    if use_oil:
        if panel.data_dir is None:
            raise ValueError("panel.data_dir is required when lstm.use_oil is True")
        oil_bundle = load_oil_stats(panel.data_dir, cutoff)

    tx_bundle = None
    if use_transactions:
        if panel.data_dir is None:
            raise ValueError("panel.data_dir is required when lstm.use_transactions is True")
        tx_bundle = load_transactions_matrix(panel.data_dir, panel)

    group_means = compute_group_means_matrix(panel) if use_group_means else None

    extra_static = _extract_extra_static(panel, config)

    origins = origin_dates(panel, cutoff, config)
    use_inner_val = cfg.get("inner_val", True)
    train_origins, val_origins = _split_inner_origins(origins, config["horizon"], use_inner_val)
    if bool(cfg.get("exclude_earthquake", False)):
        filtered = [o for o in train_origins if not _overlaps_earthquake(o, config["horizon"])]
        if filtered:
            train_origins = filtered

    recency_hl = float(cfg.get("recency_half_life_days", 0.0))
    train_arrays = _collect_windows(
        panel, train_origins, config["lookback"], config["horizon"], config,
        holiday_matrix=holiday_matrix, oil_bundle=oil_bundle,
        tx_bundle=tx_bundle, group_means=group_means,
        extra_static=extra_static, cutoff=cutoff, recency_half_life=recency_hl,
    )
    if train_arrays is None or not len(train_arrays[0]):
        raise ValueError("No complete target windows for LSTM")

    val_arrays = (
        _collect_windows(
            panel, val_origins, config["lookback"], config["horizon"], config,
            holiday_matrix=holiday_matrix, oil_bundle=oil_bundle,
            tx_bundle=tx_bundle, group_means=group_means,
            extra_static=extra_static,
        )
        if val_origins
        else None
    )

    train_tensors, has_static, has_anchor, has_weights = _make_dataset_tensors(train_arrays)
    train_dataset = TensorDataset(*train_tensors)

    val_loader = None
    if val_arrays is not None and len(val_arrays[0]):
        val_tensors, _, _, _ = _make_dataset_tensors(val_arrays)
        val_loader = DataLoader(
            TensorDataset(*val_tensors),
            batch_size=cfg["batch_size"],
            shuffle=False,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_decay = float(cfg.get("weight_decay", 0.0))
    raw_seeds = cfg.get("seeds")
    seeds = [int(s) for s in raw_seeds] if raw_seeds else [int(config["seed"])]

    hist_inf, future_inf, _, anchor_inf = _build_window(
        panel, cutoff, config["lookback"], config["horizon"], config,
        holiday_matrix=holiday_matrix, oil_bundle=oil_bundle,
        tx_bundle=tx_bundle, group_means=group_means,
    )
    hist_t = torch.from_numpy(hist_inf)
    future_t = torch.from_numpy(future_inf)
    store_t = torch.from_numpy(panel.store_codes)
    family_t = torch.from_numpy(panel.family_codes)
    static_t = torch.from_numpy(extra_static) if extra_static is not None else None
    anchor_t = torch.from_numpy(anchor_inf) if anchor_inf is not None else None

    all_curves = []
    pred_logs = []
    for seed_idx, seed in enumerate(seeds):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        loader = DataLoader(
            train_dataset,
            batch_size=cfg["batch_size"],
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
        model = make_lstm(panel, config).to(device)
        if weight_decay > 0.0:
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=cfg["learning_rate"], weight_decay=weight_decay
            )
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])

        scheduler = None
        if bool(cfg.get("cosine_lr", False)):
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=cfg["epochs"], eta_min=cfg["learning_rate"] * 0.05
            )

        for epoch in range(cfg["epochs"]):
            model.train()
            total = 0.0
            for batch in loader:
                optimizer.zero_grad()
                pred, y, sample_w = _forward_batch(
                    model, batch, device, has_static, has_anchor, has_weights
                )
                if sample_w is not None:
                    per_sample = torch.nn.functional.mse_loss(pred, y, reduction="none").mean(dim=1)
                    loss = (per_sample * sample_w).mean()
                else:
                    loss = torch.nn.functional.mse_loss(pred, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total += float(loss.detach()) * len(y)
            train_loss = total / len(train_arrays[0])

            if scheduler is not None:
                scheduler.step()

            val_loss = float("nan")
            if val_loader is not None:
                model.eval()
                val_total = 0.0
                with torch.no_grad():
                    for batch in val_loader:
                        pred, y, _ = _forward_batch(model, batch, device, has_static, has_anchor)
                        loss = torch.nn.functional.mse_loss(pred, y)
                        val_total += float(loss.detach()) * len(y)
                val_loss = val_total / len(val_arrays[0])

            row = {"epoch": epoch + 1, "train_mse_log": train_loss, "val_loss": val_loss}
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
            predicted_log = model(
                hist_t, future_t, store_t, family_t, static_cat=static_t
            )
            if anchor_t is not None:
                predicted_log = predicted_log + anchor_t
        pred_logs.append(predicted_log.numpy().astype(np.float64))

    pd.DataFrame(all_curves).to_csv(output / "learning_curve.csv", index=False)
    blended_log = np.mean(pred_logs, axis=0)
    prediction = np.maximum(0.0, np.expm1(blended_log)).astype(np.float32)

    zero_days = int(cfg.get("zero_window_days", 0))
    if zero_days > 0:
        inactive = zero_sales_mask(panel, cutoff, zero_days)
        prediction[inactive] = 0.0
    return prediction
