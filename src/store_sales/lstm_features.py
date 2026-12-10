"""Auxiliary and calendar features for LSTM (leak-free holiday, oil, history DOW, log anchor)."""
from pathlib import Path

import numpy as np
import pandas as pd

from .features import window
from .preprocessing import build_holiday_features, build_oil_features

HOLIDAY_LSTM_COLUMNS = ("is_holiday", "is_work_day")


def lstm_base_window(panel, origin, lookback, horizon):
    """Return (hist, future_6ch, target) using the 6 base LSTM future channels.

    Compatible with both the original 6-channel window() and the expanded 11-channel
    LightGBM window() where promo_now sits at channel index 8.
    """
    hist, future, target = window(panel, origin, lookback, horizon)
    if future.shape[-1] == 11:
        future = np.concatenate([future[:, :, :5], future[:, :, 8:9]], axis=-1).astype("float32")
    return hist, future, target


def merge_holiday_features(frame, holiday_features):
    """Merge selected holiday flags onto frame by (date, store_nbr), verifying row count and order."""
    required = ["date", "store_nbr", *HOLIDAY_LSTM_COLUMNS]
    missing = set(required) - set(holiday_features.columns)
    if missing:
        raise ValueError(f"Missing holiday columns: {sorted(missing)}")

    # Explicitly select ONLY is_holiday and is_work_day; never include is_event.
    selected = holiday_features[required].copy()
    selected["date"] = pd.to_datetime(selected["date"], errors="raise")

    base = frame.copy()
    base["date"] = pd.to_datetime(base["date"], errors="raise")
    expected_len = len(base)
    expected_order = np.arange(expected_len, dtype=np.int64)
    base["_row_order"] = expected_order

    merged = base.merge(
        selected,
        on=["date", "store_nbr"],
        how="left",
        validate="many_to_one",
        sort=False,
    )

    if len(merged) != expected_len:
        raise ValueError(
            f"Holiday merge changed row count: {expected_len} -> {len(merged)}"
        )
    if not np.array_equal(merged["_row_order"].to_numpy(dtype=np.int64), expected_order):
        raise ValueError("Holiday merge changed row order")
    if merged[list(HOLIDAY_LSTM_COLUMNS)].isna().any().any():
        raise ValueError("Missing holiday flags after merge")

    return merged.drop(columns="_row_order")


def load_holiday_matrix(data_dir, panel):
    """Build (n_dates, n_groups, 2) float32 tensor of [is_holiday, is_work_day] aligned to panel."""
    directory = Path(data_dir)
    holidays = pd.read_csv(directory / "holidays_events.csv")
    stores = pd.read_csv(directory / "stores.csv")

    holiday_features = build_holiday_features(
        holidays,
        stores,
        start=panel.dates[0],
        end=panel.dates[-1],
    )

    n_dates = len(panel.dates)
    n_groups = len(panel.groups)
    store_nbrs = panel.groups.get_level_values("store_nbr").to_numpy()
    grid = pd.DataFrame({
        "date": np.repeat(panel.dates.to_numpy(), n_groups),
        "store_nbr": np.tile(store_nbrs, n_dates),
    })

    merged = merge_holiday_features(grid, holiday_features)
    values = merged[list(HOLIDAY_LSTM_COLUMNS)].to_numpy(dtype=np.float32)
    return values.reshape(n_dates, n_groups, len(HOLIDAY_LSTM_COLUMNS))


def append_future_holiday(panel, origin, horizon, future, holiday_matrix):
    """Append future [is_holiday, is_work_day] for t+1..t+horizon to LSTM future tensor."""
    t = panel.position(origin)
    if t + horizon >= len(panel.dates):
        raise ValueError("Insufficient future calendar for holiday features")
    future_holiday = holiday_matrix[t + 1 : t + horizon + 1].transpose(1, 0, 2)
    if not np.isfinite(future_holiday).all():
        raise ValueError("Non-finite future holiday features")
    return np.concatenate([future, future_holiday], axis=-1).astype("float32")


def load_oil_stats(data_dir, cutoff):
    """Load oil.csv and compute train-only (<= cutoff) mean and std for leak-free scaling."""
    oil = pd.read_csv(Path(data_dir) / "oil.csv")
    dates = pd.to_datetime(oil["date"], errors="raise")
    prices = pd.to_numeric(oil["dcoilwtico"], errors="raise")
    observed = prices.loc[dates <= pd.Timestamp(cutoff)].dropna()
    if observed.empty:
        raise ValueError("No observed oil prices on or before cutoff")
    mean = float(observed.mean())
    std = float(observed.std(ddof=0))
    if not np.isfinite(std) or std < 1e-6:
        std = 1.0
    return oil, mean, std


def append_history_oil(panel, origin, lookback, hist, oil_df, oil_mean, oil_std):
    """Append leak-free [oil_price_scaled, oil_still_missing] for t-lookback+1..t to hist."""
    t = panel.position(origin)
    start = panel.dates[t - lookback + 1]
    end = panel.dates[t]
    oil_feat = build_oil_features(oil_df, start=start, end=end, cutoff=origin)
    price = oil_feat["oil_price"].to_numpy(dtype=np.float32)
    missing = oil_feat["oil_still_missing"].to_numpy(dtype=np.float32)
    scaled = np.where(np.isfinite(price), (price - oil_mean) / oil_std, 0.0).astype("float32")
    oil_channels = np.stack([scaled, missing], axis=-1)  # (lookback, 2)
    broadcast = np.broadcast_to(oil_channels[None, :, :], (len(panel.groups), lookback, 2))
    return np.concatenate([hist, broadcast], axis=-1).astype("float32")


def append_history_dow(panel, origin, lookback, hist):
    """Append [dow_sin, dow_cos] for historical dates t-lookback+1..t to hist."""
    t = panel.position(origin)
    hist_dates = panel.dates[t - lookback + 1 : t + 1]
    dow = np.asarray(hist_dates.dayofweek, dtype=np.float32)
    cal = np.stack(
        [np.sin(2.0 * np.pi * dow / 7.0), np.cos(2.0 * np.pi * dow / 7.0)],
        axis=-1,
    )
    broadcast = np.broadcast_to(cal[None, :, :], (len(panel.groups), lookback, 2))
    return np.concatenate([hist, broadcast], axis=-1).astype("float32")


def append_history_doy(panel, origin, lookback, hist):
    """Append [doy_sin, doy_cos] for historical dates t-lookback+1..t to hist."""
    t = panel.position(origin)
    hist_dates = panel.dates[t - lookback + 1 : t + 1]
    doy = np.asarray(hist_dates.dayofyear, dtype=np.float32)
    cal = np.stack(
        [np.sin(2.0 * np.pi * doy / 365.25), np.cos(2.0 * np.pi * doy / 365.25)],
        axis=-1,
    )
    broadcast = np.broadcast_to(cal[None, :, :], (len(panel.groups), lookback, 2))
    return np.concatenate([hist, broadcast], axis=-1).astype("float32")


def compute_log_anchor(panel, origin, lookback, horizon, decay=1.0):
    """Leak-free same-weekday (optionally recency-weighted) mean of observed log1p(sales) <= origin."""
    t = panel.position(origin)
    hist_sales = panel.sales[t - lookback + 1 : t + 1]  # (lookback, n_groups)
    hist_dates = panel.dates[t - lookback + 1 : t + 1]
    hist_dow = np.asarray(hist_dates.dayofweek)
    future_dow = np.asarray(panel.dates[t + 1 : t + horizon + 1].dayofweek)

    valid = np.isfinite(hist_sales)
    log_sales = np.where(valid, np.log1p(np.nan_to_num(hist_sales, nan=0.0)), 0.0)

    # Exponential recency weights by age in weeks (most recent day has age 0 -> weight 1.0)
    age_weeks = np.arange(lookback - 1, -1, -1, dtype=np.float32) / 7.0
    step_weights = (float(decay) ** age_weeks)[:, None]  # (lookback, 1)

    # Fallback: overall weighted observed mean in lookback window per series
    total_w = (valid * step_weights).sum(axis=0)
    fallback = np.divide(
        (log_sales * valid * step_weights).sum(axis=0),
        total_w,
        out=np.zeros(hist_sales.shape[1], dtype=np.float32),
        where=total_w > 0,
    )

    anchor = np.empty((horizon, hist_sales.shape[1]), dtype=np.float32)
    for h, dow in enumerate(future_dow):
        mask = hist_dow == dow
        v_mask = valid[mask]
        w_mask = step_weights[mask]
        w_sum = (v_mask * w_mask).sum(axis=0)
        anchor[h] = np.divide(
            (log_sales[mask] * v_mask * w_mask).sum(axis=0),
            w_sum,
            out=fallback.copy(),
            where=w_sum > 0,
        )
    return anchor.T.astype("float32")


def _payday_channels(dates):
    """Build (len(dates), 2) float32 array of [is_payday, is_post_payday] for Ecuador (15th & month-end)."""
    is_payday = ((dates.day == 15) | dates.is_month_end).astype(np.float32)
    is_post_payday = ((dates.day == 16) | (dates.day == 1)).astype(np.float32)
    return np.stack([is_payday, is_post_payday], axis=-1)


def append_history_payday(panel, origin, lookback, hist):
    """Append [is_payday, is_post_payday] for historical dates t-lookback+1..t to hist."""
    t = panel.position(origin)
    hist_dates = panel.dates[t - lookback + 1 : t + 1]
    channels = _payday_channels(hist_dates)
    broadcast = np.broadcast_to(channels[None, :, :], (len(panel.groups), lookback, 2))
    return np.concatenate([hist, broadcast], axis=-1).astype("float32")


def append_future_payday(panel, origin, horizon, future):
    """Append [is_payday, is_post_payday] for future dates t+1..t+horizon to future."""
    t = panel.position(origin)
    if t + horizon >= len(panel.dates):
        raise ValueError("Insufficient future calendar for payday features")
    future_dates = panel.dates[t + 1 : t + horizon + 1]
    channels = _payday_channels(future_dates)
    broadcast = np.broadcast_to(channels[None, :, :], (len(panel.groups), horizon, 2))
    return np.concatenate([future, broadcast], axis=-1).astype("float32")


def zero_sales_mask(panel, cutoff, recent_days):
    """Return boolean mask (n_groups,) for series observed strictly <= cutoff with all-zero sales in recent_days."""
    if recent_days <= 0:
        return np.zeros(len(panel.groups), dtype=bool)
    t = panel.position(cutoff)
    start = max(0, t - int(recent_days) + 1)
    recent = panel.sales[start : t + 1]  # (window, n_groups)
    observed = np.isfinite(recent)
    has_observed = observed.any(axis=0)
    all_zero = (np.nan_to_num(recent, nan=0.0) == 0.0).all(axis=0)
    return has_observed & all_zero


def load_transactions_matrix(data_dir, panel):
    """Build (tx_log, tx_observed) float32 arrays of shape (n_dates, n_groups) aligned to panel."""
    tx = pd.read_csv(Path(data_dir) / "transactions.csv", parse_dates=["date"])
    if tx.duplicated(["date", "store_nbr"]).any():
        raise ValueError("Duplicate (date, store_nbr) in transactions.csv")
    store_pivot = tx.pivot(index="date", columns="store_nbr", values="transactions").reindex(
        index=panel.dates
    )
    store_nbrs = panel.groups.get_level_values("store_nbr").to_numpy()
    aligned = store_pivot.reindex(columns=store_nbrs).to_numpy(dtype=np.float32)
    observed = np.isfinite(aligned).astype(np.float32)
    tx_log = np.log1p(np.maximum(0.0, np.nan_to_num(aligned, nan=0.0))).astype(np.float32)
    return tx_log, observed


def append_history_transactions(panel, origin, lookback, hist, tx_bundle):
    """Append leak-free [tx_log, tx_observed] for historical dates t-lookback+1..t to hist."""
    tx_log, tx_obs = tx_bundle
    t = panel.position(origin)
    start = t - lookback + 1
    ch_log = tx_log[start : t + 1].T[..., None]  # (n_groups, lookback, 1)
    ch_obs = tx_obs[start : t + 1].T[..., None]
    return np.concatenate([hist, ch_log, ch_obs], axis=-1).astype("float32")


def compute_group_means_matrix(panel):
    """Precompute per-date (n_dates, n_groups, 2) observed [store_mean_log, family_mean_log]."""
    valid = np.isfinite(panel.sales)
    log_sales = np.where(valid, np.log1p(np.maximum(0.0, np.nan_to_num(panel.sales, nan=0.0))), 0.0)
    n_dates, n_groups = panel.sales.shape
    store_mean = np.zeros((n_dates, n_groups), dtype=np.float32)
    family_mean = np.zeros((n_dates, n_groups), dtype=np.float32)

    for code in np.unique(panel.store_codes):
        cols = panel.store_codes == code
        cnt = valid[:, cols].sum(axis=1, keepdims=True)
        mean = np.divide(
            log_sales[:, cols].sum(axis=1, keepdims=True),
            cnt,
            out=np.zeros((n_dates, 1), dtype=np.float32),
            where=cnt > 0,
        )
        store_mean[:, cols] = mean

    for code in np.unique(panel.family_codes):
        cols = panel.family_codes == code
        cnt = valid[:, cols].sum(axis=1, keepdims=True)
        mean = np.divide(
            log_sales[:, cols].sum(axis=1, keepdims=True),
            cnt,
            out=np.zeros((n_dates, 1), dtype=np.float32),
            where=cnt > 0,
        )
        family_mean[:, cols] = mean

    return np.stack([store_mean, family_mean], axis=-1).astype("float32")


def append_history_group_means(panel, origin, lookback, hist, group_means):
    """Append leak-free [store_mean_log, family_mean_log] for t-lookback+1..t to hist."""
    t = panel.position(origin)
    start = t - lookback + 1
    window_means = group_means[start : t + 1].transpose(1, 0, 2)  # (n_groups, lookback, 2)
    return np.concatenate([hist, window_means], axis=-1).astype("float32")


def append_future_lag364(panel, origin, horizon, future):
    """Append leak-free [lag364_log, lag364_obs, lag364_week_mean] for t+1..t+horizon to future."""
    t = panel.position(origin)
    n_groups = len(panel.groups)
    lag_log = np.zeros((n_groups, horizon), dtype=np.float32)
    lag_obs = np.zeros((n_groups, horizon), dtype=np.float32)
    lag_week = np.zeros((n_groups, horizon), dtype=np.float32)

    for h in range(horizon):
        idx = t + (h + 1) - 364
        if 0 <= idx <= t:
            raw = panel.sales[idx]
            valid = np.isfinite(raw)
            lag_obs[:, h] = valid.astype(np.float32)
            lag_log[:, h] = np.where(
                valid, np.log1p(np.maximum(0.0, np.nan_to_num(raw, nan=0.0))), 0.0
            ).astype(np.float32)
            w_start = max(0, idx - 3)
            w_end = min(t + 1, idx + 4)
            w_sales = panel.sales[w_start:w_end]
            w_valid = np.isfinite(w_sales)
            w_log = np.where(
                w_valid, np.log1p(np.maximum(0.0, np.nan_to_num(w_sales, nan=0.0))), 0.0
            )
            cnt = w_valid.sum(axis=0)
            lag_week[:, h] = np.divide(
                w_log.sum(axis=0),
                cnt,
                out=np.zeros(n_groups, dtype=np.float32),
                where=cnt > 0,
            )

    extra = np.stack([lag_log, lag_obs, lag_week], axis=-1)
    return np.concatenate([future, extra], axis=-1).astype("float32")


def append_future_rich_lags(panel, origin, lookback, horizon, future):
    """Append 12 leak-free multi-scale lag/trend/zero/promo-lift channels (<= origin) to future."""
    t = panel.position(origin)
    n_groups = len(panel.groups)
    hist_sales = panel.sales[t - lookback + 1 : t + 1]  # (lookback, n_groups)
    hist_promo = panel.promo[t - lookback + 1 : t + 1]
    hist_dates = panel.dates[t - lookback + 1 : t + 1]
    hist_dow = np.asarray(hist_dates.dayofweek)
    future_dow = np.asarray(panel.dates[t + 1 : t + horizon + 1].dayofweek)

    valid = np.isfinite(hist_sales)
    log_s = np.where(valid, np.log1p(np.maximum(0.0, np.nan_to_num(hist_sales, nan=0.0))), 0.0)
    is_zero = valid & (np.nan_to_num(hist_sales, nan=0.0) == 0.0)

    def _window_mean(arr, mask, days):
        d = min(days, lookback)
        a = arr[-d:]
        m = mask[-d:]
        cnt = m.sum(axis=0)
        return np.divide(
            (a * m).sum(axis=0), cnt, out=np.zeros(n_groups, dtype=np.float32), where=cnt > 0
        )

    mean_7 = _window_mean(log_s, valid, 7)
    mean_14 = _window_mean(log_s, valid, 14)
    mean_28 = _window_mean(log_s, valid, 28)
    mean_56 = _window_mean(log_s, valid, lookback)
    trend_7_28 = mean_7 - mean_28

    d28 = min(28, lookback)
    m28 = valid[-d28:]
    cnt28 = m28.sum(axis=0)
    diff28 = np.where(m28, log_s[-d28:] - mean_28[None, :], 0.0)
    var28 = np.divide(
        (diff28 ** 2).sum(axis=0), cnt28, out=np.zeros(n_groups, dtype=np.float32), where=cnt28 > 0
    )
    std_28 = np.sqrt(np.maximum(0.0, var28)).astype(np.float32)

    zero_7 = _window_mean(is_zero.astype(np.float32), valid, 7)
    zero_28 = _window_mean(is_zero.astype(np.float32), valid, 28)

    promo_valid = np.isfinite(hist_promo)
    log_p = np.where(
        promo_valid, np.log1p(np.maximum(0.0, np.nan_to_num(hist_promo, nan=0.0))), 0.0
    )
    promo_mean_28 = _window_mean(log_p, promo_valid, 28)
    promo_lift = (future[:, :, 5] - promo_mean_28[:, None]).astype(np.float32)

    dow_last1 = np.empty((n_groups, horizon), dtype=np.float32)
    dow_last2 = np.empty((n_groups, horizon), dtype=np.float32)
    dow_last4 = np.empty((n_groups, horizon), dtype=np.float32)

    for h, dow in enumerate(future_dow):
        idx = np.where(hist_dow == dow)[0]
        for k, out_arr in ((1, dow_last1), (2, dow_last2), (4, dow_last4)):
            sel = idx[-k:]
            if len(sel):
                v = valid[sel]
                cnt = v.sum(axis=0)
                out_arr[:, h] = np.divide(
                    (log_s[sel] * v).sum(axis=0), cnt, out=mean_28.copy(), where=cnt > 0
                )
            else:
                out_arr[:, h] = mean_28

    summary = np.stack(
        [mean_7, mean_14, mean_28, mean_56, trend_7_28, std_28, zero_7, zero_28], axis=-1
    ).astype(np.float32)  # (n_groups, 8)
    summary_seq = np.broadcast_to(summary[:, None, :], (n_groups, horizon, 8))
    per_step = np.stack([dow_last1, dow_last2, dow_last4, promo_lift], axis=-1).astype(np.float32)
    return np.concatenate([future, per_step, summary_seq], axis=-1).astype("float32")
