"""Leak-free feature engineering and 4-fold rolling CV utilities for hybrid_v2.

All features are strictly causal and respect ``min_lag`` so that there is zero
target or transaction leakage on both the 4 rolling 16-day validation folds and
the 16-day Kaggle test horizon (2017-08-16 .. 2017-08-31).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

EARTHQUAKE_START = pd.Timestamp("2016-04-16")
EARTHQUAKE_END = pd.Timestamp("2016-05-15")
TEST_START = pd.Timestamp("2017-08-16")
TEST_END = pd.Timestamp("2017-08-31")
HORIZON = 16


@dataclass(frozen=True)
class RollingFold:
    fold_id: int
    val_start: pd.Timestamp
    val_end: pd.Timestamp


def get_rolling_folds(n_folds: int = 4, horizon: int = HORIZON) -> list[RollingFold]:
    """Return ``n_folds`` contiguous 16-day validation folds ending 2017-08-15."""
    last_train_date = TEST_START - pd.Timedelta(days=1)
    folds: list[RollingFold] = []
    for idx in range(n_folds):
        val_end = last_train_date - pd.Timedelta(days=idx * horizon)
        val_start = val_end - pd.Timedelta(days=horizon - 1)
        folds.append(RollingFold(fold_id=n_folds - idx, val_start=val_start, val_end=val_end))
    return sorted(folds, key=lambda f: f.fold_id)


def load_raw_tables(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load all raw Store Sales CSV tables."""
    root = Path(data_dir)
    train = pd.read_csv(root / "train.csv", parse_dates=["date"])
    test = pd.read_csv(root / "test.csv", parse_dates=["date"])
    stores = pd.read_csv(root / "stores.csv")
    oil = pd.read_csv(root / "oil.csv", parse_dates=["date"])
    holidays = pd.read_csv(root / "holidays_events.csv", parse_dates=["date"])
    transactions = pd.read_csv(root / "transactions.csv", parse_dates=["date"])
    return {
        "train": train,
        "test": test,
        "stores": stores,
        "oil": oil,
        "holidays": holidays,
        "transactions": transactions,
    }


def _build_oil_features(oil: pd.DataFrame, all_dates: pd.DatetimeIndex) -> pd.DataFrame:
    df = pd.DataFrame({"date": all_dates}).merge(oil, on="date", how="left").sort_values("date")
    df["dcoilwtico"] = df["dcoilwtico"].interpolate(method="linear").bfill().ffill()
    df["oil_ma7"] = df["dcoilwtico"].rolling(7, min_periods=1).mean()
    df["oil_ma28"] = df["dcoilwtico"].rolling(28, min_periods=1).mean()
    df["oil_diff7"] = df["dcoilwtico"] - df["dcoilwtico"].shift(7).bfill()
    df["oil_diff28"] = df["dcoilwtico"] - df["dcoilwtico"].shift(28).bfill()
    df["oil_ratio_28"] = df["dcoilwtico"] / (df["oil_ma28"] + 1e-6)
    return df.astype({c: "float32" for c in df.columns if c != "date"})


def _build_holiday_features(
    holidays: pd.DataFrame, stores: pd.DataFrame, all_dates: pd.DatetimeIndex
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (national_by_date, regional_by_date_state, local_by_date_city)."""
    h = holidays.copy()
    h = h[h["transferred"] == False].copy()  # noqa: E712

    nat = h[h["locale"] == "National"]
    nat_df = pd.DataFrame({"date": all_dates})
    nat_df["is_nat_holiday"] = nat_df["date"].isin(nat[nat["type"].isin(["Holiday", "Transfer", "Additional", "Bridge"])]["date"]).astype("int8")
    nat_df["is_nat_event"] = nat_df["date"].isin(nat[nat["type"] == "Event"]["date"]).astype("int8")
    nat_df["is_workday"] = nat_df["date"].isin(nat[nat["type"] == "Work Day"]["date"]).astype("int8")
    nat_df["is_bridge"] = nat_df["date"].isin(nat[nat["type"] == "Bridge"]["date"]).astype("int8")
    nat_df["is_additional"] = nat_df["date"].isin(nat[nat["type"] == "Additional"]["date"]).astype("int8")

    # Distance to nearest national holiday (capped at 14 days)
    hol_dates = np.sort(nat_df.loc[nat_df["is_nat_holiday"] == 1, "date"].values)
    if len(hol_dates) > 0:
        d_vals = nat_df["date"].values
        idx_next = np.searchsorted(hol_dates, d_vals, side="left")
        idx_prev = np.clip(idx_next - 1, 0, len(hol_dates) - 1)
        idx_next_c = np.clip(idx_next, 0, len(hol_dates) - 1)
        days_since = (d_vals - hol_dates[idx_prev]).astype("timedelta64[D]").astype("int32")
        days_to = (hol_dates[idx_next_c] - d_vals).astype("timedelta64[D]").astype("int32")
        nat_df["days_since_holiday"] = np.clip(np.where(days_since < 0, 14, days_since), 0, 14).astype("int8")
        nat_df["days_to_holiday"] = np.clip(np.where(days_to < 0, 14, days_to), 0, 14).astype("int8")
    else:
        nat_df["days_since_holiday"] = np.int8(14)
        nat_df["days_to_holiday"] = np.int8(14)

    reg = (
        h[(h["locale"] == "Regional") & (h["type"].isin(["Holiday", "Transfer", "Additional"]))]
        .groupby(["date", "locale_name"], as_index=False)
        .size()
        .rename(columns={"locale_name": "state", "size": "is_reg_holiday"})
    )
    reg["is_reg_holiday"] = (reg["is_reg_holiday"] > 0).astype("int8")

    loc = (
        h[(h["locale"] == "Local") & (h["type"].isin(["Holiday", "Transfer", "Additional"]))]
        .groupby(["date", "locale_name"], as_index=False)
        .size()
        .rename(columns={"locale_name": "city", "size": "is_loc_holiday"})
    )
    loc["is_loc_holiday"] = (loc["is_loc_holiday"] > 0).astype("int8")
    return nat_df, reg, loc


def _build_transaction_features(
    transactions: pd.DataFrame,
    stores: pd.DataFrame,
    all_dates: pd.DatetimeIndex,
    min_lag: int,
) -> pd.DataFrame:
    """Build strictly causal, NaN-cleaned transaction features per (store_nbr, date)."""
    grid = pd.MultiIndex.from_product(
        [sorted(stores["store_nbr"].unique()), all_dates], names=["store_nbr", "date"]
    ).to_frame(index=False)
    df = grid.merge(transactions, on=["store_nbr", "date"], how="left")
    df = df.sort_values(["store_nbr", "date"]).reset_index(drop=True)

    # Zero-fill missing pre-test transactions only on dates where transactions exist globally;
    # keep future test dates as NaN before shifting so there is zero leakage.
    max_tx_date = transactions["date"].max()
    is_hist = df["date"] <= max_tx_date
    df.loc[is_hist, "transactions"] = df.loc[is_hist, "transactions"].fillna(0.0)
    df["log_tx"] = np.log1p(df["transactions"].clip(lower=0))

    g = df.groupby("store_nbr", sort=False)["log_tx"]
    lag_a = max(min_lag, 16)
    df["trans_lag_min"] = g.shift(min_lag).astype("float32")
    df["trans_lag16"] = g.shift(lag_a).astype("float32")
    df["trans_lag21"] = g.shift(max(min_lag, 21)).astype("float32")
    df["trans_lag28"] = g.shift(max(min_lag, 28)).astype("float32")

    shifted = g.shift(min_lag)
    df["trans_roll7_mean"] = shifted.groupby(df["store_nbr"]).transform(lambda s: s.rolling(7, min_periods=1).mean()).astype("float32")
    df["trans_roll28_mean"] = shifted.groupby(df["store_nbr"]).transform(lambda s: s.rolling(28, min_periods=1).mean()).astype("float32")
    df["trans_diff_7_28"] = (df["trans_roll7_mean"] - df["trans_roll28_mean"]).astype("float32")

    # Fill any early NaNs with 0 safely
    tx_cols = [
        "trans_lag_min",
        "trans_lag16",
        "trans_lag21",
        "trans_lag28",
        "trans_roll7_mean",
        "trans_roll28_mean",
        "trans_diff_7_28",
    ]
    df[tx_cols] = df[tx_cols].fillna(0.0).astype("float32")
    return df[["store_nbr", "date"] + tx_cols]


def _build_predicted_transactions(
    transactions: pd.DataFrame,
    stores: pd.DataFrame,
    all_dates: pd.DatetimeIndex,
    nat_df: pd.DataFrame,
    reg_df: pd.DataFrame,
    loc_df: pd.DataFrame,
    oil_df: pd.DataFrame,
    min_lag: int,
) -> pd.DataFrame:
    """Strictly causal auxiliary LightGBM forecasting daily store log1p(transactions)."""
    import lightgbm as lgb
    import os

    grid = pd.MultiIndex.from_product(
        [sorted(stores["store_nbr"].unique()), all_dates], names=["store_nbr", "date"]
    ).to_frame(index=False)
    df = grid.merge(transactions, on=["store_nbr", "date"], how="left")
    df = df.merge(stores[["store_nbr", "city", "state", "type", "cluster"]], on="store_nbr", how="left")
    df = df.merge(nat_df, on="date", how="left")
    df = df.merge(reg_df, on=["date", "state"], how="left")
    df = df.merge(loc_df, on=["date", "city"], how="left")
    df = df.merge(oil_df[["date", "dcoilwtico", "oil_diff28"]], on="date", how="left")
    df["is_reg_holiday"] = df["is_reg_holiday"].fillna(0).astype("int8")
    df["is_loc_holiday"] = df["is_loc_holiday"].fillna(0).astype("int8")
    df = df.sort_values(["store_nbr", "date"]).reset_index(drop=True)

    max_tx_date = transactions["date"].max()
    is_hist = df["date"] <= max_tx_date
    df["y_tx"] = np.log1p(df["transactions"].clip(lower=0)).astype("float32")
    # Closed store-days (NaN or 0 transactions) masked to NaN for lags
    df["y_tx_lag"] = np.where(is_hist & (df["y_tx"].fillna(0.0) <= 0.0), np.nan, df["y_tx"]).astype("float32")

    dt = df["date"].dt
    df["dow"] = dt.dayofweek.astype("int8")
    df["day"] = dt.day.astype("int8")
    df["month"] = dt.month.astype("int8")
    df["is_payday"] = ((df["day"] == 15) | dt.is_month_end).astype("int8")
    df["is_ny"] = ((df["month"] == 1) & (df["day"] == 1)).astype("int8")

    g = df.groupby("store_nbr", sort=False)["y_tx_lag"]
    w1 = int(np.ceil(min_lag / 7.0) * 7)
    for lg in sorted({min_lag, min_lag + 1, w1, w1 + 7, w1 + 14, w1 + 21, 364}):
        df[f"tx_l{lg}"] = g.shift(lg).astype("float32")
    sh = g.shift(min_lag)
    df["tx_rm7"] = sh.groupby(df["store_nbr"]).transform(lambda s: s.rolling(7, min_periods=1).mean()).astype("float32")
    df["tx_rm28"] = sh.groupby(df["store_nbr"]).transform(lambda s: s.rolling(28, min_periods=1).mean()).astype("float32")
    df["tx_ewm7"] = sh.groupby(df["store_nbr"]).transform(lambda s: s.ewm(halflife=7.0, min_periods=1, ignore_na=True).mean()).astype("float32")

    cat_c = ["store_nbr", "city", "state", "type", "cluster"]
    for c in cat_c:
        df[c] = df[c].astype("category")

    excl = {"date", "transactions", "y_tx", "y_tx_lag", "is_ny"}
    fcols = [c for c in df.columns if c not in excl]

    # Chronological strictly causal prediction blocks (zero leakage across folds & test!)
    # Covers 2014..2017 so long-history branches (keep_from=2014/2015) also get causal predictions.
    blocks = [
        (pd.Timestamp("2014-01-01"), pd.Timestamp("2014-07-01")),
        (pd.Timestamp("2014-07-01"), pd.Timestamp("2015-01-01")),
        (pd.Timestamp("2015-01-01"), pd.Timestamp("2015-07-01")),
        (pd.Timestamp("2015-07-01"), pd.Timestamp("2016-01-01")),
        (pd.Timestamp("2016-01-01"), pd.Timestamp("2016-07-01")),
        (pd.Timestamp("2016-07-01"), pd.Timestamp("2017-01-01")),
        (pd.Timestamp("2017-01-01"), pd.Timestamp("2017-06-13")),
        (pd.Timestamp("2017-06-13"), pd.Timestamp("2017-06-29")),
        (pd.Timestamp("2017-06-29"), pd.Timestamp("2017-07-15")),
        (pd.Timestamp("2017-07-15"), pd.Timestamp("2017-07-31")),
        (pd.Timestamp("2017-07-31"), pd.Timestamp("2017-08-16")),
        (pd.Timestamp("2017-08-16"), pd.Timestamp("2017-09-01")),
    ]
    pred_tx = df["tx_ewm7"].fillna(0.0).values.astype("float32").copy()
    clean_base = (
        df["y_tx"].notna()
        & (df["y_tx"] > 0.0)
        & (df["is_ny"] == 0)
        & ~((df["date"] >= EARTHQUAKE_START) & (df["date"] <= EARTHQUAKE_END))
    )
    lgb_p = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 20,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 5.0,
        "seed": 42,
        "num_threads": max(1, os.cpu_count() or 4),
        "verbosity": -1,
    }
    for b_start, b_end in blocks:
        tr_m = (df["date"] < b_start) & clean_base
        pr_m = (df["date"] >= b_start) & (df["date"] < b_end)
        if tr_m.sum() < 500 or pr_m.sum() == 0:
            continue
        dtr = lgb.Dataset(df.loc[tr_m, fcols], label=df.loc[tr_m, "y_tx"].values, categorical_feature=cat_c)
        bst = lgb.train(lgb_p, dtr, num_boost_round=250)
        pred_tx[pr_m.values] = np.clip(bst.predict(df.loc[pr_m, fcols]), 0.0, None).astype("float32")

    out = df[["store_nbr", "date"]].copy()
    out["pred_log_tx"] = pred_tx
    out["pred_tx_vs_28"] = (pred_tx - df["tx_rm28"].fillna(0.0).values).astype("float32")
    return out


def _compute_days_since_nonzero(values: np.ndarray) -> np.ndarray:
    """Vectorized days since last strictly positive sales value (ignores NaN closed days)."""
    out = np.zeros(len(values), dtype=np.float32)
    counter = 0.0
    for i, v in enumerate(values):
        if np.isnan(v):
            # Do not penalize closed store-days (Store 18/25/52) as zero-sales days
            out[i] = counter
        elif v > 0.0:
            counter = 0.0
            out[i] = counter
        else:
            counter += 1.0
            out[i] = counter
    return out


def build_feature_table(
    tables: dict[str, pd.DataFrame],
    min_lag: int = 16,
    history_start: str = "2015-01-01",
    keep_from: str = "2016-01-01",
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build the complete leak-free feature DataFrame for train + test.

    Parameters
    ----------
    tables:
        Output of :func:`load_raw_tables`.
    min_lag:
        Minimum sales/transaction lag allowed (16 for global 16-day models;
        3, 7, 11, 16 for direct horizon-bucket models).
    history_start:
        Earliest date loaded before computing lags (needs ~1 year buffer for ``lag_364``).
    keep_from:
        Earliest date retained in the returned DataFrame after lags are computed.

    Returns
    -------
    df, feature_cols, cat_cols
    """
    train = tables["train"].copy()
    test = tables["test"].copy()
    stores = tables["stores"].copy()

    hist_ts = pd.Timestamp(history_start)
    keep_ts = pd.Timestamp(keep_from)
    train = train[train["date"] >= hist_ts].copy()
    test["sales"] = np.nan

    df = pd.concat([train, test], ignore_index=True)

    # Ensure complete daily calendar grid per (store_nbr, family) so .shift(k) is exact days
    all_dates = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    series_keys = df[["store_nbr", "family"]].drop_duplicates().sort_values(["store_nbr", "family"])
    full_idx = pd.MultiIndex.from_product(
        [series_keys["store_nbr"].unique(), series_keys["family"].unique(), all_dates],
        names=["store_nbr", "family", "date"],
    )
    grid = full_idx.to_frame(index=False)
    df = grid.merge(df, on=["store_nbr", "family", "date"], how="left")
    df["is_test"] = (df["date"] >= TEST_START).astype("int8")
    df["is_missing_day"] = (df["id"].isna() & (df["is_test"] == 0)).astype("int8")

    # Fill Dec 25 missing training rows with 0 sales/promo (stores closed on Christmas)
    df.loc[df["is_missing_day"] == 1, "sales"] = 0.0
    df["onpromotion"] = df["onpromotion"].fillna(0.0).astype("float32")

    # Detect completely closed store-days (entire store sales == 0, e.g. Store 18/25 renovations, Store 52 pre-opening, Jan 1, Dec 25)
    store_day_sum = df.groupby(["store_nbr", "date"], sort=False)["sales"].transform("sum")
    df["is_store_closed"] = ((df["is_test"] == 0) & (store_day_sum <= 0.0)).astype("int8")

    # Raw log1p target (used for clean training rows) and NaN-masked series for lag features
    # Masking closed store-days to NaN prevents Store 18/25/52 lag_364=0 poisoning!
    df["y"] = np.log1p(df["sales"].clip(lower=0)).astype("float32")
    df["y_for_lag"] = np.where(df["is_store_closed"] == 1, np.nan, df["y"]).astype("float32")

    # Merge store metadata
    df = df.merge(stores, on="store_nbr", how="left")

    # Sort strictly by (store_nbr, family, date)
    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

    # Calendar & payday features
    dt = df["date"].dt
    df["dow"] = dt.dayofweek.astype("int8")
    df["day"] = dt.day.astype("int8")
    df["month"] = dt.month.astype("int8")
    df["year"] = dt.year.astype("int16")
    df["dayofyear"] = dt.dayofyear.astype("int16")
    df["weekofyear"] = dt.isocalendar().week.astype("int16").values
    df["is_weekend"] = (df["dow"] >= 5).astype("int8")
    df["is_month_start"] = dt.is_month_start.astype("int8")
    df["is_month_end"] = dt.is_month_end.astype("int8")
    df["is_payday"] = ((df["day"] == 15) | (df["is_month_end"] == 1)).astype("int8")
    days_in_month = dt.days_in_month.astype("int8")
    df["days_to_payday"] = np.where(df["day"] <= 15, 15 - df["day"], days_in_month - df["day"]).astype("int8")
    df["days_since_payday"] = np.where(df["day"] >= 15, df["day"] - 15, df["day"]).astype("int8")
    df["dow_sin"] = np.sin(2.0 * np.pi * df["dow"] / 7.0).astype("float32")
    df["dow_cos"] = np.cos(2.0 * np.pi * df["dow"] / 7.0).astype("float32")
    df["doy_sin"] = np.sin(2.0 * np.pi * df["dayofyear"] / 365.25).astype("float32")
    df["doy_cos"] = np.cos(2.0 * np.pi * df["dayofyear"] / 365.25).astype("float32")
    df["is_new_year"] = ((df["month"] == 1) & (df["day"] == 1)).astype("int8")

    # Oil features
    oil_df = _build_oil_features(tables["oil"], all_dates)
    df = df.merge(oil_df, on="date", how="left")

    # Holiday features
    nat_df, reg_df, loc_df = _build_holiday_features(tables["holidays"], stores, all_dates)
    df = df.merge(nat_df, on="date", how="left")
    df = df.merge(reg_df, on=["date", "state"], how="left")
    df = df.merge(loc_df, on=["date", "city"], how="left")
    df["is_reg_holiday"] = df["is_reg_holiday"].fillna(0).astype("int8")
    df["is_loc_holiday"] = df["is_loc_holiday"].fillna(0).astype("int8")
    df["any_holiday"] = (
        (df["is_nat_holiday"] == 1) | (df["is_reg_holiday"] == 1) | (df["is_loc_holiday"] == 1)
    ).astype("int8")

    # Transaction features (strictly causal with min_lag)
    tx_df = _build_transaction_features(tables["transactions"], stores, all_dates, min_lag=min_lag)
    df = df.merge(tx_df, on=["store_nbr", "date"], how="left")

    # Auxiliary predicted future store transactions (strictly causal chronological LightGBM!)
    pred_tx_df = _build_predicted_transactions(
        tables["transactions"], stores, all_dates, nat_df, reg_df, loc_df, oil_df, min_lag=min_lag
    )
    df = df.merge(pred_tx_df, on=["store_nbr", "date"], how="left")

    # Re-sort after merges
    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

    # Known-future holiday & payday lead/lag windows (captures pre-holiday surge & post-holiday cooldown!)
    g_hol = df.groupby(["store_nbr", "family"], sort=False)["any_holiday"]
    df["any_hol_lag1"] = g_hol.shift(1).fillna(0).astype("int8")
    df["any_hol_lag2"] = g_hol.shift(2).fillna(0).astype("int8")
    df["any_hol_lead1"] = g_hol.shift(-1).fillna(0).astype("int8")
    df["any_hol_lead2"] = g_hol.shift(-2).fillna(0).astype("int8")
    g_pay = df.groupby(["store_nbr", "family"], sort=False)["is_payday"]
    df["payday_lag1"] = g_pay.shift(1).fillna(0).astype("int8")
    df["payday_lead1"] = g_pay.shift(-1).fillna(0).astype("int8")

    # Known-future promotion features (safe to use lead/lag because onpromotion is given for test)
    df["log_promo"] = np.log1p(df["onpromotion"]).astype("float32")
    df["promo_flag"] = (df["onpromotion"] > 0).astype("int8")
    g_promo = df.groupby(["store_nbr", "family"], sort=False)["log_promo"]
    df["promo_lag1"] = g_promo.shift(1).fillna(0.0).astype("float32")
    df["promo_lag7"] = g_promo.shift(7).fillna(0.0).astype("float32")
    # Fill test-boundary lead NaNs (Aug 25..31) with same-DOW promo_lag7 / current log_promo
    # instead of 0.0, preventing a fake promo cliff at the end of the test horizon!
    df["promo_lead1"] = g_promo.shift(-1).fillna(df["log_promo"]).astype("float32")
    df["promo_lead7"] = g_promo.shift(-7).fillna(df["promo_lag7"]).astype("float32")
    df["promo_roll7_mean"] = g_promo.transform(lambda s: s.rolling(7, min_periods=1).mean()).astype("float32")
    df["promo_roll14_sum"] = g_promo.transform(lambda s: s.rolling(14, min_periods=1).sum()).astype("float32")
    df["promo_roll28_mean"] = g_promo.transform(lambda s: s.rolling(28, min_periods=1).mean()).astype("float32")
    df["promo_roll28_std"] = g_promo.transform(lambda s: s.rolling(28, min_periods=2).std()).fillna(0.0).astype("float32")
    df["promo_diff_28"] = (df["log_promo"] - df["promo_roll28_mean"]).astype("float32")
    df["promo_zscore_28"] = np.clip(
        (df["log_promo"] - df["promo_roll28_mean"]) / (df["promo_roll28_std"] + 0.1), -3.0, 5.0
    ).astype("float32")
    df["promo_dow_diff"] = (df["log_promo"] - df["promo_lag7"]).astype("float32")

    # Cross-sectional promo context on same date (known in test!)
    df["family_promo_mean_date"] = df.groupby(["date", "family"], sort=False)["log_promo"].transform("mean").astype("float32")
    df["store_promo_mean_date"] = df.groupby(["date", "store_nbr"], sort=False)["log_promo"].transform("mean").astype("float32")

    # Strictly causal sales lags (all >= min_lag) computed on y_for_lag (closed store-days masked to NaN!)
    # Build lag list dynamically so short-horizon buckets get lag_1/lag_3/lag_7/lag_14 while global gets lag_16+
    base_lags = [min_lag, min_lag + 1, min_lag + 2, 7, 14, 16, 21, 28, 35, 42, 49, 56, 63, 70, 91, 182, 357, 364, 371, 728]
    valid_lags = sorted({lg for lg in base_lags if lg >= min_lag})

    g_y = df.groupby(["store_nbr", "family"], sort=False)["y_for_lag"]
    for lg in valid_lags:
        df[f"lag_{lg}"] = g_y.shift(lg).astype("float32")

    # Rolling statistics & Multi-Alpha EWM anchored at shift(min_lag)
    y_shifted = g_y.shift(min_lag)
    grp_keys = [df["store_nbr"], df["family"]]
    for w in (7, 14, 28, 56, 84):
        df[f"roll_mean_{w}"] = y_shifted.groupby(grp_keys, sort=False).transform(
            lambda s: s.rolling(w, min_periods=1).mean()
        ).astype("float32")
        if w in (7, 28, 56):
            df[f"roll_std_{w}"] = y_shifted.groupby(grp_keys, sort=False).transform(
                lambda s: s.rolling(w, min_periods=2).std()
            ).fillna(0.0).astype("float32")
            df[f"roll_med_{w}"] = y_shifted.groupby(grp_keys, sort=False).transform(
                lambda s: s.rolling(w, min_periods=1).median()
            ).astype("float32")

    # Exponentially weighted moving averages (smooth recent-level trackers)
    for halflife in (3.0, 7.0, 21.0):
        df[f"ewm_hl{int(halflife)}"] = y_shifted.groupby(grp_keys, sort=False).transform(
            lambda s: s.ewm(halflife=halflife, min_periods=1, ignore_na=True).mean()
        ).astype("float32")
    df["ewm_trend_3_21"] = (df["ewm_hl3"] - df["ewm_hl21"]).astype("float32")

    # Strictly causal Store x Family x DOW Target Encoding (expanding & recency EWM shifted by >= ceil(min_lag/7) weeks!)
    wk_shift = int(np.ceil(min_lag / 7.0))
    g_sfd = df.groupby(["store_nbr", "family", "dow"], sort=False)["y_for_lag"]
    sfd_sh = g_sfd.shift(wk_shift)
    df["sf_dow_te_exp"] = sfd_sh.groupby([df["store_nbr"], df["family"], df["dow"]], sort=False).transform(
        lambda s: s.expanding(min_periods=1).mean()
    ).astype("float32")
    df["sf_dow_te_ewm6"] = sfd_sh.groupby([df["store_nbr"], df["family"], df["dow"]], sort=False).transform(
        lambda s: s.ewm(halflife=6.0, min_periods=1, ignore_na=True).mean()
    ).astype("float32")
    df["sf_dow_ratio_ewm_exp"] = (df["sf_dow_te_ewm6"] - df["sf_dow_te_exp"]).astype("float32")

    df["roll_max_28"] = y_shifted.groupby(grp_keys, sort=False).transform(
        lambda s: s.rolling(28, min_periods=1).max()
    ).astype("float32")
    df["roll_min_28"] = y_shifted.groupby(grp_keys, sort=False).transform(
        lambda s: s.rolling(28, min_periods=1).min()
    ).astype("float32")

    # Zero-sales / Croston intermittent-demand indicators (strictly causal; preserve NaN on closed store-days!)
    # Use Cython-native groupby.rolling() (no Python lambda!) so 12,474 DOW groups run in <0.5s.
    is_zero_shifted = pd.Series(
        np.where(np.isnan(y_shifted.values), np.nan, (y_shifted.values <= 0.0).astype("float32")),
        index=df.index,
        dtype="float32",
    )
    g_zero = is_zero_shifted.groupby(grp_keys, sort=False)
    df["zero_rate_14"] = g_zero.rolling(14, min_periods=1).mean().droplevel([0, 1]).fillna(0.0).astype("float32")
    df["zero_rate_28"] = g_zero.rolling(28, min_periods=1).mean().droplevel([0, 1]).fillna(0.0).astype("float32")
    df["zero_rate_56"] = g_zero.rolling(56, min_periods=1).mean().droplevel([0, 1]).fillna(0.0).astype("float32")

    # Same-DOW zero rate over last 8 weeks (captures weekend-only / weekday-only items)
    sfd_is_zero = pd.Series(
        np.where(np.isnan(sfd_sh.values), np.nan, (sfd_sh.values <= 0.0).astype("float32")),
        index=df.index,
        dtype="float32",
    )
    df["zero_rate_dow_8w"] = (
        sfd_is_zero.groupby([df["store_nbr"], df["family"], df["dow"]], sort=False)
        .rolling(8, min_periods=1)
        .mean()
        .droplevel([0, 1, 2])
        .reindex(df.index)
        .fillna(0.0)
        .astype("float32")
    )

    # Croston demand-size estimators: mean of y_for_lag ONLY on strictly positive days
    y_pos_shifted = pd.Series(
        np.where(y_shifted.values > 0.0, y_shifted.values, np.nan),
        index=df.index,
        dtype="float32",
    )
    g_pos = y_pos_shifted.groupby(grp_keys, sort=False)
    df["nonzero_mean_28"] = g_pos.rolling(28, min_periods=1).mean().droplevel([0, 1]).fillna(0.0).astype("float32")
    df["nonzero_mean_56"] = g_pos.rolling(56, min_periods=1).mean().droplevel([0, 1]).fillna(0.0).astype("float32")
    df["croston_expected_28"] = ((1.0 - df["zero_rate_28"]) * df["nonzero_mean_28"]).astype("float32")

    # Days since last non-zero sales (computed on shifted series -> causal)
    n_series = df.groupby(["store_nbr", "family"], sort=False).ngroups
    n_days = len(all_dates)
    if len(df) == n_series * n_days:
        y_mat = y_shifted.values.reshape(n_series, n_days)
        dsnz = np.vstack([_compute_days_since_nonzero(row) for row in y_mat]).reshape(-1)
        df["days_since_nonzero"] = np.clip(dsnz, 0.0, 365.0).astype("float32")
    else:
        df["days_since_nonzero"] = np.float32(0.0)

    # Same-DOW WoW baselines (4-week fast, 8-week stable, and multi-scale hybrid)
    first_wow_lag = int(np.ceil(min_lag / 7.0) * 7)
    wow4_cols = [f"lag_{first_wow_lag + 7 * k}" for k in range(4) if f"lag_{first_wow_lag + 7 * k}" in df.columns]
    wow8_cols = [f"lag_{first_wow_lag + 7 * k}" for k in range(8) if f"lag_{first_wow_lag + 7 * k}" in df.columns]

    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        df["baseline_wow_med4"] = np.nanmedian(df[wow4_cols].values, axis=1).astype("float32")
        df["baseline_wow_med8"] = np.nanmedian(df[wow8_cols].values, axis=1).astype("float32")
        df["baseline_wow_mean4"] = np.nanmean(df[wow4_cols].values, axis=1).astype("float32")

    # Recency-weighted same-DOW baseline
    w_decay = np.array([0.42, 0.28, 0.18, 0.12][: len(wow4_cols)], dtype=np.float32)
    w_decay /= w_decay.sum()
    wow4_vals = df[wow4_cols].values
    valid_mask = ~np.isnan(wow4_vals)
    w_sum = (valid_mask * w_decay[None, :]).sum(axis=1)
    df["baseline_wow_ewm4"] = np.where(
        w_sum > 0,
        np.nansum(wow4_vals * w_decay[None, :], axis=1) / np.maximum(w_sum, 1e-6),
        df["roll_mean_28"].values,
    ).astype("float32")

    # Multi-scale residual anchor: 55% 4w + 30% 8w + 15% YoY lag_364 (handles July->Aug shift!)
    lag364_fill = np.where(np.isnan(df["lag_364"].values), df["baseline_wow_med8"].values, df["lag_364"].values)
    df["baseline_multi"] = (
        0.55 * np.where(np.isnan(df["baseline_wow_med4"].values), df["roll_mean_28"].values, df["baseline_wow_med4"].values)
        + 0.30 * np.where(np.isnan(df["baseline_wow_med8"].values), df["roll_mean_56"].values, df["baseline_wow_med8"].values)
        + 0.15 * np.where(np.isnan(lag364_fill), df["roll_mean_28"].values, lag364_fill)
    ).astype("float32")
    df["baseline_multi"] = df["baseline_multi"].fillna(0.0).astype("float32")

    # Trend & YoY momentum features
    df["trend_7_28"] = (df["roll_mean_7"] - df["roll_mean_28"]).astype("float32")
    df["trend_28_84"] = (df["roll_mean_28"] - df["roll_mean_84"]).astype("float32")
    df["trend_wow4_vs_wow8"] = (df["baseline_wow_med4"] - df["baseline_wow_med8"]).astype("float32")
    df["yoy_diff_wow4"] = (df["baseline_wow_med4"] - df["lag_364"]).astype("float32")
    df["yoy_seasonal_slope"] = (df["lag_357"] - df["lag_364"]).astype("float32")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        df["yoy_roll3w"] = np.nanmean(df[["lag_357", "lag_364", "lag_371"]].values, axis=1).astype("float32")

    # Horizon-matched 1-year & 2-year seasonal jumps (strictly causal: compares lag_364 / lag_728
    # against the exact pre-horizon ewm_hl7 from 1y / 2y ago!). Captures repeating regional/national
    # calendar shifts (e.g. Sierra Back-to-School Aug 16-31 surge & post-Aug-10 Liquor cooldown)
    # and enables clean extrapolation above historical training maxima!
    g_ewm7 = df.groupby(["store_nbr", "family"], sort=False)["ewm_hl7"]
    df["yoy_jump_1y"] = (df["lag_364"] - g_ewm7.shift(364)).astype("float32")
    df["yoy_jump_2y"] = (df["lag_728"] - g_ewm7.shift(728)).astype("float32")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        df["yoy_jump_avg"] = np.nanmean(df[["yoy_jump_1y", "yoy_jump_2y"]].values, axis=1).astype("float32")
    df["state_fam_yoy_jump_1y"] = df.groupby(["date", "state", "family"], sort=False)["yoy_jump_1y"].transform("mean").astype("float32")
    df["state_fam_yoy_jump_2y"] = df.groupby(["date", "state", "family"], sort=False)["yoy_jump_2y"].transform("mean").astype("float32")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        df["state_fam_yoy_jump_avg"] = np.nanmean(
            df[["state_fam_yoy_jump_1y", "state_fam_yoy_jump_2y"]].values, axis=1
        ).astype("float32")
    df["fam_yoy_jump_avg"] = df.groupby(["date", "family"], sort=False)["yoy_jump_avg"].transform("mean").astype("float32")
    df["expected_yoy_level"] = np.clip(
        df["ewm_hl7"].fillna(0.0).values + np.nan_to_num(df["state_fam_yoy_jump_avg"].values, nan=0.0),
        0.0,
        None,
    ).astype("float32")

    df["wow_step_diff"] = (df[f"lag_{first_wow_lag}"] - df[f"lag_{first_wow_lag + 7}"]).astype("float32")
    # Promo gated by active-series probability (prevents promo-glitch explosion on dead series!)
    df["promo_active_gated"] = (df["log_promo"] * (1.0 - df["zero_rate_56"])).astype("float32")

    # Strictly causal (store, family) Promo Elasticity: E[y | promo>0] - E[y | promo==0] up to t - min_lag!
    promo_sh = df.groupby(["store_nbr", "family"], sort=False)["promo_flag"].shift(min_lag).values
    y_sh_v = y_shifted.values
    y_on_p = pd.Series(np.where((~np.isnan(y_sh_v)) & (promo_sh == 1), y_sh_v, np.nan), index=df.index, dtype="float32")
    y_no_p = pd.Series(np.where((~np.isnan(y_sh_v)) & (promo_sh == 0), y_sh_v, np.nan), index=df.index, dtype="float32")
    m_on = y_on_p.groupby(grp_keys, sort=False).expanding(min_periods=3).mean().droplevel([0, 1])
    m_no = y_no_p.groupby(grp_keys, sort=False).expanding(min_periods=3).mean().droplevel([0, 1])
    df["sf_promo_lift"] = np.clip((m_on - m_no).fillna(0.0).values, -1.0, 3.0).astype("float32")
    df["promo_expected_boost"] = (df["sf_promo_lift"] * df["promo_flag"].astype("float32")).astype("float32")

    # Regional (state, family) short-vs-medium acceleration (captures Sierra vs Costa Back-to-School surge!)
    df["state_fam_ewm7"] = df.groupby(["date", "state", "family"], sort=False)["ewm_hl7"].transform("mean").astype("float32")
    state_fam_ewm21 = df.groupby(["date", "state", "family"], sort=False)["ewm_hl21"].transform("mean").astype("float32")
    df["state_fam_accel"] = (df["state_fam_ewm7"] - state_fam_ewm21).astype("float32")

    # Cross-sectional Cluster & Family WoW features (strictly causal: aggregated from lagged columns!)
    df["cluster_fam_wow_med4"] = df.groupby(["date", "cluster", "family"], sort=False)["baseline_wow_med4"].transform("mean").astype("float32")
    df["cluster_fam_lag_w1"] = df.groupby(["date", "cluster", "family"], sort=False)[f"lag_{first_wow_lag}"].transform("mean").astype("float32")
    df["cluster_fam_lag_w2"] = df.groupby(["date", "cluster", "family"], sort=False)[f"lag_{first_wow_lag + 7}"].transform("mean").astype("float32")
    df["cluster_fam_wow_diff"] = (df["cluster_fam_lag_w1"] - df["cluster_fam_lag_w2"]).astype("float32")
    df["store_vs_cluster_fam"] = (df["baseline_wow_med4"] - df["cluster_fam_wow_med4"]).astype("float32")
    df["family_all_wow_med4"] = df.groupby(["date", "family"], sort=False)["baseline_wow_med4"].transform("mean").astype("float32")
    df["family_all_trend"] = df.groupby(["date", "family"], sort=False)["trend_wow4_vs_wow8"].transform("mean").astype("float32")
    df["store_all_roll28"] = df.groupby(["date", "store_nbr"], sort=False)["roll_mean_28"].transform("mean").astype("float32")

    # High-order categorical interaction keys
    df["store_family"] = df["store_nbr"].astype(str) + "_" + df["family"].astype(str)
    df["cluster_fam_dow"] = df["cluster"].astype(str) + "_" + df["family"].astype(str) + "_" + df["dow"].astype(str)
    df["family_dow"] = df["family"].astype(str) + "_" + df["dow"].astype(str)

    # Filter to keep_from and remove artificial Dec 25 rows from training
    df = df[(df["date"] >= keep_ts) & (df["is_missing_day"] == 0)].copy()
    df = df.reset_index(drop=True)

    cat_cols = [
        "store_nbr",
        "family",
        "city",
        "state",
        "type",
        "cluster",
        "store_family",
        "cluster_fam_dow",
        "family_dow",
    ]
    for col in cat_cols:
        df[col] = df[col].astype("category")

    exclude = {"id", "date", "sales", "y", "y_for_lag", "is_test", "is_missing_day", "is_store_closed"}
    feature_cols = [c for c in df.columns if c not in exclude]

    # Ensure no infinities
    num_cols = [c for c in feature_cols if c not in cat_cols]
    for c in num_cols:
        arr = df[c].values
        if np.isinf(arr).any():
            df[c] = np.where(np.isinf(arr), np.nan, arr).astype("float32")

    return df, feature_cols, cat_cols


def compute_recency_weights(
    dates: pd.Series,
    cutoff_date: pd.Timestamp,
    half_life_days: float = 240.0,
) -> np.ndarray:
    """Exponential recency weights decaying with distance from ``cutoff_date``."""
    age_days = np.maximum((cutoff_date - dates).dt.days.values.astype("float64"), 0.0)
    w = np.power(0.5, age_days / half_life_days)
    return (w / np.mean(w)).astype("float32")


def get_clean_train_mask(df: pd.DataFrame, cutoff_date: pd.Timestamp) -> np.ndarray:
    """Return boolean mask of clean training rows strictly before ``cutoff_date``."""
    before = df["date"] < cutoff_date
    not_test = df["is_test"] == 0
    not_eq = ~((df["date"] >= EARTHQUAKE_START) & (df["date"] <= EARTHQUAKE_END))
    not_ny = df["is_new_year"] == 0
    not_closed = (df["is_store_closed"] == 0) if "is_store_closed" in df.columns else True
    return (before & not_test & not_eq & not_ny & not_closed).values


def rmsle_log1p(y_true_log1p: np.ndarray, y_pred_log1p: np.ndarray) -> float:
    """Compute RMSLE directly in log1p space (clipping predictions at 0)."""
    p = np.clip(y_pred_log1p, 0.0, None)
    return float(np.sqrt(np.mean((y_true_log1p - p) ** 2)))
