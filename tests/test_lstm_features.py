import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from store_sales.data import load_panel
from store_sales.lstm import _overlaps_earthquake, fit_lstm, make_lstm
from store_sales.lstm_features import (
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
    merge_holiday_features,
    zero_sales_mask,
)
from store_sales.preprocessing import build_holiday_features

HAS_TORCH = importlib.util.find_spec("torch") is not None


def make_fixture_with_holidays(directory):
    dates = pd.date_range("2016-01-01", periods=160)
    index = pd.MultiIndex.from_product(
        [dates, [1, 2], ["A", "B"]],
        names=["date", "store_nbr", "family"],
    )
    data = index.to_frame(index=False)
    data["id"] = np.arange(len(data))
    data["sales"] = data.date.dt.dayofweek + data.store_nbr * 5.0
    data["onpromotion"] = (data.date.dt.dayofweek == 5).astype(int)
    data.iloc[:-64].to_csv(directory / "train.csv", index=False)
    data.iloc[-64:].drop(columns="sales").to_csv(directory / "test.csv", index=False)

    stores = pd.DataFrame({
        "store_nbr": [1, 2],
        "city": ["X", "Y"],
        "state": ["S", "S"],
        "type": ["A", "B"],
        "cluster": [1, 2],
    })
    stores.to_csv(directory / "stores.csv", index=False)

    holidays = pd.DataFrame(
        [
            ["2016-05-01", "Holiday", "Local", "X", False],
            ["2016-05-02", "Work Day", "National", "Ecuador", False],
            ["2016-05-03", "Event", "National", "Ecuador", False],
        ],
        columns=["date", "type", "locale", "locale_name", "transferred"],
    )
    holidays.to_csv(directory / "holidays_events.csv", index=False)

    oil = pd.DataFrame({
        "date": dates,
        "dcoilwtico": np.linspace(40.0, 55.0, len(dates)),
    })
    oil.loc[0, "dcoilwtico"] = np.nan
    oil.to_csv(directory / "oil.csv", index=False)

    tx_rows = []
    for d in dates[:-16]:
        for s in [1, 2]:
            tx_rows.append({"date": d, "store_nbr": s, "transactions": 100 + s * 50})
    pd.DataFrame(tx_rows).to_csv(directory / "transactions.csv", index=False)


class LstmHolidayFeatureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)
        make_fixture_with_holidays(self.path)
        self.panel = load_panel(self.path)
        self.cutoff = pd.Timestamp("2016-04-30")
        self.base_config = {
            "seed": 42,
            "horizon": 16,
            "lookback": 56,
            "train_days": 90,
            "stride": 16,
            "feature_set": "full",
            "lstm": {
                "hidden_size": 16,
                "epochs": 2,
                "batch_size": 32,
                "learning_rate": 0.01,
                "inner_val": False,
                "use_holiday": False,
            },
        }

    def tearDown(self):
        self.temp.cleanup()

    def test_only_is_holiday_and_is_work_day_no_is_event(self):
        self.assertEqual(HOLIDAY_LSTM_COLUMNS, ("is_holiday", "is_work_day"))
        self.assertNotIn("is_event", HOLIDAY_LSTM_COLUMNS)

        holidays = pd.read_csv(self.path / "holidays_events.csv")
        stores = pd.read_csv(self.path / "stores.csv")
        hf = build_holiday_features(holidays, stores, self.panel.dates[0], self.panel.dates[-1])

        frame = pd.DataFrame({
            "date": [pd.Timestamp("2016-05-03"), pd.Timestamp("2016-05-01"), pd.Timestamp("2016-05-02")],
            "store_nbr": [1, 1, 2],
            "row_tag": [10, 20, 30],
        })
        merged = merge_holiday_features(frame, hf)
        self.assertEqual(len(merged), len(frame))
        self.assertEqual(merged["row_tag"].tolist(), [10, 20, 30])
        self.assertNotIn("is_event", merged.columns)
        # 2016-05-03 is Event -> is_holiday=0, is_work_day=0
        self.assertEqual(merged.loc[0, ["is_holiday", "is_work_day"]].tolist(), [0, 0])
        # 2016-05-01 is Local Holiday in city X (store 1)
        self.assertEqual(merged.loc[1, ["is_holiday", "is_work_day"]].tolist(), [1, 0])
        # 2016-05-02 is National Work Day
        self.assertEqual(merged.loc[2, ["is_holiday", "is_work_day"]].tolist(), [0, 1])

    def test_merge_rejects_duplicate_holiday_keys(self):
        holidays = pd.read_csv(self.path / "holidays_events.csv")
        stores = pd.read_csv(self.path / "stores.csv")
        hf = build_holiday_features(holidays, stores, self.panel.dates[0], self.panel.dates[-1])
        dup_hf = pd.concat([hf, hf.iloc[:1]], ignore_index=True)

        frame = pd.DataFrame({
            "date": [self.panel.dates[0]],
            "store_nbr": [1],
        })
        with self.assertRaises(pd.errors.MergeError):
            merge_holiday_features(frame, dup_hf)

    def test_holiday_matrix_alignment_and_future_concat(self):
        matrix = load_holiday_matrix(self.path, self.panel)
        self.assertEqual(matrix.shape, (len(self.panel.dates), len(self.panel.groups), 2))
        self.assertEqual(matrix.dtype, np.float32)

        _, future, _ = lstm_base_window(self.panel, self.cutoff, 56, 16)
        self.assertEqual(future.shape, (len(self.panel.groups), 16, 6))

        future_hol = append_future_holiday(self.panel, self.cutoff, 16, future, matrix)
        self.assertEqual(future_hol.shape, (len(self.panel.groups), 16, 8))

        # Day +1 after 2016-04-30 is 2016-05-01: Local Holiday in city X (store 1 only)
        store_nbrs = self.panel.groups.get_level_values("store_nbr").to_numpy()
        np.testing.assert_array_equal(
            future_hol[:, 0, 6],
            (store_nbrs == 1).astype(np.float32),
        )
        # Day +2 is 2016-05-02: National Work Day (all stores)
        np.testing.assert_array_equal(
            future_hol[:, 1, 7],
            np.ones(len(self.panel.groups), dtype=np.float32),
        )
        # Day +3 is 2016-05-03: Event only -> both holiday channels must be 0
        np.testing.assert_array_equal(
            future_hol[:, 2, 6:],
            np.zeros((len(self.panel.groups), 2), dtype=np.float32),
        )

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_lstm_input_dim_and_fit_with_and_without_holiday(self):
        cfg_no_hol = {**self.base_config, "lstm": {**self.base_config["lstm"], "use_holiday": False}}
        cfg_hol = {**self.base_config, "lstm": {**self.base_config["lstm"], "use_holiday": True}}

        m_no_hol = make_lstm(self.panel, cfg_no_hol)
        m_hol = make_lstm(self.panel, cfg_hol)
        self.assertEqual(m_no_hol.head[0].in_features, 16 + 16 + 6 * 16)
        self.assertEqual(m_hol.head[0].in_features, 16 + 16 + 8 * 16)

        out1 = self.path / "out_no_hol"
        out2 = self.path / "out_hol"
        out1.mkdir()
        out2.mkdir()

        pred1 = fit_lstm(self.panel, self.cutoff, cfg_no_hol, out1)
        pred2 = fit_lstm(self.panel, self.cutoff, cfg_hol, out2)

        self.assertEqual(pred1.shape, (len(self.panel.groups), 16))
        self.assertEqual(pred2.shape, (len(self.panel.groups), 16))
        self.assertTrue(np.isfinite(pred1).all() and (pred1 >= 0).all())
        self.assertTrue(np.isfinite(pred2).all() and (pred2 >= 0).all())

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_oil_and_anchor_are_leak_free_and_upgraded_lstm_fits(self):
        oil_df, mean1, std1 = load_oil_stats(self.path, self.cutoff)
        hist, _, _ = lstm_base_window(self.panel, self.cutoff, 56, 16)
        hist_oil1 = append_history_oil(self.panel, self.cutoff, 56, hist, oil_df, mean1, std1)
        anchor1 = compute_log_anchor(self.panel, self.cutoff, 56, 16)
        hist_dow = append_history_dow(self.panel, self.cutoff, 56, hist)
        self.assertEqual(hist_oil1.shape, (len(self.panel.groups), 56, 5))
        self.assertEqual(hist_dow.shape, (len(self.panel.groups), 56, 5))
        self.assertEqual(anchor1.shape, (len(self.panel.groups), 16))

        # Mutate future oil (> cutoff) and future sales (> cutoff)
        oil_mut = oil_df.copy()
        oil_mut.loc[pd.to_datetime(oil_mut["date"]) > self.cutoff, "dcoilwtico"] = -99999.0
        oil_mut.to_csv(self.path / "oil.csv", index=False)
        oil_df2, mean2, std2 = load_oil_stats(self.path, self.cutoff)
        self.assertAlmostEqual(mean1, mean2)
        self.assertAlmostEqual(std1, std2)
        hist_oil2 = append_history_oil(self.panel, self.cutoff, 56, hist, oil_df2, mean2, std2)
        np.testing.assert_array_equal(hist_oil1, hist_oil2)

        self.panel.sales[self.panel.position(self.cutoff) + 1 :] = 999999.0
        anchor2 = compute_log_anchor(self.panel, self.cutoff, 56, 16)
        np.testing.assert_array_equal(anchor1, anchor2)

        # Fit full upgraded LSTM config
        cfg_up = {
            **self.base_config,
            "lstm": {
                **self.base_config["lstm"],
                "use_holiday": True,
                "use_oil": True,
                "history_dow": True,
                "static_embeddings": True,
                "residual_anchor": True,
                "num_layers": 2,
                "dropout": 0.1,
                "layer_norm": True,
                "weight_decay": 1e-4,
                "cosine_lr": True,
            },
        }
        out_up = self.path / "out_up"
        out_up.mkdir()
        pred_up = fit_lstm(self.panel, self.cutoff, cfg_up, out_up)
        self.assertEqual(pred_up.shape, (len(self.panel.groups), 16))
        self.assertTrue(np.isfinite(pred_up).all() and (pred_up >= 0).all())

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_payday_zero_mask_and_multiseed_ensemble(self):
        hist, future, _ = lstm_base_window(self.panel, self.cutoff, 56, 16)
        hist_pd = append_history_payday(self.panel, self.cutoff, 56, hist)
        future_pd = append_future_payday(self.panel, self.cutoff, 16, future)
        self.assertEqual(hist_pd.shape, (len(self.panel.groups), 56, 5))
        self.assertEqual(future_pd.shape, (len(self.panel.groups), 16, 8))

        # Cutoff is 2016-04-30 (month-end -> is_payday=1 at last hist step)
        np.testing.assert_array_equal(hist_pd[:, -1, 3], np.ones(len(self.panel.groups), dtype=np.float32))
        # Day +1 is 2016-05-01 (day 1 -> is_post_payday=1)
        np.testing.assert_array_equal(future_pd[:, 0, 7], np.ones(len(self.panel.groups), dtype=np.float32))
        # Day +15 is 2016-05-15 (day 15 -> is_payday=1)
        np.testing.assert_array_equal(future_pd[:, 14, 6], np.ones(len(self.panel.groups), dtype=np.float32))
        # Day +16 is 2016-05-16 (day 16 -> is_post_payday=1)
        np.testing.assert_array_equal(future_pd[:, 15, 7], np.ones(len(self.panel.groups), dtype=np.float32))

        # Make series 0 all-zero in last 28 days <= cutoff, but positive after cutoff (leak check)
        t = self.panel.position(self.cutoff)
        self.panel.sales[t - 27 : t + 1, 0] = 0.0
        self.panel.sales[t + 1 :, 0] = 50.0
        mask = zero_sales_mask(self.panel, self.cutoff, 28)
        self.assertTrue(mask[0])
        self.assertFalse(mask[1:].any())

        cfg_v3 = {
            **self.base_config,
            "lstm": {
                **self.base_config["lstm"],
                "use_holiday": True,
                "use_oil": True,
                "use_payday": True,
                "history_dow": True,
                "static_embeddings": True,
                "residual_anchor": True,
                "layer_norm": True,
                "weight_decay": 1e-4,
                "cosine_lr": True,
                "zero_window_days": 28,
                "seeds": [42, 102],
            },
        }
        out_v3 = self.path / "out_v3"
        out_v3.mkdir()
        pred_v3 = fit_lstm(self.panel, self.cutoff, cfg_v3, out_v3)
        self.assertEqual(pred_v3.shape, (len(self.panel.groups), 16))
        self.assertTrue(np.isfinite(pred_v3).all() and (pred_v3 >= 0).all())
        np.testing.assert_array_equal(pred_v3[0], np.zeros(16, dtype=np.float32))
        self.assertTrue((out_v3 / "lstm.pt").exists())
        self.assertTrue((out_v3 / "lstm_seed42.pt").exists())
        self.assertTrue((out_v3 / "lstm_seed102.pt").exists())
        lc = pd.read_csv(out_v3 / "learning_curve.csv")
        self.assertIn("seed", lc.columns)
        self.assertEqual(len(lc), 4)

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_v4_history_doy_decay_anchor_earthquake_and_recency_weights(self):
        hist, _, _ = lstm_base_window(self.panel, self.cutoff, 56, 16)
        hist_doy = append_history_doy(self.panel, self.cutoff, 56, hist)
        self.assertEqual(hist_doy.shape, (len(self.panel.groups), 56, 5))

        # Earthquake overlap checks (2016-04-16..2016-05-15)
        self.assertTrue(_overlaps_earthquake(pd.Timestamp("2016-04-10"), 16))
        self.assertTrue(_overlaps_earthquake(pd.Timestamp("2016-05-10"), 16))
        self.assertFalse(_overlaps_earthquake(pd.Timestamp("2016-03-20"), 16))
        self.assertFalse(_overlaps_earthquake(pd.Timestamp("2016-05-16"), 16))

        # Decay anchor favors recent higher sales over older lower sales
        t = self.panel.position(self.cutoff)
        self.panel.sales[t - 27 : t - 6, 0] = 1.0
        self.panel.sales[t - 6 : t + 1, 0] = 100.0
        a_equal = compute_log_anchor(self.panel, self.cutoff, 56, 16, decay=1.0)
        a_decay = compute_log_anchor(self.panel, self.cutoff, 56, 16, decay=0.5)
        self.assertTrue((a_decay[0] > a_equal[0]).all())

        cfg_v4 = {
            **self.base_config,
            "lstm": {
                **self.base_config["lstm"],
                "use_holiday": True,
                "use_oil": True,
                "use_payday": True,
                "history_dow": True,
                "history_doy": True,
                "static_embeddings": True,
                "residual_anchor": True,
                "anchor_decay": 0.75,
                "exclude_earthquake": True,
                "recency_half_life_days": 365,
                "layer_norm": True,
                "weight_decay": 1e-4,
                "cosine_lr": True,
                "zero_window_days": 28,
                "seeds": [42, 102],
            },
        }
        out_v4 = self.path / "out_v4"
        out_v4.mkdir()
        pred_v4 = fit_lstm(self.panel, self.cutoff, cfg_v4, out_v4)
        self.assertEqual(pred_v4.shape, (len(self.panel.groups), 16))
        self.assertTrue(np.isfinite(pred_v4).all() and (pred_v4 >= 0).all())

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_v5_seq2seq_transactions_and_group_means_are_leak_free(self):
        tx_bundle = load_transactions_matrix(self.path, self.panel)
        gm = compute_group_means_matrix(self.panel)
        hist, _, _ = lstm_base_window(self.panel, self.cutoff, 56, 16)
        hist_tx1 = append_history_transactions(self.panel, self.cutoff, 56, hist, tx_bundle)
        hist_gm1 = append_history_group_means(self.panel, self.cutoff, 56, hist, gm)
        self.assertEqual(hist_tx1.shape, (len(self.panel.groups), 56, 5))
        self.assertEqual(hist_gm1.shape, (len(self.panel.groups), 56, 5))

        # Mutate future sales (> cutoff) and verify group means in history <= cutoff are unchanged
        self.panel.sales[self.panel.position(self.cutoff) + 1 :] = 999999.0
        gm2 = compute_group_means_matrix(self.panel)
        hist_gm2 = append_history_group_means(self.panel, self.cutoff, 56, hist, gm2)
        np.testing.assert_array_equal(hist_gm1, hist_gm2)

        cfg_v5 = {
            **self.base_config,
            "lstm": {
                **self.base_config["lstm"],
                "decoder_type": "seq2seq",
                "use_holiday": True,
                "use_oil": True,
                "use_payday": True,
                "use_transactions": True,
                "use_group_means": True,
                "history_dow": True,
                "history_doy": True,
                "static_embeddings": True,
                "residual_anchor": True,
                "anchor_decay": 0.75,
                "exclude_earthquake": True,
                "recency_half_life_days": 365,
                "layer_norm": True,
                "dropout": 0.1,
                "weight_decay": 1e-4,
                "cosine_lr": True,
                "zero_window_days": 28,
                "seeds": [42, 102],
            },
        }
        model_v5 = make_lstm(self.panel, cfg_v5)
        self.assertIsNotNone(model_v5.decoder)
        out_v5 = self.path / "out_v5"
        out_v5.mkdir()
        pred_v5 = fit_lstm(self.panel, self.cutoff, cfg_v5, out_v5)
        self.assertEqual(pred_v5.shape, (len(self.panel.groups), 16))
        self.assertTrue(np.isfinite(pred_v5).all() and (pred_v5 >= 0).all())

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_tcn_encoder_and_bidirectional_seq2seq(self):
        cfg_tcn = {
            **self.base_config,
            "lstm": {
                **self.base_config["lstm"],
                "encoder_type": "tcn",
                "tcn_dilations": [1, 2, 4],
                "tcn_kernel_size": 3,
                "use_holiday": True,
                "use_oil": True,
                "use_payday": True,
                "use_transactions": True,
                "use_group_means": True,
                "history_dow": True,
                "history_doy": True,
                "static_embeddings": True,
                "residual_anchor": True,
                "anchor_decay": 0.75,
                "exclude_earthquake": True,
                "recency_half_life_days": 365,
                "layer_norm": True,
                "dropout": 0.1,
                "weight_decay": 1e-4,
                "cosine_lr": True,
                "zero_window_days": 28,
                "seeds": [42, 102],
            },
        }
        out_tcn = self.path / "out_tcn"
        out_tcn.mkdir()
        pred_tcn = fit_lstm(self.panel, self.cutoff, cfg_tcn, out_tcn)
        self.assertEqual(pred_tcn.shape, (len(self.panel.groups), 16))
        self.assertTrue(np.isfinite(pred_tcn).all() and (pred_tcn >= 0).all())

        cfg_bidir = {
            **self.base_config,
            "lstm": {
                **self.base_config["lstm"],
                "decoder_type": "seq2seq",
                "bidirectional_decoder": True,
                "use_holiday": True,
                "static_embeddings": True,
                "residual_anchor": True,
            },
        }
        out_bi = self.path / "out_bi"
        out_bi.mkdir()
        pred_bi = fit_lstm(self.panel, self.cutoff, cfg_bidir, out_bi)
        self.assertEqual(pred_bi.shape, (len(self.panel.groups), 16))
        self.assertTrue(np.isfinite(pred_bi).all() and (pred_bi >= 0).all())

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_tide_and_lag364_leak_free(self):
        _, future, _ = lstm_base_window(self.panel, self.cutoff, 56, 16)
        f_lag1 = append_future_lag364(self.panel, self.cutoff, 16, future)
        self.assertEqual(f_lag1.shape, (len(self.panel.groups), 16, 9))
        # Mutating future sales (> cutoff) must not affect lag364
        self.panel.sales[self.panel.position(self.cutoff) + 1 :] = 999999.0
        f_lag2 = append_future_lag364(self.panel, self.cutoff, 16, future)
        np.testing.assert_array_equal(f_lag1, f_lag2)

        cfg_tide = {
            **self.base_config,
            "lstm": {
                **self.base_config["lstm"],
                "encoder_type": "tide",
                "tide_proj_dim": 8,
                "tide_dec_dim": 8,
                "hidden_size": 32,
                "use_holiday": True,
                "use_oil": True,
                "use_payday": True,
                "use_lag364": True,
                "use_transactions": True,
                "use_group_means": True,
                "history_dow": True,
                "history_doy": True,
                "static_embeddings": True,
                "residual_anchor": True,
                "anchor_decay": 0.75,
                "exclude_earthquake": True,
                "recency_half_life_days": 365,
                "dropout": 0.1,
                "weight_decay": 1e-4,
                "cosine_lr": True,
                "zero_window_days": 28,
                "seeds": [42, 102],
            },
        }
        out_tide = self.path / "out_tide"
        out_tide.mkdir()
        pred_tide = fit_lstm(self.panel, self.cutoff, cfg_tide, out_tide)
        self.assertEqual(pred_tide.shape, (len(self.panel.groups), 16))
        self.assertTrue(np.isfinite(pred_tide).all() and (pred_tide >= 0).all())

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_tft_gru_and_rich_lags_leak_free(self):
        _, future, _ = lstm_base_window(self.panel, self.cutoff, 56, 16)
        f_rich1 = append_future_rich_lags(self.panel, self.cutoff, 56, 16, future)
        self.assertEqual(f_rich1.shape, (len(self.panel.groups), 16, 18))
        # Mutating future sales (> cutoff) must not change rich lags
        self.panel.sales[self.panel.position(self.cutoff) + 1 :] = 999999.0
        f_rich2 = append_future_rich_lags(self.panel, self.cutoff, 56, 16, future)
        np.testing.assert_array_equal(f_rich1, f_rich2)

        cfg_tft = {
            **self.base_config,
            "lstm": {
                **self.base_config["lstm"],
                "encoder_type": "tft_gru",
                "hidden_size": 16,
                "d_model": 16,
                "attn_heads": 4,
                "attn_layers": 1,
                "use_holiday": True,
                "use_oil": True,
                "use_payday": True,
                "use_rich_lags": True,
                "use_transactions": True,
                "use_group_means": True,
                "history_dow": True,
                "history_doy": True,
                "static_embeddings": True,
                "residual_anchor": True,
                "anchor_decay": 0.55,
                "recency_half_life_days": 180,
                "dropout": 0.1,
                "weight_decay": 1e-4,
                "cosine_lr": True,
                "zero_window_days": 28,
                "seeds": [42, 102],
            },
        }
        out_tft = self.path / "out_tft"
        out_tft.mkdir()
        pred_tft = fit_lstm(self.panel, self.cutoff, cfg_tft, out_tft)
        self.assertEqual(pred_tft.shape, (len(self.panel.groups), 16))
        self.assertTrue(np.isfinite(pred_tft).all() and (pred_tft >= 0).all())

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_cross_family_and_cross_store_transformers(self):
        for mode in ("cross_family", "cross_store"):
            cfg_sp = {
                **self.base_config,
                "stride": 4,
                "lstm": {
                    **self.base_config["lstm"],
                    "encoder_type": mode,
                    "d_model": 16,
                    "attn_heads": 4,
                    "attn_layers": 1,
                    "epochs": 2,
                    "batch_size": 8,
                    "learning_rate": 0.002,
                    "use_holiday": True,
                    "use_payday": True,
                    "static_embeddings": True,
                    "residual_anchor": True,
                    "anchor_decay": 0.55,
                    "recency_half_life_days": 150,
                    "dropout": 0.1,
                    "weight_decay": 1e-4,
                    "cosine_lr": True,
                    "zero_window_days": 28,
                    "seeds": [42, 102],
                },
            }
            out_sp = self.path / f"out_{mode}"
            out_sp.mkdir()
            pred_sp = fit_lstm(self.panel, self.cutoff, cfg_sp, out_sp)
            self.assertEqual(pred_sp.shape, (len(self.panel.groups), 16))
            self.assertTrue(np.isfinite(pred_sp).all() and (pred_sp >= 0).all())
            self.assertTrue((out_sp / "lstm.pt").exists())
            self.assertTrue((out_sp / "learning_curve.csv").exists())


if __name__ == "__main__":
    unittest.main()
