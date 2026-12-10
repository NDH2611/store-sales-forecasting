import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from store_sales.explain import (
    _select_local_cases,
    _validation_cases,
    _load_lightgbm_checkpoint,
    _validate_prediction_match,
)


class FixturePanel:
    def __init__(self):
        self.dates = pd.date_range("2020-01-01", periods=4, freq="D")
        self.groups = pd.MultiIndex.from_tuples(
            [(1, "A"), (2, "B")], names=["store_nbr", "family"]
        )

    def position(self, date):
        return self.dates.get_loc(pd.Timestamp(date))


class ExplainValidationTests(unittest.TestCase):
    def test_lightgbm_checkpoint_loader_normalizes_lf_and_crlf(self):
        model_text = "tree\nversion=v4\nfeature_names=a b c\nend of trees\n"
        fake_model = type("Model", (), {
            "num_feature": lambda self: 3,
            "num_trees": lambda self: 7,
        })()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.txt"
            for newline in ("\n", "\r\n"):
                with self.subTest(newline=repr(newline)):
                    path.write_bytes(model_text.replace("\n", newline).encode("utf-8"))
                    with patch("lightgbm.Booster", return_value=fake_model) as booster:
                        model = _load_lightgbm_checkpoint(path)

                    booster.assert_called_once_with(model_str=model_text)
                    self.assertEqual(model.num_feature(), 3)
                    self.assertEqual(model.num_trees(), 7)

    def test_lightgbm_checkpoint_loader_reports_read_errors(self):
        with self.assertRaisesRegex(ValueError, "Unable to read LightGBM checkpoint"):
            _load_lightgbm_checkpoint(Path("missing-checkpoint.txt"))

    def test_checkpoint_predictions_must_match_saved_sales_predictions(self):
        _validate_prediction_match(np.log1p([0.0, 12.0]), [0.0, 12.0])
        with self.assertRaisesRegex(ValueError, "do not match this LightGBM checkpoint"):
            _validate_prediction_match(np.log1p([0.0, 12.0]), [0.0, 13.0])

    def test_validation_rows_align_by_keys_and_check_horizon(self):
        panel = FixturePanel()
        rows = pd.DataFrame({
            "date": pd.to_datetime([
                "2020-01-02", "2020-01-03", "2020-01-02", "2020-01-03"
            ]),
            "store_nbr": [1, 1, 2, 2],
            "family": ["A", "A", "B", "B"],
            "sales": [10.0, 11.0, 20.0, 21.0],
            "prediction": [9.0, 12.0, 19.0, 22.0],
            "horizon": [1, 2, 1, 2],
        }).sample(frac=1, random_state=11)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "validation.csv"
            rows.to_csv(path, index=False)
            aligned = _validation_cases(panel, "2020-01-01", 2, path)

        self.assertEqual(aligned.store_nbr.tolist(), [1, 1, 2, 2])
        self.assertEqual(aligned.family.tolist(), ["A", "A", "B", "B"])
        self.assertEqual(aligned.horizon.tolist(), [1, 2, 1, 2])

    def test_validation_rows_reject_duplicate_missing_and_wrong_horizon(self):
        panel = FixturePanel()
        rows = pd.DataFrame({
            "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
            "store_nbr": [1, 1], "family": ["A", "A"],
            "sales": [1.0, 2.0], "prediction": [1.0, 2.0],
        })
        complete_rows = pd.DataFrame({
            "date": pd.to_datetime([
                "2020-01-02", "2020-01-03", "2020-01-02", "2020-01-03"
            ]),
            "store_nbr": [1, 1, 2, 2], "family": ["A", "A", "B", "B"],
            "sales": [1.0, 2.0, 3.0, 4.0],
            "prediction": [1.0, 2.0, 3.0, 4.0],
            "horizon": [2, 3, 1, 2],
        })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "validation.csv"
            for bad, message in (
                (pd.concat([rows, rows.iloc[[0]]], ignore_index=True), "duplicate"),
                (rows.iloc[:1], "do not match reconstructed features"),
                (complete_rows, "horizon values disagree"),
            ):
                bad.to_csv(path, index=False)
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    _validation_cases(panel, "2020-01-01", 2, path)

    def test_local_case_selection_returns_distinct_keyed_cases(self):
        frame = pd.DataFrame({"promo_log": [0.0, 1.0, 2.0, 0.0]})
        shap_values = np.array([[0.0], [0.2], [1.5], [-0.1]])
        outcomes = pd.DataFrame({
            "sales": [10.0, 10.0, 10.0, 10.0],
            "prediction": [10.0, 13.0, 20.0, 11.0],
        })
        cases = _select_local_cases(frame, type("Shap", (), {"values": shap_values})(), outcomes)
        self.assertEqual([name for name, _, _ in cases], ["typical", "promotion", "large_error"])
        self.assertEqual(len({index for _, index, _ in cases}), 3)
        self.assertGreater(frame.iloc[cases[1][1]].promo_log, 0)


if __name__ == "__main__":
    unittest.main()
