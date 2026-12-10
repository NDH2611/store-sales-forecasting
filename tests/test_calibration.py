"""Verify exact reproduction of final_v5 (LB 0.36822) from artifacts/base_03690.csv.

Note: ``calibration.json`` is a public-LB calibration (``lb_calibration``), NOT
learned from train/OOF data.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hybrid_v2.calibration.apply_calibration import apply  # noqa: E402


def test_reproduces_final_v5() -> None:
    base_df = pd.read_csv(ROOT / "artifacts" / "base_03690.csv")
    test_df = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    stores_df = pd.read_csv(ROOT / "data" / "raw" / "stores.csv")
    with open(ROOT / "hybrid_v2" / "calibration" / "calibration.json", "r", encoding="utf-8") as f:
        cal = json.load(f)

    out = apply(base_df, test_df, stores_df, cal)
    ref = pd.read_csv(ROOT / "artifacts" / "expected_final_v5.csv").sort_values("id").reset_index(drop=True)

    assert len(out) == 28512, f"Expected 28512 rows, got {len(out)}"
    assert list(out.columns) == ["id", "sales"]
    assert (out["id"].values == ref["id"].values).all()
    assert out["sales"].notna().all() and (out["sales"] >= 0).all()

    base_sorted = base_df.sort_values("id").reset_index(drop=True)
    zero_mask = base_sorted["sales"].to_numpy() == 0
    assert (out.loc[zero_mask, "sales"].to_numpy() == 0).all(), "Zero rows in base_03690.csv must stay 0"

    max_diff = float(np.abs(np.log1p(out["sales"].values) - np.log1p(ref["sales"].values)).max())
    assert max_diff < 1e-9, f"Expected max |diff| log1p < 1e-9, got {max_diff}"


if __name__ == "__main__":
    test_reproduces_final_v5()
    print("OK: tái tạo đúng final_v5 (LB 0.36822)")
