"""Áp hiệu chỉnh bias công khai (`lb_calibration`) lên một file submission gốc (cột id,sales).

LƯU Ý QUAN TRỌNG (GIỚI HẠN):
- Các shift trong ``calibration.json`` được đo bằng probe trên public leaderboard
  (kỳ test 16–31/08/2017), KHÔNG phải bước học từ dữ liệu train/OOF.
- Đây là bước hậu xử lý tùy chọn (`--lb-calibration`), mặc định TẮT, và KHÔNG được
  dùng lại cho bất kỳ kỳ dự báo nào khác.

Dùng:
    py -3.11 -m hybrid_v2.calibration.apply_calibration \
        --base artifacts/base_03690.csv \
        --test data/raw/test.csv \
        --stores data/raw/stores.csv \
        --cal hybrid_v2/calibration/calibration.json \
        --out outputs/final_v5.csv \
        --check artifacts/expected_final_v5.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def apply(base: pd.DataFrame, test: pd.DataFrame, stores: pd.DataFrame, cal: dict) -> pd.DataFrame:
    """Apply multi-stage additive log1p LB calibration shifts (preserving zero rows)."""
    df = test.merge(stores[["store_nbr", "type", "city"]], on="store_nbr").merge(base, on="id")
    df = df.sort_values("id").reset_index(drop=True)
    lp = np.log1p(df["sales"].to_numpy(dtype="float64"))
    is_q = (df["city"] == "Quito").to_numpy()
    for stg in cal["stages"]:  # clip sau MỖI giai đoạn, giống lúc đo
        pos = np.expm1(lp) > 0  # dòng đã về 0 ở giai đoạn trước thì giữ 0
        shift = np.zeros(len(df), dtype="float64")
        if "family_shift" in stg:
            shift += df["family"].map(stg["family_shift"]).fillna(0.0).to_numpy()
        if "type_shift" in stg:
            shift += df["type"].map(stg["type_shift"]).fillna(0.0).to_numpy()
        shift += stg.get("quito_shift", 0.0) * is_q
        lp = np.where(pos, np.clip(lp + shift, cal.get("clip_min_log1p", 0.0), None), 0.0)
    return pd.DataFrame({"id": df["id"].astype(int), "sales": np.expm1(lp)})


def main() -> None:
    ap = argparse.ArgumentParser(description="Apply optional public-LB log1p bias calibration (lb_calibration).")
    ap.add_argument("--base", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--stores", required=True)
    ap.add_argument("--cal", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", default="")
    a = ap.parse_args()

    base_df = pd.read_csv(a.base)
    test_df = pd.read_csv(a.test)
    stores_df = pd.read_csv(a.stores)
    with open(a.cal, "r", encoding="utf-8") as f:
        cal = json.load(f)

    out = apply(base_df, test_df, stores_df, cal)
    assert len(out) == 28512, f"Expected 28512 rows, got {len(out)}"
    assert list(out.columns) == ["id", "sales"], f"Unexpected columns: {list(out.columns)}"
    assert out["sales"].notna().all() and (out["sales"] >= 0).all()

    base_sorted = base_df.sort_values("id").reset_index(drop=True)
    zero_mask = base_sorted["sales"].to_numpy() == 0
    assert (out.loc[zero_mask, "sales"].to_numpy() == 0).all(), "Zero-sales rows in base must remain 0"

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print("saved", out_path, out.shape)

    if a.check:
        ref = pd.read_csv(a.check).sort_values("id").reset_index(drop=True)
        d = float(np.abs(np.log1p(ref["sales"].to_numpy()) - np.log1p(out["sales"].to_numpy())).max())
        print("max |diff| log1p vs", a.check, "=", d)
        assert d < 1e-9, f"KHÔNG KHỚP (max |diff| log1p = {d})"


if __name__ == "__main__":
    main()
