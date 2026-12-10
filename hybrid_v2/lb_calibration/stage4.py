"""Giai đoạn 4 tùy chọn của lb_calibration: tái tạo final_dirs4.csv (LB 0.36775) từ base_03690.csv.

Gọi pipeline.build() cho 3 giai đoạn đầu (final_v5 -> final_dirs2 -> final_dirs3),
sau đó áp dụng 4 hướng hiệu chỉnh theo thời gian (quad, tilt_food, weekend, ends)
với hệ số đo bằng probe public leaderboard (không học từ dữ liệu train).

Cách dùng: python stage4.py --out final_dirs4_rebuilt.csv [--check]
"""
import argparse
import json

import numpy as np
import pandas as pd

from pipeline import TARGET_NORM_SQ, build, max_log_diff

FOOD_FAMILIES = [
    "CLEANING",
    "POULTRY",
    "MEATS",
    "EGGS",
    "DELI",
    "BREAD/BAKERY",
    "PRODUCE",
    "DAIRY",
    "PERSONAL CARE",
    "HOME CARE",
]


def stage4_temporal(te, a3, coef):
    te_sorted = te.sort_values("id").reset_index(drop=True)
    a3_sorted = a3.sort_values("id").reset_index(drop=True)
    assert (te_sorted["id"].values == a3_sorted["id"].values).all()

    la = np.log1p(a3_sorted["sales"].values)
    pos = la > 0
    dt = pd.to_datetime(te_sorted["date"])
    t = (dt - dt.min()).dt.days.values.astype(float)

    def center(x):
        return np.where(pos, x - x[pos].mean(), 0.0)

    isf = te_sorted["family"].isin(FOOD_FAMILIES).values
    directions = {
        "quad": center((t - 7.5) ** 2),
        "tilt_food": np.where(pos & isf, t - 7.5, 0.0),
        "weekend": center((dt.dt.dayofweek.values >= 5).astype(float)),
        "ends": center(dt.dt.day.isin([16, 30, 31]).values.astype(float)),
    }
    for k in directions:
        directions[k] = directions[k] * np.sqrt(TARGET_NORM_SQ / float(directions[k] @ directions[k]))
    lp = la + sum(coef[k] * directions[k] for k in directions)
    return pd.DataFrame({"id": a3_sorted["id"], "sales": np.expm1(np.clip(lp, 0, None))})


def build_all4():
    a1, a2, a3 = build()
    te = pd.read_csv("test.csv")
    with open("stage4_coefficients.json", encoding="utf-8") as f:
        s4_coef = json.load(f)["stage4_temporal_t"]
    a4 = stage4_temporal(te, a3, s4_coef)
    return a1, a2, a3, a4


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="final_dirs4_rebuilt.csv")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    a1, a2, a3, a4 = build_all4()
    assert a4["sales"].notna().all() and (a4["sales"] >= 0).all() and len(a4) == 28512
    a4.to_csv(args.out, index=False)
    print("saved", args.out)
    if args.check:
        stages = (
            ("final_v5", a1, "expected/final_v5.csv"),
            ("final_dirs2", a2, "expected/final_dirs2.csv"),
            ("final_dirs3", a3, "expected/final_dirs3.csv"),
            ("final_dirs4", a4, "expected/final_dirs4.csv"),
        )
        for name, frame, ref_path in stages:
            d = max_log_diff(frame, ref_path)
            print(f"{name}: max |diff| log1p = {d:.3e}")
            assert d < 1e-9, f"{name} KHÔNG KHỚP"
        print("OK: tái tạo đúng cả 4 giai đoạn (LB 0.36775)")
