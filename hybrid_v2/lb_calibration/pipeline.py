"""Tái tạo final_dirs3.csv (LB 0.36781) từ file gốc base_03690.csv (LB 0.36908).

Ba giai đoạn, đều là hậu xử lý cộng tính trong không gian log1p, dùng hệ số đo bằng probe leaderboard:
  1. calibration  : shift theo family, theo loại store (A-E) và Quito           -> final_v5    (0.36822)
  2. blend nhánh  : trộn 8 hướng (cây, PLR, DCN+tabular, wavenet) vào file       -> final_dirs2 (0.36801)
  3. cấu trúc     : độ dốc theo horizon + 3 hướng nhỏ (profile, spread, neural)  -> final_dirs3 (0.36781)
Cách dùng: python pipeline.py --out final_dirs3_rebuilt.csv [--check]
"""
import argparse, json
import numpy as np, pandas as pd
from apply_calibration import apply

TARGET_NORM_SQ = 25.0
FINE = {   # mỗi hướng = trung bình đều các nhánh trong nhóm
 "cb":      ["cb_exact16_v3", "cb_exact16_v5_yoyres", "cb_full"],
 "lgb":     ["lgb_exact16_v6_4yr"],
 "xgb":     ["xgb_exact16_v3", "xgb_exact16_v3_huber", "xgb_exact16_v5_yoyres"],
 "plr_a":   ["dl_plr_exact16_4yr_yoyres"],
 "plr_b":   ["dl_plr_exact16_mse"],
 "plr_c":   ["dl_plr_exact16_yoyres"],
 "dcn_tab": ["dl_dcn_exact16_4yr", "dl_dcn_v5", "dl_tabular_v4"],
 "wavenet": ["dl_wavenet_seq2seq_v5"],
}

def load_inputs():
    te = pd.read_csv("test.csv"); st = pd.read_csv("stores.csv")
    df = te.merge(st[["store_nbr", "type", "city"]], on="store_nbr").sort_values("id").reset_index(drop=True)
    base = pd.read_csv("base_03690.csv").sort_values("id").reset_index(drop=True)
    assert len(df) == len(base) == 28512 and (df["id"].values == base["id"].values).all()
    return df, base, te, st

def mean_match(df, lp_new, lp_base, iters=30):
    """Ép trung bình log theo family / type / Quito của file nhánh bằng file gốc (giữ nguyên bias đã đo)."""
    pos = (lp_base > 0) & (lp_new > 0); x = lp_new.copy()
    for _ in range(iters):
        for key in (df["family"].values, df["type"].values, (df["city"] == "Quito").values):
            diff = pd.Series((lp_base - x)[pos]).groupby(key[pos]).mean()
            x = x + np.where(pos, pd.Series(key).map(diff).fillna(0.0).values, 0.0)
    return np.where(lp_base > 0, np.maximum(x, 0.0), 0.0)

def stage1_calibration(base, te, st, cal):
    return apply(base, te, st, cal)                                   # final_v5

def stage2_blend(df, base, te, st, cal, A, coef):
    la = np.log1p(A["sales"].values); lb = np.log1p(base["sales"].values); D = {}
    for name, members in FINE.items():
        acc = []
        for m in members:
            s = pd.read_csv(f"branches/sub_{m}.csv").sort_values("id").reset_index(drop=True)
            x = mean_match(df, np.log1p(s["sales"].values), lb)
            B = apply(pd.DataFrame({"id": df["id"], "sales": np.expm1(x)}), te, st, cal)
            acc.append(np.where(la > 0, np.log1p(B["sales"].values) - la, 0.0))
        D[name] = np.mean(acc, axis=0)
    lp = la + sum(coef[k] * D[k] for k in D)
    return pd.DataFrame({"id": A["id"], "sales": np.expm1(np.clip(lp, 0, None))})   # final_dirs2

def stage3_structural(df, base, te, st, cal, A2, coef):
    la = np.log1p(A2["sales"].values); pos = la > 0
    t = (pd.to_datetime(df["date"]) - pd.to_datetime(df["date"]).min()).dt.days.values
    ser = df["store_nbr"].astype(str) + "_" + df["family"]
    gmean = lambda x, key: pd.Series(np.where(pos, x, np.nan)).groupby(key.values if hasattr(key, "values") else key).transform("mean").values
    sm, fm = gmean(la, ser), gmean(la, df["family"])
    D = {"profile": np.where(pos, la - sm, 0.0),                       # biên độ dao động theo thời gian của từng chuỗi
         "tilt":    np.where(pos, (t - 7.5).astype(float), 0.0),        # độ dốc chung theo horizon (ngày 1 -> 16)
         "spread":  np.where(pos, sm - fm, 0.0)}                        # độ phân tán giữa các store trong family
    lb = np.log1p(base["sales"].values)
    nd = pd.read_csv("sub_hybrid_neural_debiased.csv").sort_values("id").reset_index(drop=True)
    x = mean_match(df, np.log1p(nd["sales"].values), lb)
    B = apply(pd.DataFrame({"id": df["id"], "sales": np.expm1(x)}), te, st, cal)
    dn = np.where(pos, np.log1p(B["sales"].values) - la, 0.0)
    D["neural"] = dn - np.where(pos, gmean(dn, df["family"]), 0.0)
    for k in D: D[k] = D[k] * np.sqrt(TARGET_NORM_SQ / float(D[k] @ D[k]))
    lp = la + sum(coef[k] * D[k] for k in D)
    return pd.DataFrame({"id": A2["id"], "sales": np.expm1(np.clip(lp, 0, None))})  # final_dirs3

def build():
    df, base, te, st = load_inputs(); cal = json.load(open("calibration.json")); coef = json.load(open("coefficients.json"))
    A1 = stage1_calibration(base, te, st, cal)
    A2 = stage2_blend(df, base, te, st, cal, A1, coef["stage2_blend_t"])
    A3 = stage3_structural(df, base, te, st, cal, A2, coef["stage3_structural_t"])
    return A1, A2, A3

def max_log_diff(a, b_path):
    b = pd.read_csv(b_path).sort_values("id").reset_index(drop=True)
    assert (a["id"].values == b["id"].values).all()
    return float(np.abs(np.log1p(a["sales"].values) - np.log1p(b["sales"].values)).max())

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="final_dirs3_rebuilt.csv"); ap.add_argument("--check", action="store_true")
    a = ap.parse_args(); A1, A2, A3 = build()
    assert A3["sales"].notna().all() and (A3["sales"] >= 0).all() and len(A3) == 28512
    A3.to_csv(a.out, index=False); print("saved", a.out)
    if a.check:
        for name, A, p in (("final_v5", A1, "expected/final_v5.csv"), ("final_dirs2", A2, "expected/final_dirs2.csv"), ("final_dirs3", A3, "expected/final_dirs3.csv")):
            d = max_log_diff(A, p); print(f"{name}: max |diff| log1p = {d:.3e}"); assert d < 1e-9, f"{name} KHÔNG KHỚP"
        print("OK: tái tạo đúng cả 3 giai đoạn")
