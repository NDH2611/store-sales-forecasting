"""Áp hiệu chỉnh bias lên một file submission gốc (cột id,sales).
Dùng: python apply_calibration.py --base base_03690.csv --test test.csv --stores stores.csv \
        --cal calibration.json --out final_v5_rebuilt.csv [--check expected_final_v5.csv]"""
import argparse, json
import numpy as np, pandas as pd

def apply(base, test, stores, cal):
    df = test.merge(stores[["store_nbr", "type", "city"]], on="store_nbr").merge(base, on="id")
    df = df.sort_values("id").reset_index(drop=True)
    lp = np.log1p(df["sales"].to_numpy(dtype="float64"))
    pos = df["sales"].to_numpy() > 0                      # dòng = 0 giữ nguyên (zero-pair)
    is_q = (df["city"] == "Quito").to_numpy()
    for stg in cal["stages"]:                              # clip sau MỖI giai đoạn, giống lúc đo
        pos = np.expm1(lp) > 0                             # dòng đã về 0 ở giai đoạn trước thì giữ 0
        shift = np.zeros(len(df))
        if "family_shift" in stg:
            shift += df["family"].map(stg["family_shift"]).fillna(0.0).to_numpy()
        if "type_shift" in stg:
            shift += df["type"].map(stg["type_shift"]).fillna(0.0).to_numpy()
        shift += stg.get("quito_shift", 0.0) * is_q
        lp = np.where(pos, np.clip(lp + shift, cal.get("clip_min_log1p", 0.0), None), 0.0)
    return pd.DataFrame({"id": df["id"].astype(int), "sales": np.expm1(lp)})

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--test", required=True)
    ap.add_argument("--stores", required=True); ap.add_argument("--cal", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--check", default="")
    a = ap.parse_args()
    out = apply(pd.read_csv(a.base), pd.read_csv(a.test), pd.read_csv(a.stores), json.load(open(a.cal)))
    assert len(out) == 28512 and out["sales"].notna().all() and (out["sales"] >= 0).all()
    out.to_csv(a.out, index=False); print("saved", a.out, out.shape)
    if a.check:
        ref = pd.read_csv(a.check).sort_values("id").reset_index(drop=True)
        d = np.abs(np.log1p(ref["sales"].to_numpy()) - np.log1p(out["sales"].to_numpy())).max()
        print("max |diff| log1p vs", a.check, "=", d); assert d < 1e-4, "KHÔNG KHỚP"
