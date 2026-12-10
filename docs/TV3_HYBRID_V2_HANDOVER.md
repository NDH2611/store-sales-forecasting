# Bàn giao TV3 (Đợt 2) — Hệ thống Hybrid v2 (`LB 0.36908` / `0.36781`)

> **Phạm vi tài liệu này:** Tổng kết nghiên cứu, kiến trúc, lộ trình điểm số và hướng dẫn tái tạo cho **Hệ thống 2 — Hybrid v2 (GBDT + Deep Learning)** nằm trong `hybrid_v2/`, tách biệt hoàn toàn với **Hệ thống 1 — Pure Deep Learning (`LB 0.38634`)** đã bàn giao tại `docs/TV3_PURE_DL_HANDOVER.md`.

---

## 1. Tổng quan kiến trúc & Các mốc điểm Kaggle Public LB

Hệ thống Hybrid v2 kết hợp **4 trụ cột mô hình khác nhau về bản chất** (LightGBM, CatBoost, XGBoost, và Deep Learning dạng bảng/chuỗi thời gian: `PLR-SwiGLU`, `DCN-v2`, `WaveNet 1D-CNN + Attention`, `Cross-Store Spatial Transformer`) trên cùng một hệ thống đánh giá **4-Fold Rolling-Origin Temporal CV** (`horizon = 16 ngày`, không rò rỉ dữ liệu).

| Giai đoạn / Mốc | Mô tả ngắn | File artifact / Submission | Kaggle Public LB | Bản chất khoa học |
|---|---|---|---:|---|
| **Hệ thống 1 (Đợt 1)** | Pure Deep Learning 4-family Ensemble | `outputs/dl_ensemble_spatiotemporal/submission.csv` | `0.38634` | 100% PyTorch, thuần train |
| **Hybrid v2 — 24 nhánh v5** | GBDT (LGB/CB/XGB) + Hurdle + Residual + YoY | `hybrid_v2/` | `0.37119` → `0.37085` | Thuần train/OOF |
| **Hybrid v2 — 50/50 Neural + GBDT** | Bổ sung `PLR-SwiGLU`, `DCN-v2`, `WaveNet` | `hybrid_v2/` | `0.37041` → `0.36973` | Thuần train/OOF |
| **Hybrid v2 — 4-Pillar Feature v6** | Thêm Promo Elasticity + Holiday ±2d + 4yr history | `hybrid_v2/` | `0.36946` → `0.36914` | Thuần train/OOF |
| **Hybrid v2 Clean Champion** | **Ensemble gốc (thuần train/OOF)** | **`artifacts/base_03690.csv`** | **`0.36908`** | **Thuần train/OOF (artifact cố định)** |
| **Hậu xử lý Giai đoạn 1** | `lb_calibration` Stage 1 (`final_v5`) | `outputs/final_v5.csv` | `0.36822` | Hậu xử lý tùy chọn (public-LB probe) |
| **Hậu xử lý Giai đoạn 2** | `lb_calibration` Stage 2 (`final_dirs2`) | `hybrid_v2/lb_calibration/expected/final_dirs2.csv` | `0.36801` | Hậu xử lý tùy chọn (public-LB probe) |
| **Hậu xử lý Giai đoạn 3** | `lb_calibration` Stage 3 (`final_dirs3`) | `outputs/final_dirs3.csv` | `0.36781` | Hậu xử lý tùy chọn (public-LB probe) |
| **Submission cuối cùng đã nộp** | **`lb_calibration` Stage 4 (`final_dirs4`: `quad/tilt_food/weekend/ends`)** | **`outputs/submission.csv` (= `outputs/final_dirs4.csv`)** | **`0.36775`** | **Hậu xử lý tùy chọn (mặc định TẮT)** |

---

## 2. Minh bạch khoa học (Rất quan trọng khi viết báo cáo)

1. **`artifacts/base_03690.csv` (`LB 0.36908`)** là mốc **ensemble thuần train/OOF tốt nhất** của hệ thống Hybrid v2; hiện được lưu dưới dạng **artifact cố định** (chưa tái tạo bit-exact lại từ một lệnh train đơn lẻ do gom từ nhiều phiên huấn luyện Kaggle GPU/CPU khác nhau).
2. **`hybrid_v2/lb_calibration/` (`LB 0.36781`)** là bước **hậu xử lý tùy chọn (`--lb-calibration`)**, **mặc định TẮT** trong `hybrid_v2/stack_hybrid.py`:
   - Toàn bộ hệ số trong `calibration.json` và `coefficients.json` được đo bằng **probe trên public leaderboard** của kỳ test `16–31/08/2017`, **không phải** mô hình học từ dữ liệu train và không dùng lại cho kỳ dự báo khác.
   - Trong báo cáo cần gọi đúng tên là **bước hậu xử lý hiệu chỉnh bias (`lb_calibration`)**, tách bạch rõ với điểm mô hình thuần train/OOF (`0.36908`).
   - Chi tiết công thức 3 giai đoạn và lịch sử hệ số xem tại `hybrid_v2/lb_calibration/README.md`.

---

## 3. Các đóng góp kỹ thuật chính trong `hybrid_v2/`

### 3.1. Feature Engineering theo các phiên bản (`hybrid_v2/features.py`)
- **Direct-Horizon & Exact-16 (`min_lag = h` hoặc `16`):** Tránh suy giảm sai số kiểu recursive; tại mỗi horizon $h \in \{1..16\}$ chỉ dùng lag hợp lệ $\ge h$.
- **Feature v4 (Intermittent Demand / Croston):** Tần suất ngày bán bằng 0, khoảng cách từ ngày bán dương gần nhất, trung bình lượng bán có điều kiện khi `sales > 0`, cùng fix riêng cho các cửa hàng có chu kỳ đóng/mở đặc biệt (Store 18, 25, 52).
- **Feature v5 (YoY Seasonal Jump 1y + 2y):** So sánh cùng kỳ năm trước (`lag_364`, `lag_728`) và biến đổi mục tiêu phần dư theo cùng kỳ (`yoyres`).
- **Feature v6 (Promo Elasticity + Holiday ±2d + State-Family Acceleration):** Độ co giãn khuyến mãi theo nhóm hàng, cờ trước/sau ngày lễ $\pm 2$ ngày, và gia tốc tăng trưởng theo bang × nhóm hàng trên lịch sử 4 năm (`2014–2017`).

### 3.2. Đa dạng kiến trúc mô hình trong `hybrid_v2/`
- **GBDT đa họ:** LightGBM (`train_lgb.py`, `train_direct_horizon.py`), CatBoost GPU (`train_cb.py`), XGBoost CUDA (`train_xgb.py`), cùng **2-Stage Zero-Inflated Hurdle Model** (`train_hurdle.py`: $P(\text{sales}>0) \times E[y \mid \text{sales}>0]$).
- **Deep Learning bổ trợ cho Hybrid:**
  - `train_dl_neural_v5.py`: **PLR-SwiGLU** (Periodic Linear Embeddings + SwiGLU ResNet) và **DCN-v2** (Deep & Cross Network v2) trên bảng đặc trưng v5/v6.
  - `train_dl_wavenet.py`: **WaveNet 1D-CNN + Self-Attention** xử lý trực tiếp chuỗi lịch sử.
  - `train_dl_cross_store.py`: **Cross-Store Spatial Transformer** (chuyển từ Hệ thống 1 sang đồng bộ 4-fold OOF).
- **Stacking & Ensemble (`stack_hybrid.py`):** Tối ưu trọng số lồi trên 4-Fold OOF trong không gian `log1p` (SLSQP/NNLS), hỗ trợ tùy chọn `--lb-calibration DIR` (mặc định tắt).

---

## 4. Danh mục file bàn giao trong repo

| Thành phần | Đường dẫn | Vai trò |
|---|---|---|
| **Notebook tái tạo 1-click** | `notebooks/05_reproduce_submission.ipynb` | Chạy được cả local và Kaggle, xuất `outputs/submission.csv` (`0.36781`) + verify `< 1e-9` |
| **Submission cuối đã nộp** | `outputs/submission.csv` (= `outputs/final_dirs3.csv`) | 28.512 dòng, `mean = 440.87`, bảo toàn đúng `1.776` dòng `sales = 0`, LB **`0.36781`** |
| **Artifact Hybrid gốc** | `artifacts/base_03690.csv` | Ensemble Hybrid v2 thuần train/OOF, LB **`0.36908`** |
| **Source code Hybrid v2** | `hybrid_v2/*.py`, `hybrid_v2/configs/*.json` | Toàn bộ pipeline feature v4/v5/v6, train GBDT/Hurdle/Neural, và `stack_hybrid.py` |
| **Hậu xử lý tùy chọn** | `hybrid_v2/lb_calibration/` | Gói tái tạo 3 giai đoạn (`pipeline.py`, `apply_calibration.py`, `calibration.json`, `coefficients.json`, `README.md`, `tests/test_pipeline.py`) |
| **Script build & Test** | `scripts/build_final.ps1`, `scripts/build_final.sh`, `tests/test_calibration.py` | Lệnh build nhanh và test kiểm chứng tự động |
| **Tài liệu bàn giao** | `docs/TV3_HYBRID_V2_HANDOVER.md` | Tài liệu tổng kết này |

*(Ghi chú về dung lượng Git: Các file trung gian `hybrid_v2/outputs/oof_*.csv` nặng ~240 MB không push lên GitHub để giữ repo nhẹ; chỉ push các file code, config, `stack_report*.json`, artifact cố định và submission cuối).*

---

## 5. Hướng dẫn tái tạo & kiểm chứng kết quả `0.36781`

### Cách 1 — Chạy Notebook (khuyến nghị, ~5 giây)
Mở `notebooks/05_reproduce_submission.ipynb` (Python 3.11) → bấm **Run All**.  
Notebook tự động chạy pipeline 3 giai đoạn, kiểm tra sai lệch tối đa `< 1e-9` trong không gian `log1p` ở cả 3 giai đoạn, xuất `outputs/submission.csv`, và chạy toàn bộ test kiểm chứng.

### Cách 2 — Chạy dòng lệnh (Windows PowerShell / Linux bash)
```powershell
# Windows PowerShell
.\scripts\build_final.ps1

# Hoặc chạy kiểm chứng trực tiếp từng phần
py -3.11 tests/test_calibration.py
py -3.11 hybrid_v2/lb_calibration/tests/test_pipeline.py
```

```bash
# Linux / macOS
bash scripts/build_final.sh
```

### Kết quả kiểm chứng chuẩn
- `test_calibration.py`: `OK: tái tạo đúng final_v5 (LB 0.36822)` (`max |diff| log1p = 1.332e-15`)
- `test_pipeline.py`: `OK` (`max |diff| log1p = 3.553e-15 < 1e-9` ở cả 3 giai đoạn)
- `outputs/submission.csv`: `28,512` dòng, cột `id,sales`, không `NaN`, không âm, giữ nguyên toàn bộ `1,776` dòng `sales = 0` của `base_03690.csv`.
