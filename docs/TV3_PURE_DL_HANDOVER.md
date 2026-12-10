# Bàn giao TV3 (Đợt 1) — Hệ thống Pure Deep Learning (`LB 0.38634`)

> **Phạm vi tài liệu này:** Tổng kết nghiên cứu và bàn giao đầy đủ **Hệ thống 1 — Pure Deep Learning** (100% PyTorch, không dùng GBDT) theo đúng **10 mục trong TV3 Handover Checklist** để TV4 làm XAI (Integrated Gradients) và nhóm tổng hợp báo cáo.  
> *(Hệ thống 2 — Hybrid v2 `0.36908 / 0.36781` sẽ được bàn giao ở đợt 2 riêng để tách bạch ranh giới giữa Pure DL và Hybrid).*

---

## 1. Tóm tắt nghiên cứu & Kết quả chính (Pure Deep Learning)

Hệ thống Pure Deep Learning dự báo đồng thời 16 ngày (`horizon = 16`) cho toàn bộ `1.782` chuỗi `(54 cửa hàng × 33 nhóm sản phẩm)` trong không gian `log1p(sales)`, tối ưu trực tiếp MSE trên `log1p` (tương đương RMSLE) với chiến lược **origin-based leak-free** (tại mọi origin $t$, toàn bộ lịch sử chỉ dùng ngày $\le t$; đầu vào tương lai chỉ dùng lịch dương + `onpromotion` đã biết trước).

### 1.1. Lộ trình cải tiến Pure DL (3-Fold Local CV → Kaggle Public LB)

#### Giai đoạn A — Khảo sát kiến trúc & siêu tham số LSTM trên 3-Fold Temporal CV (`reports/lstm/lstm_results.csv`)

| Mô hình / Cấu hình | Lookback | Epochs | Fold 1 (`2017-06-12`) | Fold 2 (`2017-06-28`) | Fold 3 (`2017-07-14`) | Mean 3-Fold RMSLE | Mean MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` (Seasonal Naive 4 tuần) | — | — | `0.44472` | `0.42452` | `0.44268` | `0.43731` | `66.14` |
| `lstm_ep5` | 56 | 5 | `0.43772` | `0.43026` | `0.44349` | `0.43716` | `105.74` |
| `lstm_ep20` (overfit Fold 3) | 56 | 20 | `0.41588` | `0.40591` | `0.47176` | `0.43118` | `85.14` |
| `lstm_ep10` (inner_val=True) | 56 | 10 | `0.42410` | `0.41674` | `0.44098` | `0.42728` | `94.12` |
| `lstm_lb28` (lookback=28) | 28 | 10 | `0.42383` | `0.41702` | `0.43942` | `0.42676` | `92.72` |
| `lstm_base` (`inner_val=False`) | 56 | 10 | `0.42112` | `0.41366` | `0.43565` | `0.42348` | `86.39` |
| **`lstm_v2`** (Residual Anchor + Static Emb + LayerNorm + CosineLR) | **56** | **12** | **`0.41546`** | **`0.39813`** | `0.45933` | **`0.42431`** | **`71.02`** |

> **Nhận xét giai đoạn A:**
> - `lookback = 56` (8 tuần) tốt hơn `lookback = 28`.
> - Thêm **Residual Log Anchor** (trung bình `log1p(sales)` cùng thứ trong tuần ở cửa sổ lookback) + **Static Embeddings** (`city, state, type, cluster`) + **LayerNorm** + **CosineAnnealingLR** giúp `lstm_v2` giảm mạnh MAE từ `86.39 → 71.02` và giảm RMSLE Fold 1/2 xuống `0.41546 / 0.39813`.
> - Cả 3 checkpoint đầy đủ của `lstm_v2` (`outputs/lstm_v2_fold1..3/lstm.pt`) đều được lưu trữ tại repo để chạy inference độc lập và phân tích XAI (Integrated Gradients).

#### Giai đoạn B — Mở rộng đa kiến trúc Pure DL trên Kaggle GPU & Ensemble (`LB 0.38634`)

Khi huấn luyện trên toàn bộ dữ liệu đến `2017-08-15` trên Kaggle GPU (đa seed, thêm đặc trưng lịch lễ/ngày trả lương/giá dầu/giao dịch/trung bình nhóm + zero-window mask 28 ngày), các nhánh Pure DL đạt kết quả Public LB như sau:

| Nhánh Pure DL | Kiến trúc (`encoder_type`) | Config | File submission | Kaggle Public LB | Tỉ trọng trong Ensemble |
|---|---|---|---|---:|---:|
| **`dl_cross_store`** | Cross-Store Spatial Transformer (self-attention giữa 54 cửa hàng) | `configs/dl_cross_store.json` | `outputs/sub_cross_store.csv` | **`0.39550`** | **`39.38%`** |
| **`lstm_v3`** | LSTM + Residual Anchor + Holiday/Oil/Payday (3 seeds) | `configs/lstm_v3.json` | `outputs/sub_v3.csv` | `0.40390` | **`25.27%`** |
| **`dl_tcn`** | Dilated Causal TCN (`dilations=[1,2,4,8]`) + Transactions/GroupMeans | `configs/dl_tcn.json` | `outputs/sub_tcn.csv` | `0.40442` | **`18.79%`** |
| **`dl_tft_gru`** | GRU Encoder + Horizon Multi-Head Self-Attention (TFT-style) | `configs/dl_tft_gru.json` | `outputs/sub_tft.csv` | `0.40554` | **`16.57%`** |
| *(Tham khảo thêm)* | `dl_cross_family`, `lstm_v4`, `lstm_v5` | `configs/dl_cross_family.json`, `lstm_v4.json`, `lstm_v5.json` | `outputs/sub_cross_family.csv`, `sub_v4.csv`, `sub_v5.csv` | `0.40217` / `0.40229` / `0.40419` | — |
| **Champion Pure DL Ensemble** | **4-family log1p-space Spatio-Temporal Blend** | — | **`outputs/dl_ensemble_spatiotemporal/submission.csv`** | **`0.38634`** | **100%** |

> **Phát hiện khoa học quan trọng nhất của TV3:**  
> Kết hợp 4 họ kiến trúc Pure DL khác nhau về cơ chế quy nạp (Spatial Transformer `cross_store` + Recurrent `LSTM` + Convolutional `TCN` + Horizon-Attention `TFT-GRU`) giảm **-0.00916 RMSLE** so với mô hình đơn tốt nhất (`0.39550 → 0.38634`), chứng minh tính bổ trợ mạnh mẽ giữa tương tác không gian (cross-store) và động lực chuỗi thời gian (temporal).

---

## 2. Đối chiếu đầy đủ 10 mục trong TV3 Handover Checklist

| # | Mục trong Checklist | Trạng thái | Đường dẫn / Nội dung bàn giao |
|---:|---|:---:|---|
| **1** | Source code kiến trúc và huấn luyện LSTM / Pure DL | ✅ Đầy đủ | `src/store_sales/lstm.py`, `src/store_sales/lstm_features.py`, `src/store_sales/spatial_dl.py`, `src/store_sales/features.py`, `src/store_sales/data.py`, `src/store_sales/run.py`, `notebooks/03_lstm.ipynb` |
| **2** | Inference / prediction script có thể chạy độc lập | ✅ Đầy đủ | `scripts/infer_lstm.py` (đã kiểm chứng khớp `outputs/lstm_v2_fold3/validation_predictions.csv` với sai lệch `log1p` tối đa `1.93e-7`), kèm `scripts/lstm_ensemble.py` |
| **3** | Checkpoint model đã huấn luyện | ✅ Có sẵn (xem mục 3) | `outputs/lstm_v2_fold1/lstm.pt`, `outputs/lstm_v2_fold2/lstm.pt`, `outputs/lstm_v2_fold3/lstm.pt` (260 KB/file, chuẩn `state_dict` PyTorch) |
| **4** | Scaler và preprocessing artifacts | ✅ Đầy đủ | Không dùng `StandardScaler` rời bên ngoài — toàn bộ biến đổi được định nghĩa xác định (deterministic) trong `src/store_sales/features.py`, `lstm_features.py` và `preprocessing.py` (xem mục 4) |
| **5** | Danh sách feature và thứ tự feature | ✅ Đầy đủ | Chi tiết từng kênh theo đúng thứ tự index tại **Mục 5** bên dưới và in tự động khi chạy `scripts/infer_lstm.py` |
| **6** | Thông tin `lookback`, `horizon` và `input shape` | ✅ Đầy đủ | `lookback = 56`, `horizon = 16`, `N_series = 1782`; tensor shapes chi tiết tại **Mục 6** |
| **7** | Validation predictions có `actual` và `prediction` | ✅ Đầy đủ | `outputs/lstm_v2_fold1..3/validation_predictions.csv` (28.512 dòng/fold; cột `sales` = actual, `prediction` = dự báo, `horizon` = 1..16) |
| **8** | Validation metrics và fold metadata | ✅ Đầy đủ | `outputs/lstm_v2_fold1..3/run.json`, `slices.csv`, `learning_curve.csv`, `quality.json`; bảng tổng hợp `reports/lstm/lstm_results.csv`, `best_family_slices.csv`, `best_horizon_slices.csv`, và biểu đồ `reports/lstm/*.png` |
| **9** | Training config, random seed và dependencies | ✅ Đầy đủ | `configs/lstm_v2.json`, `configs/lstm_v3.json`, `configs/dl_tcn.json`, `configs/dl_tft_gru.json`, `configs/dl_cross_store.json`, `outputs/lstm_v2_fold*/config.json`, `outputs/lstm_v2_fold*/environment.txt`, `requirements.txt`, `pyproject.toml` |
| **10** | README hướng dẫn tái tạo kết quả | ✅ Đầy đủ | Chính tài liệu này (`docs/TV3_PURE_DL_HANDOVER.md`, **Mục 7 & Mục 8**) |

---

## 3. Chi tiết Checkpoint & Phạm vi lưu trữ (Minh bạch cho TV4)

- **Các checkpoint `.pt` có sẵn trực tiếp trong repo (chạy được ngay trên CPU/GPU cho XAI):**
  - `outputs/lstm_v2_fold1/lstm.pt` (cutoff `2017-06-12`, Val RMSLE `0.41546`)
  - `outputs/lstm_v2_fold2/lstm.pt` (cutoff `2017-06-28`, Val RMSLE `0.39813`)
  - `outputs/lstm_v2_fold3/lstm.pt` (cutoff `2017-07-14`, Val RMSLE `0.45933`)
  - Mỗi thư mục fold đi kèm đầy đủ: `lstm.pt`, `config.json`, `run.json`, `validation_predictions.csv`, `predictions.csv`, `slices.csv`, `learning_curve.csv`, `quality.json`, `environment.txt`.
- **Các nhánh Pure DL huấn luyện trên Kaggle GPU (`dl_cross_store`, `lstm_v3`, `dl_tcn`, `dl_tft_gru`):**
  - Do giới hạn dung lượng lưu trữ khi tải từ Kaggle về local, repo lưu **đầy đủ source code + file config JSON** (`configs/dl_cross_store.json`, `configs/lstm_v3.json`, `configs/dl_tcn.json`, `configs/dl_tft_gru.json`) và **file dự báo test CSV** (`outputs/sub_cross_store.csv`, `outputs/sub_v3.csv`, `outputs/sub_tcn.csv`, `outputs/sub_tft.csv`, `outputs/dl_ensemble_spatiotemporal/submission.csv`), nhưng **không lưu file `.pt` multi-seed** của các nhánh Kaggle này. Có thể huấn luyện lại để xuất `.pt` bằng lệnh ở Mục 8.
- **Khuyến nghị cho TV4 (XAI / Integrated Gradients):** Dùng trực tiếp `outputs/lstm_v2_fold1..3/lstm.pt` thông qua API `load_lstm_for_inference()` trong `scripts/infer_lstm.py` (không cần huấn luyện lại).

---

## 4. Scaler và Preprocessing (Không rò rỉ dữ liệu)

Hệ thống Pure DL **không** lưu file `.pkl` scaler rời vì mọi phép chuẩn hóa đều là hàm toán học xác định hoặc tính trực tiếp trên tập `<= cutoff` (đảm bảo tuyệt đối không data leakage):

1. **Biến đổi mục tiêu & lịch sử sales (`src/store_sales/features.py`):**
   - `log1p_sales = np.log1p(np.nan_to_num(sales, nan=0.0))`
   - `log1p_onpromotion = np.log1p(np.nan_to_num(onpromotion, nan=0.0))`
   - `observed_flag = np.isfinite(sales).astype(float32)` (phân biệt ngày thiếu dữ liệu như 25/12 với ngày `sales == 0`).
   - Nghịch đảo khi suy luận: `sales_pred = np.maximum(0.0, np.expm1(predicted_log))`.
2. **Residual Log Anchor (`compute_log_anchor` trong `src/store_sales/lstm_features.py`):**
   - Với `residual_anchor = true`, mạng học **phần dư** $\Delta \hat{y}_{i,h}$; dự báo cuối trong không gian log là $\hat{y}_{i,h} = \text{anchor}_{i,h} + \Delta \hat{y}_{i,h}$.
   - `anchor` là trung bình `log1p(sales)` của các ngày **cùng thứ trong tuần** thuộc cửa sổ lookback (`<= cutoff`), có thể suy giảm theo trọng số hàm mũ `anchor_decay` (`1.0` ở `lstm_v2`, `0.55–0.75` ở các mô hình sau).
3. **Biến ngoại sinh & phân loại (`src/store_sales/data.py`, `lstm_features.py`, `preprocessing.py`):**
   - `store_nbr`, `family`, `city`, `state`, `type`, `cluster`: mã hóa số nguyên bằng `pd.factorize(..., sort=True)` trên bảng `stores.csv` + `train.csv` → đưa qua `nn.Embedding`.
   - `oil_price_scaled` (khi `use_oil = true`): z-score `(price - mean) / std` tính **duy nhất trên `date <= cutoff`** (`load_oil_stats`), forward-fill không dùng backward-fill, đi kèm cờ `oil_still_missing`.
   - `is_holiday`, `is_work_day` (khi `use_holiday = true`): dùng hàm dùng chung `build_holiday_features()` của Member 1 (`src/store_sales/preprocessing.py`), không dùng `is_event`.
   - Zero-window post-processing (khi `zero_window_days > 0`, ví dụ 28 ngày ở `lstm_v3` / `dl_cross_store`): gán `prediction = 0.0` cho các chuỗi có toàn bộ quan sát bằng `0` trong `28` ngày gần nhất `<= cutoff`. *(Lưu ý: `lstm_v2` đặt `zero_window_days = 0`, tắt bước này).*

---

## 5. Danh sách Feature và Thứ tự Feature chính xác

### 5.1. Checkpoint local `lstm_v2_fold1..3` (`outputs/lstm_v2_fold*/lstm.pt`)

Thứ tự cột theo đúng index cuối cùng của từng tensor đầu vào:

- **Tensor `history` — shape `(1782, 56, 5)`** (5 kênh lịch sử `t - 55 .. t`):
  1. `[0]` `log1p_sales`
  2. `[1]` `log1p_onpromotion`
  3. `[2]` `observed_flag` (1 nếu có quan sát, 0 nếu thiếu lịch)
  4. `[3]` `hist_dow_sin` = $\sin(2\pi \cdot \text{dow} / 7)$
  5. `[4]` `hist_dow_cos` = $\cos(2\pi \cdot \text{dow} / 7)$

- **Tensor `future` — shape `(1782, 16, 6)`** (6 kênh tương lai đã biết `t + 1 .. t + 16`):
  1. `[0]` `fut_dow_sin` = $\sin(2\pi \cdot \text{dow} / 7)$
  2. `[1]` `fut_dow_cos` = $\cos(2\pi \cdot \text{dow} / 7)$
  3. `[2]` `fut_doy_sin` = $\sin(2\pi \cdot \text{doy} / 365.25)$
  4. `[3]` `fut_doy_cos` = $\cos(2\pi \cdot \text{doy} / 365.25)$
  5. `[4]` `horizon_scaled` = $h / 16$ với $h \in \{1, \dots, 16\}$
  6. `[5]` `fut_log1p_onpromotion` = $\log(1 + \text{onpromotion}_{t+h})$

- **Đầu vào tĩnh (`store`, `family`, `static_cat`):**
  - `store`: `LongTensor (1782,)` — chỉ số cửa hàng `0..53` → `nn.Embedding(54, 8)`
  - `family`: `LongTensor (1782,)` — chỉ số nhóm hàng `0..32` → `nn.Embedding(33, 8)`
  - `static_cat`: `LongTensor (1782, 4)` gồm 4 cột theo đúng thứ tự:
    1. `[0]` `city_code` (cardinality 22 → `Embedding(22, 4)`)
    2. `[1]` `state_code` (cardinality 16 → `Embedding(16, 4)`)
    3. `[2]` `type_code` (cardinality 5 → `Embedding(5, 4)`)
    4. `[3]` `cluster_code` (cardinality 17 → `Embedding(17, 4)`)
  - Tổng kích thước vector tĩnh: `8 + 8 + 4×4 = 32`.

### 5.2. Các kênh mở rộng trên các cấu hình nâng cao (`lstm_v3`, `dl_tcn`, `dl_tft_gru`)

Khi bật thêm cờ trong `config["lstm"]`, các kênh được nối tiếp vào cuối theo đúng thứ tự trong `_build_window()` (`src/store_sales/lstm.py:300-333`):
- **Nối vào `history`:** `use_oil` (`+2`: `oil_price_scaled, oil_still_missing`) → `use_transactions` (`+2`: `tx_log1p, tx_observed`) → `use_group_means` (`+2`: `store_mean_log, family_mean_log`) → `history_dow` (`+2`) → `history_doy` (`+2`) → `use_payday` (`+2`: `is_payday, is_post_payday`).
- **Nối vào `future`:** `use_holiday` (`+2`: `is_holiday, is_work_day`) → `use_payday` (`+2`) → `use_lag364` (`+3`) → `use_rich_lags` (`+12`).

---

## 6. Thông số `lookback`, `horizon` và `input shape`

| Thành phần | `lstm_v2` (Checkpoint local) | `lstm_v3` | `dl_tcn` | `dl_tft_gru` | `dl_cross_store` |
|---|---|---|---|---|---|
| `lookback` | `56` | `56` | `56` | `56` | `56` |
| `horizon` | `16` | `16` | `16` | `16` | `16` |
| `history` shape (full panel) | `(1782, 56, 5)` | `(1782, 56, 9)` | `(1782, 56, 15)` | `(1782, 56, 15)` | Tokenized `(33, 54, feat_dim)` |
| `future` shape (full panel) | `(1782, 16, 6)` | `(1782, 16, 10)` | `(1782, 16, 10)` | `(1782, 16, 22)` | Gộp vào token |
| `static_cat` shape | `(1782, 4)` | `(1782, 4)` | `(1782, 4)` | `(1782, 4)` | `(33, 54, 4)` |
| `anchor` shape | `(1782, 16)` | `(1782, 16)` | `(1782, 16)` | `(1782, 16)` | `(33, 54, 16)` |
| Output shape | `(1782, 16)` | `(1782, 16)` | `(1782, 16)` | `(1782, 16)` | `(1782, 16)` |
| `hidden_size` / `d_model` | `96` | `96` | `64` | `96` (4 heads, 2 layers) | `128` (4 heads, 2 layers) |
| Seeds | `[42]` | `[42, 102, 202]` | `[42, 102, 202]` | `[42, 102, 202]` | `[42, 102, 202, 302, 402]` |

---

## 7. Hướng dẫn chạy Inference độc lập & Tích hợp XAI cho TV4

### 7.1. Cài đặt môi trường
- Python khuyến nghị: **Python 3.11** (môi trường local chạy thực tế: `Python 3.11.9`, `torch`, `numpy`, `pandas`, `scipy`; chi tiết đầy đủ tại `outputs/lstm_v2_fold3/environment.txt`).
- Dữ liệu gốc của Kaggle (`train.csv`, `test.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`, `transactions.csv`) đặt tại thư mục `data/raw/`.

```bash
pip install -e .[ml,dl]
```

### 7.2. Chạy inference độc lập trên checkpoint đã huấn luyện (`scripts/infer_lstm.py`)

Kiểm chứng tái tạo chính xác Fold 3 (`2017-07-14`, đã test thực tế đạt `max_abs_diff_log1p = 1.93e-7`, `RMSLE = 0.459326`, `MAE = 77.1648`):

```bash
python scripts/infer_lstm.py \
  --checkpoint outputs/lstm_v2_fold3/lstm.pt \
  --data data/raw \
  --cutoff 2017-07-14 \
  --verify-against outputs/lstm_v2_fold3/validation_predictions.csv
```

Xuất dự báo tập test Kaggle (`2017-08-16 .. 2017-08-31`) từ checkpoint:

```bash
python scripts/infer_lstm.py \
  --checkpoint outputs/lstm_v2_fold3/lstm.pt \
  --data data/raw \
  --mode test \
  --out outputs/infer_lstm_test
```

### 7.3. Dùng trực tiếp trong code XAI (Integrated Gradients — cho TV4)

```python
from scripts.infer_lstm import load_lstm_for_inference

model, tensors, meta = load_lstm_for_inference(
    checkpoint_path="outputs/lstm_v2_fold3/lstm.pt",
    data_dir="data/raw",
    cutoff="2017-07-14",
    device="cpu",
)
# tensors["history"]: (1782, 56, 5) — requires_grad_(True) để tính Integrated Gradients
# tensors["future"]:  (1782, 16, 6)
# tensors["store"], tensors["family"], tensors["static_cat"], tensors["anchor"]
# meta["feature_info"]["history_features"] & ["future_features"]: đúng thứ tự kênh
```

---

## 8. Hướng dẫn huấn luyện lại toàn bộ Pure DL & Tạo Submission `0.38634`

### 8.1. Huấn luyện lại 1 fold hoặc full-train cho từng kiến trúc Pure DL

```bash
# Ví dụ: Huấn luyện lại lstm_v2 trên Fold 3 (cutoff 2017-07-14)
python -m store_sales.run --data data/raw --config configs/lstm_v2.json --model lstm --cutoff 2017-07-14 --out outputs/repro_lstm_v2_fold3

# Huấn luyện 4 nhánh Champion Pure DL trên full train (bỏ --cutoff để dự báo test 16/08-31/08/2017, nên chạy trên GPU)
python -m store_sales.run --data data/raw --config configs/dl_cross_store.json --model lstm --out outputs/repro_cross_store
python -m store_sales.run --data data/raw --config configs/lstm_v3.json        --model lstm --out outputs/repro_lstm_v3
python -m store_sales.run --data data/raw --config configs/dl_tcn.json         --model lstm --out outputs/repro_dl_tcn
python -m store_sales.run --data data/raw --config configs/dl_tft_gru.json     --model lstm --out outputs/repro_dl_tft_gru
```

### 8.2. Blend 4 nhánh Pure DL ra Champion `outputs/dl_ensemble_spatiotemporal/submission.csv` (`LB 0.38634`)

Phép blend thực hiện trong không gian `log1p`:
$$\hat{y}_{\text{ens}} = \exp\Big(0.3938\ln(1+\hat{y}_{\text{cross\_store}}) + 0.2527\ln(1+\hat{y}_{\text{lstm\_v3}}) + 0.1879\ln(1+\hat{y}_{\text{tcn}}) + 0.1657\ln(1+\hat{y}_{\text{tft\_gru}})\Big) - 1$$

File kết quả cuối cùng đã được kiểm tra hợp lệ (28.512 dòng, không NaN, không âm, khớp `test.csv` id) và lưu sẵn tại:
- `outputs/dl_ensemble_spatiotemporal/submission.csv` (Kaggle Public LB: **`0.38634`**)
- Notebook nghiên cứu & trực quan hóa: `notebooks/03_lstm.ipynb`
- Biểu đồ & slide tóm tắt: `reports/lstm/` (`lstm_results.csv`, `best_family_slices.csv`, `best_horizon_slices.csv`, `learning_curves_by_fold_ep20.png`, `rmsle_by_horizon.png`, `slide_TV3_LSTM.pptx`).
