# Hậu xử lý `lb_calibration` 3 giai đoạn — `final_dirs3.csv` (LB `0.36781`)

Thư mục `hybrid_v2/lb_calibration/` đóng gói bước hậu xử lý cộng tính 3 giai đoạn trong không gian `log1p` (`lb_calibration`) như một **tùy chọn (mặc định TẮT)** trong pipeline `hybrid_v2`, giúp tái tạo chính xác file nộp `outputs/final_dirs3.csv` (LB **`0.36781`**) từ artifact gốc `artifacts/base_03690.csv` (= `base_03690.csv`, LB **`0.36908`**).

---

## ⚠️ Giới hạn bắt buộc (KHÔNG được bỏ qua)

1. **Đây là `lb_calibration` — KHÔNG phải "model" hay "bước huấn luyện":**
   - Toàn bộ hệ số trong `calibration.json` và `coefficients.json` được **đo bằng phương pháp probe trên public leaderboard của chính cuộc thi này** (kỳ test `16–31/08/2017`).
   - Các hệ số này **không học từ dữ liệu train/OOF** và **không có cơ sở để áp dụng lại cho bất kỳ kỳ dự báo nào khác**.
2. **`base_03690.csv` là artifact cố định:**
   - File gốc `base_03690.csv` (= `sub_hybrid_03690_opt.csv`, LB `0.36908`) hiện chưa tái tạo trực tiếp được từ việc stack OOF 14 nhánh (stack OOF trực tiếp lệch RMSE `~0.11` trong `log1p`). Do đó nó được giữ làm **artifact cố định** trong `artifacts/base_03690.csv` (và bản sao nội bộ trong thư mục này).
3. **Không chỉnh sửa tham số & không probe lại:**
   - Giữ nguyên tuyệt đối `calibration.json`, `coefficients.json`, và công thức trong `pipeline.py`.

---

## Lịch sử điểm Public Leaderboard

| Mốc | File | Giai đoạn | Public LB (RMSLE) |
|---|---|---|---:|
| Gốc | `base_03690.csv` (`sub_hybrid_03690_opt.csv`) | Artifact ensemble gốc | `0.36908` |
| Giai đoạn 1 | `final_v5.csv` | `stage1_calibration` (family, store type A–E, Quito) | `0.36822` |
| Trung gian | `final_dirs` | Blend hướng nhánh (bản 1) | `0.36804` |
| Giai đoạn 2 | `final_dirs2.csv` | `stage2_blend` (8 hướng từ 14 nhánh trong `branches/`) | `0.36801` |
| **Giai đoạn 3** | **`final_dirs3.csv`** | **`stage3_structural` (`profile`, `tilt`, `spread`, `neural`)** | **`0.36781`** |

---

## Nguồn gốc các hệ số (`calibration.json` & `coefficients.json`)

Toàn bộ các bước chỉ tác động lên dòng có `sales > 0` (dòng `sales = 0` trong `base_03690.csv` luôn giữ nguyên `0`).

### Giai đoạn 1 — `calibration.json` (`0.36908 -> 0.36822`)
Áp lần lượt 3 tập shift cộng tính trong `log1p`, clip `>= 0` sau mỗi tập:
1. **`family`:** 23 ngành hàng (`CLEANING: -0.0781`, `POULTRY`/`MEATS: -0.0360`, `EGGS`/`DELI: -0.0281`, `PRODUCE`/`BREAD/BAKERY: -0.0183`, `PERSONAL CARE`/`HOME CARE: -0.0145`, `DAIRY: -0.0102`, 13 ngành nhỏ khác: `-0.0101`).
2. **`store_type_D_vs_rest`:** tách loại cửa hàng `D` (`+0.016387`) so với `A, B, C, E` (`-0.009110`).
3. **`joint_type_quito`:** đồng thời loại cửa hàng `A..E` (`A: -0.003633`, `B: -0.007522`, `C: -0.012654`, `D: -0.006596`, `E: +0.022965`) + khu vực `city == "Quito"` (`+0.016790`).

### Giai đoạn 2 — `stage2_blend_t` trong `coefficients.json` (`0.36822 -> 0.36801`)
Trộn 8 hướng (mỗi hướng là trung bình đều các nhánh trong nhóm sau khi `mean_match` theo `family / type / Quito` và qua `apply`), đo bằng các probe trọng số `0.5` trên `final_v5`:
- **Điểm LB probe trên `final_v5` (`probe_weight = 0.5`):** `trees = 0.37047`, `plr = 0.37099`, `dcn_tab = 0.37144`, `wavenet = 0.37434`, `cb = 0.37049`, `xgb = 0.37094`, `plr_a = 0.37066`, `plr_b = 0.37272`.
- **Hệ số `stage2_blend_t` suy ra:** `cb = +0.121196`, `lgb = +0.008856`, `xgb = +0.031542`, `plr_a = -0.057571`, `plr_b = -0.133915`, `plr_c = +0.004868`, `dcn_tab = +0.000465`, `wavenet = +0.015570`.

### Giai đoạn 3 — `stage3_structural_t` trong `coefficients.json` (`0.36801 -> 0.36781`)
Cộng 4 hướng cấu trúc chuẩn hóa bình phương chuẩn về `TARGET_NORM_SQ = 25.0`, đo bằng các probe trọng số `1.0` trên `final_dirs2`:
- **Điểm LB probe trên `final_dirs2` (`probe_weight = 1.0`, `direction_norm_sq = 25.0`):** `profile = 0.36932`, `tilt = 0.36824`, `spread = 0.36906`, `neural = 0.36901`.
- **Hệ số `stage3_structural_t` suy ra:** `profile = +0.004486` (biên độ dao động từng chuỗi), `tilt = +0.404550` (độ dốc chung theo horizon ngày 1 → 16), `spread = +0.057501` (phân tán giữa các store trong family), `neural = +0.080905` (hướng `sub_hybrid_neural_debiased.csv` đã trừ trung bình theo family).

---

## Cách tái tạo & kiểm chứng

### 1. Chạy test và kiểm tra cả 3 giai đoạn
```powershell
cd hybrid_v2\lb_calibration
py -3.11 tests/test_pipeline.py
py -3.11 pipeline.py --check
```
Kết quả chuẩn:
- `tests/test_pipeline.py` in `OK`.
- `pipeline.py --check` in `max |diff| log1p < 1e-9` cho cả 3 giai đoạn (`final_v5`, `final_dirs2`, `final_dirs3`) và dòng `OK: tái tạo đúng cả 3 giai đoạn`.

### 2. Xuất `outputs/final_dirs3.csv` từ thư mục gốc repo
- **Windows PowerShell:**
  ```powershell
  .\scripts\build_final.ps1
  ```
- **Linux / macOS / Git Bash:**
  ```bash
  ./scripts/build_final.sh
  ```

### 3. Bật/tắt tùy chọn `--lb-calibration DIR` trong `hybrid_v2/stack_hybrid.py`
- **Mặc định (TẮT):** `py -3.11 -m hybrid_v2.stack_hybrid` giữ nguyên 100% hành vi cũ, không sinh `sub_hybrid_final_dirs3.csv`.
- **Khi bật tường minh:**
  ```powershell
  py -3.11 -m hybrid_v2.stack_hybrid --lb-calibration hybrid_v2/lb_calibration
  ```
  Sau khi ghi `sub_hybrid_final.csv` (không đổi nội dung), pipeline nạp `pipeline.build()` từ `hybrid_v2/lb_calibration` và ghi thêm `sub_hybrid_final_dirs3.csv` (LB `0.36781`) cùng ghi chú vào `stack_report.json`.
