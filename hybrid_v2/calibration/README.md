# Hiệu chỉnh Bias Public Leaderboard (`lb_calibration`) — `final_v5` (LB `0.36822`)

Thư mục này đóng gói bước hậu xử lý hiệu chỉnh bias cộng tính trong không gian `log1p` (`lb_calibration`) như một **bước tùy chọn (mặc định TẮT)** trong pipeline `hybrid_v2`, giúp tái tạo chính xác file nộp `outputs/final_v5.csv` (LB **`0.36822`**) từ file gốc `artifacts/base_03690.csv` (LB **`0.36908`**).

---

## ⚠️ Giới hạn bắt buộc phải lưu ý (KHÔNG bỏ qua)

1. **Đây là `lb_calibration` — hiệu chỉnh dựa trên điểm public leaderboard, KHÔNG phải bước học từ dữ liệu train/OOF:**
   - Toàn bộ các giá trị shift trong `calibration.json` được đo bằng phương pháp **probe trên public leaderboard** (kỳ test công khai `16–31/08/2017`), **không** học được từ tập `train.csv` hay 4-fold OOF (ví dụ: bias OOF của `CLEANING` chỉ khoảng `+0.004`, trong khi bias đo trên tập test công khai là `+0.078`).
   - **Tuyệt đối không** mô tả đây là bước học từ dữ liệu train, và **không sử dụng lại** bộ hệ số này cho bất kỳ kỳ dự báo nào khác.
2. **Artifact gốc cố định (`artifacts/base_03690.csv`):**
   - `artifacts/base_03690.csv` (= `sub_hybrid_03690_opt.csv`, LB `0.36908`) được giữ nguyên làm **artifact cố định** trong thư mục `artifacts/`.
   - Chạy lại stack OOF trực tiếp của 14 nhánh cho kết quả khác (RMSE khoảng `~0.11` trong không gian `log1p`), nên pipeline không giả vờ sinh lại file gốc này.

---

## Cấu trúc file đã đóng gói

- `hybrid_v2/calibration/apply_calibration.py`: áp lần lượt 3 giai đoạn shift trong `log1p`, clip sau từng giai đoạn, và giữ nguyên bằng `0` mọi dòng có `sales = 0` trong file gốc.
- `hybrid_v2/calibration/calibration.json`: bảng tham số hiệu chỉnh cố định (nguyên bản, không chỉnh sửa bằng tay).
- `artifacts/base_03690.csv`: file submission gốc cố định (LB `0.36908`).
- `artifacts/expected_final_v5.csv`: file đối chiếu chuẩn cho `final_v5` (LB `0.36822`).
- `scripts/build_final.ps1` và `scripts/build_final.sh`: script dựng `outputs/final_v5.csv` và kiểm tra khớp `artifacts/expected_final_v5.csv`.
- `tests/test_calibration.py`: unit test kiểm chứng tái tạo chính xác (`max |diff| log1p < 1e-9`).

---

## Nguồn gốc 3 giai đoạn hiệu chỉnh trong `calibration.json`

Toàn bộ shift được áp dụng **chỉ trên các dòng có `sales > 0`**, theo đúng thứ tự 3 giai đoạn đo bằng probe public LB (kỳ test `16–31/08/2017`), và thực hiện `clip(..., 0.0, None)` sau **mỗi** giai đoạn:

| Giai đoạn | Tên trong `calibration.json` | Mô tả nguồn gốc (probe public LB) |
|---|---|---|
| **1** | `family` | Shift cộng tính theo 23 nhóm ngành hàng (`CLEANING`: `-0.0781`, `POULTRY`/`MEATS`: `-0.0360`, `EGGS`/`DELI`: `-0.0281`, `PRODUCE`/`BREAD/BAKERY`: `-0.0183`, `PERSONAL CARE`/`HOME CARE`: `-0.0145`, `DAIRY`: `-0.0102`, và 13 ngành nhỏ khác: `-0.0101`). |
| **2** | `store_type_D_vs_rest` | Shift tách loại cửa hàng `D` (`+0.016387`) so với các loại còn lại `A, B, C, E` (`-0.009110`). |
| **3** | `joint_type_quito` | Shift đồng thời theo từng loại cửa hàng `A..E` (`A: -0.003633`, `B: -0.007522`, `C: -0.012654`, `D: -0.006596`, `E: +0.022965`) cộng thêm hiệu chỉnh khu vực `city == "Quito"` (`+0.016790`). |

---

## Cách tái tạo `outputs/final_v5.csv` & chạy kiểm tra

### 1. Dựng `outputs/final_v5.csv` và đối chiếu `expected_final_v5.csv`

Trên **Windows PowerShell**:
```powershell
.\scripts\build_final.ps1
```

Trên **Linux / macOS / Git Bash**:
```bash
./scripts/build_final.sh
```

Hoặc gọi trực tiếp bằng Python:
```powershell
py -3.11 -m hybrid_v2.calibration.apply_calibration `
  --base artifacts/base_03690.csv `
  --test data/raw/test.csv `
  --stores data/raw/stores.csv `
  --cal hybrid_v2/calibration/calibration.json `
  --out outputs/final_v5.csv `
  --check artifacts/expected_final_v5.csv
```

### 2. Chạy test kiểm chứng tự động
```powershell
py -3.11 tests/test_calibration.py
```
Kết quả chuẩn:
- In `OK: tái tạo đúng final_v5 (LB 0.36822)`.
- Đầu ra `outputs/final_v5.csv` đạt đủ tiêu chí: **28,512 dòng**, cột `id,sales`, **0 NaN**, không âm, giữ nguyên **1,776 dòng `sales = 0`** từ `base_03690.csv`, và sai lệch so với `expected_final_v5.csv` là `max |diff| log1p = 1.33e-15 < 1e-9`.

---

## Tùy chọn `--lb-calibration` trong `hybrid_v2/stack_hybrid.py`

- **Mặc định (TẮT):** chạy `py -3.11 -m hybrid_v2.stack_hybrid` giữ nguyên 100% hành vi cũ, chỉ xuất `sub_nondl_only.csv` và `sub_hybrid_final.csv`.
- **Khi bật tường minh:** truyền thêm `--lb-calibration hybrid_v2/calibration/calibration.json`:
  ```powershell
  py -3.11 -m hybrid_v2.stack_hybrid --lb-calibration hybrid_v2/calibration/calibration.json
  ```
  Sau khi ghi `sub_hybrid_final.csv` (không đổi nội dung file này), pipeline sẽ áp dụng `lb_calibration` và ghi thêm file `sub_hybrid_final_calibrated.csv` cùng ghi chú vào `stack_report.json`.
