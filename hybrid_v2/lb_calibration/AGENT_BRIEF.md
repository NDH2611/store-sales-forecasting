# Nhiệm vụ cho Antigravity: tích hợp `final_dirs3` (LB 0.36781) vào pipeline hybrid_v2 như một bước hậu xử lý có thể tái tạo

## Bối cảnh (đọc kỹ)
- File gốc tốt nhất của dự án: `base_03690.csv` (= `sub_hybrid_03690_opt.csv`, LB 0.36908).
- `pipeline.py` biến file gốc thành `final_dirs3.csv` (LB **0.36781**) qua 3 giai đoạn, tất cả là hậu xử lý cộng tính trong log1p:
  1. `calibration` (family, loại store A-E, Quito) -> `final_v5` (0.36822)
  2. `blend` 8 hướng từ 14 file nhánh trong `branches/` -> `final_dirs2` (0.36801)
  3. `structural` (độ dốc theo horizon, profile, spread, neural) -> `final_dirs3` (0.36781)
- Mọi hệ số nằm trong `calibration.json` và `coefficients.json` (đủ độ chính xác để tái tạo đúng file đã nộp).
- `python pipeline.py --check` đã được kiểm chứng: sai lệch log1p ~1e-15 ở cả 3 giai đoạn.

## Giới hạn phải ghi trong code và README (không được bỏ)
1. Mọi hệ số được **đo bằng probe trên public leaderboard của chính cuộc thi này** (16-31/8/2017). Chúng không học từ dữ liệu train và không có lý do để đúng với giai đoạn dự báo khác. Đặt tên bước này là `lb_calibration`, KHÔNG gọi là "model" hay "bước huấn luyện".
2. `base_03690.csv` chưa tái tạo được từ các nhánh (stack OOF 14 nhánh cho kết quả khác, RMSE ~0.11 log). Giữ nó như artifact cố định trong `artifacts/`.
3. Không sửa `coefficients.json` hay `calibration.json` bằng tay, và không chạy lại bất kỳ probe nào.

## Các bước
1. Đặt gói vào `hybrid_v2/lb_calibration/` giữ nguyên cấu trúc (pipeline.py, apply_calibration.py, 2 file json, branches/, expected/, tests/, dữ liệu .csv).
2. Chạy `python tests/test_pipeline.py` (hoặc `pytest tests`), phải in OK. Chạy `python pipeline.py --check` và xác nhận 3 dòng "max |diff| ... < 1e-9".
3. Trong `stack_hybrid.py` thêm cờ `--lb-calibration DIR` (mặc định TẮT). Khi bật, nạp `pipeline.build()` từ DIR và ghi thêm `sub_hybrid_final_dirs3.csv`. Khi tắt, pipeline cũ chạy y hệt.
4. Thêm lệnh `make final` hoặc `scripts/build_final.sh` gọi `python pipeline.py --out outputs/final_dirs3.csv --check`.
5. Kiểm tra đầu ra: 28.512 dòng, cột `id,sales`, không NaN, không âm; dòng nào bằng 0 trong file gốc phải vẫn bằng 0.
6. Viết `README.md` (tiếng Việt): cách tái tạo, lịch sử LB (0.36908 -> 0.36822 -> 0.36804 -> 0.36801 -> 0.36781), nguồn gốc từng hệ số (probe nào, điểm bao nhiêu, xem `coefficients.json`), và các giới hạn ở trên.
7. Không huấn luyện lại, không đổi cấu hình nhánh, không đổi thứ tự hay công thức trong pipeline.py.

## Tiêu chí hoàn thành
- `python tests/test_pipeline.py` in OK.
- `python pipeline.py --check` in "OK: tái tạo đúng cả 3 giai đoạn".
- Cờ `--lb-calibration` tắt thì pipeline cũ chạy y hệt.
