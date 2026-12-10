# TV2 Explainable AI — triển khai và kết quả đã kiểm chứng

## 1. Mục tiêu và phạm vi

TV2 xây dựng giải thích cho các mô hình Non-Deep Learning trong dự án Store Sales Forecasting. Phạm vi đã xem xét gồm LightGBM, CatBoost và các biến thể blending/Grand Ensemble trong notebook. Tài liệu này phân biệt kết quả đã chạy trên model thật với phần mới chỉ được audit hoặc đang chờ artifacts.

| Model | Global XAI | Local XAI | Runtime verified | Trạng thái |
|---|---|---|---|---|
| LightGBM | Tree SHAP | Tree SHAP | Có | Đã triển khai và smoke test bằng checkpoint thật; unit tests được chạy lại trong phiên xác minh ở mục 4. |
| CatBoost | Chưa có SHAP | Chưa có | Không | Đã audit; thiếu checkpoint và validation predictions theo khóa. Feature importance trong tuning report không phải SHAP. |
| Grand Ensemble | Chưa có | Chưa có | Không | Đã audit; nhiều thử nghiệm blending nhưng chưa xác định cấu hình canonical và thiếu predictions đã căn chỉnh. |

Không tạo explanation giả hoặc thay model/checkpoint để lấp các artifacts còn thiếu.

## 2. Kiến trúc và phương pháp LightGBM

Implementation nằm trong `src/store_sales/explain.py`. Với run `opt_730_l63_mcs35_reg`, cutoff `2017-07-14`, feature set `holiday`, explainer dựng lại validation features bằng các builder dùng trong pipeline (`window`, `tabular`, `_build_aux_context`, `_window_aux`). Sau đó nó sắp cột theo đúng `model.feature_name()` của checkpoint và kiểm tra schema trước khi tính SHAP.

Global và local attribution dùng `shap.TreeExplainer` với `feature_perturbation="tree_path_dependent"` và `model_output="raw"`. SHAP giải thích raw output của LightGBM trên thang `log1p(sales)`, trước `expm1` và postprocessing. Global importance là mean absolute SHAP trên mẫu validation tối đa 512 dòng, chọn cố định bằng seed 42; không đại diện cho toàn bộ 28.512 dòng validation.

Validation predictions được căn chỉnh với feature rows theo khóa `date`, `store_nbr`, `family`, có kiểm tra duplicate/missing/unexpected keys và horizon. Prediction của checkpoint được đối chiếu với prediction đã lưu sau `expm1` và nonnegative clipping. Local cases lấy từ cùng mẫu SHAP và ghi khóa, actual/predicted sales, error, base value, SHAP sum và raw model output. SHAP mô tả liên quan của feature với dự báo model; không chứng minh quan hệ nhân quả.

## 3. Loader xử lý LF/CRLF

Các checkpoint LightGBM dạng text trong Git có thể được checkout với CRLF, khiến `Booster(model_file=...)` báo `Model format error, expect a tree here`. Loader `_load_lightgbm_checkpoint()` mở file với `newline=""`, đọc text UTF-8, chuyển `\r\n` thành `\n` **trong bộ nhớ** rồi gọi `lightgbm.Booster(model_str=...)`. Lỗi đọc, file rỗng và lỗi định dạng được báo rõ ràng. Checkpoint trên đĩa không bị sửa; không cần retrain.

Unit test kiểm tra loader với LF và CRLF, số feature/cây của model mock, lỗi đọc file, đối chiếu prediction, validation key/horizon và chọn local cases.

## 4. Kết quả LightGBM đã kiểm chứng

Checkpoint thực tế dùng:

`reports/lightgbm/Member2_results/Checkpoint & Dự báo Validation/checkpoints/opt_730_l63_mcs35_reg_2017-07-14_lightgbm.txt`

Validation predictions và run metadata cùng cấu hình nằm dưới `reports/lightgbm/Member2_results/Checkpoint & Dự báo Validation/`. Runtime smoke test đã dựng feature matrix khớp schema 27 feature theo đúng thứ tự checkpoint và tính SHAP cho 512 dòng × 27 feature. SHAP values không có NaN/Inf theo kiểm tra runtime đã bàn giao; additivity được kiểm tra với tolerance `1e-6`.

Metadata của lần chạy ghi max additivity error `5.195149865855342e-14` và mean `1.3021814163104091e-14`. Tính lại từ CSV đã lưu cho 512 × 27 attribution trong phiên xác minh hiện tại cho ra max `5.1458837191376006e-14` và mean `1.2921606883191237e-14`; cả metadata lẫn phép tính lại đều nhỏ hơn nhiều so với tolerance `1e-6`. Handoff làm tròn max additivity error khoảng `5.15e-14`.

Test được chạy lại bằng `.venv-tv2-xai` sau khi sửa virtualenv để dùng CPython `D:\Tools\Python312\python.exe` (Python 3.12.9). Phiên bản package: NumPy 2.5.5, Pandas 2.3.3, LightGBM 4.7.0, SHAP 0.54.1 và Matplotlib 3.11.2; `pip check` không phát hiện dependency lỗi. Focused XAI tests đạt 6/6 và toàn bộ suite đạt 24/24. Lần xác minh này chạy unit tests và kiểm tra các artifact đã lưu; không chạy lại SHAP hoặc validation experiment.

## 5. Artifacts LightGBM

Đã xác nhận các file sau tồn tại trong `reports/xai/tv2_lf_loader_champion_2017-07-14/`:

| Artifact | Nội dung |
|---|---|
| `xai_global.csv` | Mean absolute SHAP theo feature, sắp giảm dần. |
| `xai_global.png` | SHAP summary/beeswarm. |
| `xai_importance_bar.png` | Biểu đồ global importance. |
| `xai_shap_values.csv` | Attribution của 512 dòng, tên cột có tiền tố `shap_`, kèm khóa, base value và raw prediction. |
| `xai_selected_cases.csv` | Ba local cases: typical, promotion, large error; có actual/prediction và additivity detail. |
| `xai_example_typical.png` | Waterfall của case typical. |
| `xai_example_promotion.png` | Waterfall của case promotion. |
| `xai_example_large_error.png` | Waterfall của case large error. |
| `xai_metadata.json` | Model, checkpoint, cutoff, horizon, 27 feature names, sample, output scale và additivity evidence. |
| `xai_notes.txt` | Scale, cách chọn mẫu và giới hạn diễn giải. |

Checkpoint, validation prediction CSV và run metadata cũng được xác nhận tồn tại. Trong worktree hiện tại, `data/raw/` chỉ có `.gitkeep`; do đó lệnh tái tạo dưới đây cần dữ liệu raw có thật và phải ghi ra một thư mục output mới. Các artifact đã xác nhận ở trên không được ghi đè.

```powershell
$base = "reports\lightgbm\Member2_results\Checkpoint & Dự báo Validation"
python -m store_sales.explain `
  --data data/raw `
  --run "$base\logs\opt_730_l63_mcs35_reg_2017-07-14_run.json" `
  --checkpoint "$base\checkpoints\opt_730_l63_mcs35_reg_2017-07-14_lightgbm.txt" `
  --validation-predictions "$base\validation_predictions\opt_730_l63_mcs35_reg_2017-07-14_val_preds.csv" `
  --out "reports\xai\opt_730_l63_mcs35_reg_2017-07-14-rerun"
```

## 6. CatBoost: đã audit, chưa đủ điều kiện triển khai SHAP

`notebooks/02_notebooks/catboost-tunning-albation.ipynb` có training/tuning và dùng `get_feature_importance(full_tr_pool)`. Báo cáo trong `reports/lightgbm/Member2_results/catboost_tuning_report.json` ghi feature importance toàn cục; đó không phải SHAP và không cung cấp giải thích local.

Trong worktree không tìm thấy CatBoost checkpoint hoặc validation predictions theo từng khóa tương ứng. Vì vậy không thể xác nhận model nào tạo ra forecast, dựng lại đúng validation `Pool`, kiểm tra feature ordering hay tính SHAP additivity. Chưa có CatBoost XAI được chạy.

Để tiếp tục cần checkpoint(s) đã tạo predictions, quy tắc gộp seed/model, feature builder và `Pool` validation với categorical columns cùng thứ tự `feats`, metadata fold/cutoff và predictions/actual keyed theo `date`, `store_nbr`, `family`.

## 7. Grand Ensemble: đã audit, chưa đủ điều kiện triển khai XAI

`notebooks/02_notebooks/non-DL_and_mixed submission.ipynb` chứa nhiều biến thể blending: kết hợp Darts/residual/Ridge/WoW, năm nhánh Darts–EDA-LGB–residual–WoW–DLinear, biến thể 8 nhánh Non-DL và các phiên bản V4/Stage 2/meta blend. Cell 52, chẳng hạn, định nghĩa weights cho tám submission và so sánh ID sau khi sắp xếp; các cell khác dùng weights, nguồn prediction và mức postprocessing khác. Đây là các thử nghiệm riêng lẻ, không xác nhận một cấu hình canonical duy nhất.

Các file nguồn submission và parquet OOF được notebook tham chiếu từ `/kaggle/input` hoặc `/kaggle/working`; chúng không có trong worktree. Không có validation predictions đã lưu cho mọi nhánh của cùng một ensemble để xác minh khóa, duplicate/missing rows, NaN/Inf, target scale hay tái tạo output. Output cell trong notebook không thay thế các file nguồn để kiểm tra độc lập.

Do đó chưa tính model-level contribution. Về nguyên tắc, với cấu hình log blend đã xác thực, có thể tính `weight_j × log1p(prediction_j)` trước postprocessing và kiểm tra tổng so với raw ensemble log prediction. Đây là đóng góp theo nhánh model, không phải feature SHAP. Chưa đủ căn cứ để cộng SHAP giữa các nhánh vì schema, output scale và reference/background có thể khác nhau; CatBoost cũng thiếu checkpoint và validation predictions đã xác minh.

Để tiếp tục cần manifest chỉ rõ ensemble canonical, thành phần, weights, cutoff/fold/horizon, scale và postprocessing; prediction từng nhánh cùng actual keyed theo `date`, `store_nbr`, `family`; và prediction ensemble để kiểm tra tái tạo. Feature-level SHAP còn cần checkpoint, feature matrix/schema và SHAP của từng model thành phần tương ứng.

## 8. Hạn chế và kết luận

- LightGBM XAI đã chạy trên checkpoint thật và artifacts nêu trên đã được kiểm tra. Kết quả toàn cục chỉ đại diện cho 512 mẫu validation; SHAP không chứng minh nhân quả.
- CatBoost đã được audit nhưng chưa có artifacts để triển khai hoặc xác minh SHAP.
- Grand Ensemble có nhiều công thức thử nghiệm nhưng chưa có cấu hình canonical và validation predictions căn chỉnh để tạo XAI đáng tin cậy.
- Unit tests đã chạy trong phiên xác minh này: focused XAI 6/6 và toàn bộ suite 24/24. Không chạy lại SHAP hay validation experiment; các kết quả model/SHAP nêu trên là artifacts có sẵn được kiểm tra, không phải kết quả tái tạo trong lần xác minh này.

**Kết luận:** TV2 có Global và Local Tree SHAP đã runtime-verified cho LightGBM champion. XAI cho CatBoost và Grand Ensemble vẫn chưa thực hiện; cần bổ sung artifacts trước khi triển khai.
