# Bàn giao Dự án — Dự báo Doanh số Chuỗi thời gian (Store Sales - 100% Machine Learning)

## 1. Phạm vi công việc

Đã thực hiện:

* Xây dựng pipeline đặc trưng chuỗi thời gian nhân quả (causal tabular feature engineering) cho 1.782 chuỗi (`54 stores × 33 families`).

* Khắc phục triệt để lỗi rò rỉ dữ liệu (data leakage) và lệch chỉ mục trong ma trận khuyến mãi tương lai (`promo_log`) cũng như biến lưu lượng giao dịch (`trans_lag16`).

* Thiết lập cơ chế kiểm thử chéo Rolling-Origin Cross-Validation 3 folds (`2017-06-12`, `2017-06-28`, `2017-07-14`), horizon 16 ngày, cố định `seed = 42` và mở rộng kiểm chứng đa seed (`n_seeds = 5`).

* Thực hiện Ablation Study đánh giá tác động của từng nhóm đặc trưng (lịch sử bán hàng, khuyến mãi, ngày lễ, giá dầu, lưu lượng giao dịch, mùa tựu trường Sierra tháng 8) và độ dài cửa sổ huấn luyện (`train_days`).

* Tinh chỉnh siêu tham số quy mô lớn cho cả **LightGBM** và **CatBoost GPU (Optuna 28 trials)**.

* Phát triển hệ sinh thái **8 nhánh mô hình Non-DL** (5 nhánh nền tảng `lag_16` + 3 nhánh `Direct 16-Horizon` LGBM/CatBoost và 2-Stage `pred_transactions`), kết hợp lớp điều chỉnh trọng số theo nhóm hàng (`Per-Family L2`) và hậu xử lý `Zero-Inflation` 3 tầng.

* Đóng gói cấu hình sạch, trọng số mô hình, dự báo validation từng fold và nhật ký thực nghiệm vào thư mục bàn giao `project_handover/`.

Không bao gồm các mô hình Deep Learning (LSTM/Neural Networks) hay dữ liệu thô (`data/`) trong gói đóng gói mã nguồn thuần ML.

## 2. Thiết lập thực nghiệm & Hàm mục tiêu

* **Bài toán:** Dự báo doanh số ngày $y_{g, t+h}$ cho 1.782 chuỗi với chân trời dự báo $H = 16$ ngày (`lookback = 56`, `stride = 7`).

* **Biến đổi mục tiêu & Hàm mất mát:** Áp dụng biến đổi $z = \log(1 + \text{sales})$ trước khi huấn luyện. Mô hình tối ưu trực tiếp hàm mất mát **RMSE** trên không gian $z$ (hoặc phần dư chuẩn hóa $y_{\text{norm}} = z - \text{same\_dow\_med4}$ ở nhánh Direct Stage 2), đồng nhất về mặt toán học với thước đo đánh giá **RMSLE** trên doanh số gốc:

  $$
  \text{RMSLE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} \left(\log(1 + \hat{y}_i) - \log(1 + y_i)\right)^2}
  $$

* **Xử lý nhiễu cấu trúc & Trọng số thời gian:** Loại bỏ giai đoạn dị thường do động đất Ecuador 2016 (`2016-04-16` $\rightarrow$ `2016-05-15`) trong các nhánh Direct 16-Horizon và áp dụng trọng số suy giảm theo thời gian (*exponential time-decay*) để ưu tiên hành vi tiêu dùng gần nhất.

* **Tính tái lập (Reproducibility):** Cố định `seed = 42` (`random_state = 42`) cho toàn bộ quá trình lấy mẫu dòng, lấy mẫu cột, chia cây; riêng cấu hình CatBoost Optuna quán quân mở rộng chạy ổn định hóa trên **5 seeds** (`n_seeds = 5`).

* **Chiến lược Validation (3 Folds):**

  * **Fold 1:** `cutoff = 2017-06-12` (đánh giá `2017-06-13` $\rightarrow$ `2017-06-28`)

  * **Fold 2:** `cutoff = 2017-06-28` (đánh giá `2017-06-29` $\rightarrow$ `2017-07-14`)

  * **Fold 3:** `cutoff = 2017-07-14` (đánh giá `2017-07-15` $\rightarrow$ `2017-07-30`)

## 3. Phát hiện chính và Quyết định mô hình hóa

| Thành phần | Phát hiện thực nghiệm | Quyết định | 
| ----- | ----- | ----- | 
| Cửa sổ huấn luyện (`train_days`) | LightGBM đạt cân bằng tốt ở `730`–`800` ngày; CatBoost cây sâu (`depth=9`) đạt hiệu quả tối ưu ở cửa sổ `540` ngày gần nhất nhờ tránh nhiễu cấu trúc cũ | Chọn `train_days = 730` cho LightGBM và `train_days = 540` cho CatBoost Optuna | 
| Đặc trưng Lịch sử (`history`) | Loại bỏ đặc trưng trễ/cuộn (`lgbm_no_history`) làm RMSLE suy giảm nghiêm trọng; trong CatBoost Optuna, 8 đặc trưng dẫn đầu đều là thống kê trễ/cuộn (`rmean_28_16`: 12.15%, `rmean_7_16`: 12.14%, `rmean_14_16`: 10.81%, `y_lag_28`: 7.87%) | Giữ toàn bộ đặc trưng trễ (`lag_16..42, 364`) và thống kê cuộn (`mean, std, median, trend_7_28`) | 
| Đặc trưng Khuyến mãi (`onpromotion`) | Khuyến mãi tương lai biết trước và mật độ khuyến mãi chéo theo cửa hàng/nhóm hàng (`store_total_promo`, `fam_total_promo`, `fresh_total_promo`) giúp bắt chính xác đỉnh doanh số | Chuẩn hóa `log1p(onpromotion)` nhân quả kèm các biến dẫn/trễ (`promo_lead1`, `promo_lag1`, `promo_rmean7/14`) | 
| Ngày lễ, Giá dầu & Mùa vụ | Bổ sung cờ ngày lễ chuẩn phạm vi (`National/Regional/Local`, `nat_hol_lead1/lag1`), giá dầu nhân quả (`dcoilwtico`, `oil_diff14`), kỳ lương (`is_payday`) và mùa tựu trường tháng 8 (`is_sierra_aug_school`) cải thiện mạnh độ ổn định | Tích hợp làm bộ đặc trưng cốt lõi trên cả LightGBM (`holiday_oil`) và CatBoost (`37 num_features + 12 cat_features`) | 
| Giao dịch khách hàng (`transactions`) | Thống kê trễ giao dịch (`trans_rmean14_16`: 3.44%, `trans_lag16`: 2.82%) nằm trong Top 11 biến quan trọng nhất của CatBoost; dự báo 2-Stage `pred_transactions` bổ trợ tốt khi giữ ở tỷ trọng nhỏ (`6%`) | Đưa `trans_lag16`, `trans_rmean14_16` vào tập đặc trưng nền và dùng 2-Stage `pred_transactions` làm nhánh bổ trợ tỷ trọng thấp | 
| Chiến lược Horizon (`lag_16` vs `Direct 16H`) | Các mô hình toàn cục dùng chung `lag_16` bị phản ứng chậm với biến động sát ngày Test (`16–18/08`), trong khi huấn luyện 16 mô hình riêng cho từng horizon $h=1\dots16$ khai thác được lag gần (`lag_1..lag_15`) | Kết hợp song song cả 2 chiến lược: 5 nhánh nền `lag_16` làm trụ cột ổn định và 3 nhánh `Direct 16-Horizon` để bắt nhịp ngắn hạn | 
| Độ phức tạp cây & Regularization | Cây sâu kết hợp chuẩn hóa L2 mạnh (`depth = 9`, `l2_leaf_reg = 10.19`, `subsample = 0.703` trên CatBoost) hoặc giới hạn lá (`num_leaves = 63`, `min_child_samples = 35` trên LightGBM) chống overfit hiệu quả trên `31.62%` chuỗi doanh số bằng 0 | Áp dụng các bộ tham số tối ưu riêng cho từng họ mô hình thay vì dùng chung cấu hình mặc định | 

## 4. Tổng hợp kết quả thực nghiệm (LightGBM & CatBoost Tuning)

### 4.1. Thực nghiệm LightGBM (3-Fold CV)

| Cấu hình | Vai trò | Đặc trưng | `train_days` | Tham số chính | Ghi nhận đánh giá | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| `default` | Baseline LightGBM | `base` | Mặc định | `num_leaves=31`, `lr=0.03` | Mốc tham chiếu cơ sở ban đầu | 
| `lgbm_no_history` | Ablation (bỏ lịch sử) | Không lag/roll | 730 | Giống baseline | Điểm số giảm mạnh, khẳng định vai trò tự hồi quy | 
| `lgbm_no_promo` | Ablation (bỏ promo) | Không promo | 730 | Giống baseline | Mất khả năng bắt đỉnh doanh số đợt khuyến mãi | 
| `holiday_smooth` | Ablation (ngày lễ) | `holiday` | 730 | Làm mượt ngày lễ | Giảm sai số tại các giai đoạn chuyển tiếp lễ | 
| `opt_730_samp0806` | Tuning (Subsampling) | `holiday` | 730 | `subsample=0.8`, `colsample=0.6`, `n_est=1200` | Cải thiện rõ rệt độ ổn định giữa 3 folds | 
| `opt_800_holoil_best` | Tuning (Holiday + Oil) | `holiday_oil` | 800 | Kết hợp ngày lễ & giá dầu nhân quả | Hiệu quả cao khi mở rộng cửa sổ 800 ngày | 
| **`opt_730_l63_mcs35_reg`** | **Quán quân LightGBM** | **`holiday`** | **730** | **`num_leaves=63`, `mcs=35`, `reg_alpha=0.1`, `reg_lambda=1.0`, `n_est=1400`** | **Đạt cân bằng tốt nhất giữa Mean RMSLE và độ ổn định 3 folds** | 

### 4.2. Thực nghiệm CatBoost GPU Optuna (`Stage4_Optuna` — 28 Trials)

Quá trình tìm kiếm siêu tham số tự động bằng Optuna trên GPU (`28` lượt thử nghiệm, tổng thời gian chạy `2,831.0s` \~ `47.2 phút`) đã xác lập cấu hình quán quân **`S4_Optuna_Trial_2`**:

* **Điểm số OOF RMSLE (3-Fold CV):** **`0.387057`**

  * **Fold 1 (`2017-06-12`):** `0.385721`

  * **Fold 2 (`2017-06-28`):** `0.379141`

  * **Fold 3 (`2017-07-14`):** `0.396119`

* **Bộ siêu tham số tối ưu (`best_params`):**

  * `train_days = 540`, `iterations = 3465`, `learning_rate = 0.025`, `depth = 9`, `n_seeds = 5`

  * Regularization & Sampling: `l2_leaf_reg = 10.1858`, `random_strength = 2.9783`, `bootstrap_type = "Bernoulli"`, `subsample = 0.7031`

  * Xử lý biến phân loại (12 biến `cat_features`): `one_hot_max_size = 20`, `max_ctr_complexity = 4`

* **Top 12 đặc trưng có mức độ quan trọng cao nhất (Feature Importance):**

  1. `rmean_28_16` (`12.15%`) | 2. `rmean_7_16` (`12.14%`) | 3. `rmean_14_16` (`10.81%`) | 4. `y_lag_28` (`7.87%`)

  2. `y_lag_21` (`7.42%`) | 6. `rmed_28_16` (`6.42%`) | 7. `y_lag_42` (`5.56%`) | 8. `y_lag_35` (`5.04%`)

  3. `trans_rmean14_16` (`3.44%`) | 10. `family` (`2.94%`) | 11. `trans_lag16` (`2.82%`) | 12. `onpromotion` (`1.80%`)

## 5. Tổng hợp 8 nhánh Mô hình Non-DL & Chiến lược Tổ hợp

Để khắc phục hạn chế của từng mô hình đơn lẻ, hệ thống thuần Machine Learning (Non-DL) được xây dựng từ **8 nhánh mô hình bổ trợ lẫn nhau** (chiếm tổng cộng **`86.5%`** trọng số trong Grand Ensemble đạt kỷ lục LB `0.37207`, kết hợp cùng `13.5%` cụm chuỗi thời gian ngoại sinh):

| STT | Tên nhánh | Mô hình & Phương pháp huấn luyện | Điểm mạnh chính | Điểm yếu & Cách bù trừ | Tỷ trọng quy đổi (trong 86.5% Non-DL) | 
| :---: | :--- | :--- | :--- | :--- | :---: | 
| **1** | **`cb_trial2`** | CatBoost 4-Fold Bagging (cây đối xứng *oblivious trees*) trên tập đặc trưng đã làm sạch `df_clean_fixed` (`lag_16`) | Xử lý tương tác biến phân loại bậc cao (`store_family`, `cluster_fam_dow`) mượt mà, ít overfit, trụ cột ổn định nhất khối GBDT (`0.39922`) | Bị khóa ở độ trễ `lag_16` nên phản ứng chậm với biến động đột ngột sát ngày Test (`16–18/08`) | **23.4%** | 
| **2** | **`eda`** | LightGBM Full Features (cây bất đối xứng *leaf-wise*) trên bộ đặc trưng tổng hợp lịch, ngày lễ và khuyến mãi (`lag_16`) | Bắt cực tốt các mốc sự kiện cục bộ, hiệu ứng `onpromotion` và tương tác phi tuyến giữa các nhóm hàng | Dễ nhiễu ở các chuỗi bán chậm (*intermittent demand*) nếu thiếu ràng buộc làm trơn | **18.8%** | 
| **3** | **`res8w_v1`** | LightGBM + CatBoost Residual v1: Dự báo phần dư lệch khỏi trung vị 8 tuần (`baseline_wow_med8`) | Khử xu hướng trôi dài hạn, tập trung giải thích các cú sốc ngắn hạn so với nền 8 tuần | Nhạy cảm khi đường cơ sở 8 tuần lệch nhịp giao mùa (tháng 7 sang tháng 8) | **14.2%** | 
| **4** | **`direct_16h_lgb_v1`** | Direct 16-Horizon LightGBM v1: Huấn luyện 16 mô hình riêng cho từng ngày $h=1\dots16$ trên $\log(1+\text{sales})$ (`LB 0.39415`) | Khai thác được các độ trễ gần sát ngày Test (`lag_1..lag_15`), khắc phục điểm yếu khóa `lag_16` của các mô hình toàn cục | Phương sai đơn lẻ cao hơn mô hình toàn cục ở các chân trời xa ($h > 10$) | **9.5%** | 
| **5** | **`res8w_v2_fix`** | LightGBM + CatBoost Residual v2 (1-Fold) trên tập dữ liệu đã vá lỗi NaN/rò rỉ `trans_lag16` (`0.40066`) | Độ tương quan với các nhánh khác thấp nhất, tạo hiệu ứng đa dạng hóa mạnh khi tổ hợp | Phương sai đơn lẻ cao hơn bản 4-Fold, nhạy cảm với biến động cuối tháng 8 | **7.5%** | 
| **6** | **`wow_v1`** | LightGBM WoW Cluster: Học biến động tuần-qua-tuần gom theo cụm cửa hàng (`cluster`) | Ổn định hóa dự báo cho cửa hàng nhỏ hoặc thiếu lịch sử (như Store 52) nhờ mượn thông tin cụm | Làm mờ đặc thù riêng của các cửa hàng cá biệt (khu du lịch hoặc mới khai trương) | **7.1%** | 
| **7** | **`direct_16h_stage2_lgb`** | Direct 16-Horizon LightGBM v2: Tích hợp `pred_transactions` 2-Stage, chuẩn hóa `same_dow_med4`, bỏ động đất 2016, Cross-Family Promo & mùa tựu trường (`0.38126` OOF) | Bắt sóng cực tốt giai đoạn cuối tháng / kỳ nhận lương ($h=13\dots16$) và hiệu ứng tựu trường tháng 8 | Dễ bị khuếch đại sai số từ dự báo lưu lượng khách hàng nếu đẩy tỷ trọng quá lớn ở Tuần 2 | **3.0%** | 
| **8** | **`direct_16h_stage2_cat`** | Direct 16-Horizon CatBoost v2 (`max_ctr_complexity=2`, Fine-tune trên 90 ngày gần nhất) trên cùng bộ đặc trưng Stage 2 (`0.37886` OOF) | Áp đảo hoàn toàn ở 12 ngày đầu ($h=1\dots12$, nhiều ngày đạt `0.352 – 0.368` OOF); blend 40/60 nội bộ cùng Stage 2 LGBM đạt `0.37530` OOF | Độ chính xác giảm nhẹ ở 3 ngày cuối tháng ($h=14\dots16$), được bù trừ bởi nhánh Stage 2 LGBM | **3.0%** | 

### Lớp Meta-Stacking & Hậu xử lý (Post-Processing)

* **Kiểm soát tỷ trọng 2-Stage:** Thực nghiệm xác nhận việc giữ tổng tỷ trọng 2 nhánh Direct Stage 2 ở mức **`6.0%`** (`3.0%` LGBM + `3.0%` CatBoost) giúp khai thác tối đa tín hiệu lưu lượng giao dịch và mùa tựu trường mà không làm khuếch đại sai số ở Tuần 2 ($h=9\dots16$).

* **Điều chỉnh trọng số theo Nhóm hàng & Tuần dự báo (`Per-Family L2` & `Per-Week`):** Điều chỉnh trọng số xoay quanh tâm kỷ lục dựa trên độ thưa số 0 (`zero_rate`), độ biến động (`volatility`) của từng nhóm hàng và dịch chuyển tỷ trọng ưu tiên CatBoost ở Tuần 1 ($h=1\dots8$) sang LightGBM ở Tuần 2 ($h=9\dots16$).

* **Hậu xử lý Zero-Inflation 3 tầng:** Đưa về `0.0` cho: (1) các cặp `(store_nbr, family)` ngừng phát sinh doanh số trong 90 ngày cuối (`2017-05-18` $\rightarrow$ `2017-08-15`), (2) các chuỗi siêu thưa (`>92%` ngày bằng 0) không có khuyến mãi, và (3) ngưỡng làm tròn đáy RMSLE (`0.05 – 0.10`).

## 6. Trả lời các câu hỏi nghiên cứu của TV2 (E0 – E8)

| ID | Câu hỏi nghiên cứu | Thực nghiệm đối chiếu | Kết luận & Bằng chứng thực nghiệm | 
| ----- | ----- | ----- | ----- | 
| **E0** | **Luồng có đúng?** | Baseline trên 3 folds (`2017-06-12`, `2017-06-28`, `2017-07-14`) | **Đúng.** Pipeline trích xuất cửa sổ nhân quả (`window`, `tabular`) chạy thông suốt trên toàn bộ 1.782 chuỗi, không rò rỉ dữ liệu tương lai, không trùng/lệch chỉ mục thời gian sau khi vá lỗi `promo_log` và `trans_lag16`. | 
| **E1** | **ML có vượt baseline?** | LightGBM (`default`) & CatBoost Optuna vs Baseline thống kê | **Có, vượt trội rõ rệt.** Các mô hình GBDT học đồng thời tương tác chéo giữa chu kỳ tuần, lịch sử trễ và khuyến mãi trên toàn bộ 1.782 chuỗi, kéo giảm mạnh sai số RMSLE qua tất cả các fold. | 
| **E3** | **Lịch sử hữu ích bao nhiêu?** | LightGBM `full` vs `lgbm_no_history` & Feature Importance CatBoost | **Rất quan trọng (yếu tố nền tảng).** Bỏ đặc trưng trễ/cuộn làm điểm số suy giảm nghiêm trọng; trong CatBoost Optuna, 8 biến dẫn đầu đều là thống kê trễ/cuộn (`rmean_28_16`, `rmean_7_16`, `rmean_14_16`, `y_lag_28`...) chiếm hơn **67%** tổng độ quan trọng. | 
| **E4** | **Khuyến mãi hữu ích bao nhiêu?** | LightGBM `full` vs `lgbm_no_promo` & Cross-Family Promo | **Hữu ích cao cho biến động ngắn hạn.** Biến `onpromotion` tương lai cùng mật độ khuyến mãi toàn cửa hàng/nhóm hàng giúp mô hình bắt chính xác các nhịp tăng vọt đột biến. | 
| **E7** | **Bảng phụ có ích?** *(TV1 + TV2)* | Thêm `holiday`, `oil` (`holiday_oil`), `transactions` & `is_sierra_aug_school` | **Có ích rõ rệt về độ ổn định.** Cờ ngày lễ chuẩn phạm vi (`National/Regional/Local`), giá dầu nhân quả (`dcoilwtico`, `oil_diff14`), thống kê giao dịch (`trans_rmean14_16`: 3.44%) và cờ tựu trường tháng 8 giúp giảm sai số giai đoạn chuyển tiếp và tăng tính đa dạng khi tổ hợp. | 
| **E8** | **Kết quả có ổn định?** | Khóa `seed = 42`, Subsampling, Regularization & Đa seed (`n_seeds = 5`) | **Ổn định cao.** Ngoài khóa `seed = 42` tái lập 100% cho LightGBM, cấu hình CatBoost Optuna quán quân (`S4_Optuna_Trial_2`) đã hoàn tất huấn luyện **5 seeds (`n_seeds = 5`)** kết hợp `l2_leaf_reg = 10.19` và `subsample = 0.703`, giảm thiểu phương sai qua các fold và giai đoạn dự báo. | 

## 7. Danh sách file bàn giao & Hướng dẫn tái lập kết quả

### 7.1. Cấu trúc gói bàn giao

* `src/store_sales/features.py`: Trích xuất ma trận đặc trưng dạng bảng nhân quả (`tabular`).

* `src/store_sales/models.py`: Định nghĩa và huấn luyện các mô hình LightGBM / CatBoost thuần Machine Learning.

* `src/store_sales/run.py`: Điều phối huấn luyện, đánh giá 3 folds và xuất log tự động.

* `configs/*.json`: Các file cấu hình LightGBM (`opt_730_l63_mcs35_reg`, `opt_730_samp0806`, `opt_800_holoil_best`, `holiday_smooth`, `default`, `lgbm_no_history`, `lgbm_no_promo`, `smoke`).

* `reports/catboost_tuning_report.json`: Nhật ký kết quả 28 trials Optuna cho CatBoost GPU (`S4_Optuna_Trial_2`).

* `reports/lightgbm/Member2_results/`: Bảng tổng hợp các lượt chạy, Checkpoint mô hình và Dự báo Validation từng fold.

* `docs/MEMBER2_BAN_GIAO.md`: Tài liệu tổng kết phương pháp, kết quả thực nghiệm và kiến trúc Non-DL.

* `notebooks/02_notebooks` : 2 notebook tunning catboot và chạy các nhánh non-DL

### 7.2. Chạy huấn luyện / Nạp Checkpoint tái lập kết quả

```powershell
# Chạy lại cấu hình LightGBM quán quân trên fold 1 (cutoff: 2017-06-12)
python -m store_sales.run --data "data" --config "configs/opt_730_l63_mcs35_reg.json" --model lightgbm --cutoff 2017-06-12 --out "runs/repro_fold1"
```

```python
import numpy as np
import lightgbm as lgb

# Nạp trực tiếp mô hình LightGBM đã lưu từ thư mục bàn giao
booster = lgb.Booster(
    model_file="reports/lightgbm/Member2_results/Checkpoint & Dự báo Validation/checkpoints/opt_730_l63_mcs35_reg_2017-07-14_lightgbm.txt"
)

# Dự báo trên không gian log1p và chuyển ngược về doanh số gốc
pred_log = np.maximum(0.0, booster.predict(X_test))
pred_sales = np.expm1(pred_log)
```

## 8. Kiểm chứng & Giới hạn

* **Kiểm chứng chống rò rỉ dữ liệu:** Toàn bộ đặc trưng trễ, thống kê cuộn, giao dịch cửa hàng và giá dầu tương lai chỉ sử dụng thông tin tại hoặc trước `cutoff`; đối với chuỗi thời gian tương lai chỉ sử dụng các biến ngoại sinh đã biết trước (`onpromotion`, lịch ngày lễ, ngày trả lương).

* **Kiểm chứng tái lập:** Mọi cấu hình đều khóa seed chuẩn xác (`seed = 42` hoặc bộ `5 seeds` cố định) cho kết quả OOF RMSLE trùng khớp tuyệt đối.

* **Giới hạn & Hướng mở rộng:** Các nhánh `Direct 16-Horizon` tốn nhiều thời gian tính toán hơn mô hình toàn cục `lag_16` do phải huấn luyện độc lập 16 mô hình theo từng chân trời dự báo; việc kết hợp hệ thống 8 nhánh Non-DL này với các mô hình chuỗi thời gian chuyên biệt (như Darts / N-DLinear) tiếp tục mở ra dư địa tối ưu hóa cho bài toán dự báo đa chân trời.