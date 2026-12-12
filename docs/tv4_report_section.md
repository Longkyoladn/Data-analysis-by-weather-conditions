# Báo Cáo Chuyên Môn Thành Viên 4 (TV4): Mô Hình Dự Đoán Mưa Ngày Tiếp Theo

> **Phạm vi tài liệu:** Nội dung chuyên môn của **TV4** (theo Mục 5.4, Mục 9.5 và Mục 9.6 của `task.md`), dùng để **TV5** biên tập trực tiếp vào báo cáo tổng kết, tích hợp Dashboard và đối chiếu số liệu toàn dự án.
> - **Phiên bản dữ liệu (`dataset_version`):** `era5_hourly_vietnam_63_locations_2010_2024_v1`
> - **Phiên bản mô hình (`model_version`):** `tv4_extended__rf__n_120__d_18__leaf_20__cw_none_v1` (`Random Forest`, 75 đặc trưng `EXTENDED`, `threshold = 0,46`, `random_seed = 42`)
> - **Mã khóa niêm phong (`lock_id`):** `lock-tv4-extended__rf__n_120__d_18__leaf_20__cw_none-20261207-v1`
> - **Nguồn dữ liệu:** Khí tượng tái phân tích từ **Earth Data Hub / DestinE** (dẫn xuất **Copernicus ERA5 / ECMWF**, Single Levels & Pressure Levels, giấy phép **CC-BY**); độ cao (`elevation`) trong `configs/locations.csv` trích từ **Open-Meteo Elevation API** (theo báo cáo TV2).
> - **Notebook đi kèm:** `notebooks/04_rain_prediction.ipynb` (vận hành chỉ đọc, tái kiểm 7/7 checksum & tính lại độc lập chỉ số trên `Test 2024`, không chấm lại Holdout).

---

## 1. Thay Đổi Và Làm Rõ Thực Tế So Với Đặc Tả Ban Đầu (`task.md`)

Tương tự phần tiền xử lý của TV2, TV4 giữ nguyên toàn bộ mục tiêu và bất biến Data Contract của `task.md`, đồng thời điều chỉnh một số chi tiết để khớp với snapshot dữ liệu thực tế `v1` và bảo đảm kỷ luật chống rò rỉ Holdout:

| Hạng mục | Đặc tả ban đầu (`task.md`) | Thực tế triển khai | Lý do kỹ thuật |
|---|---|---|---|
| **Phạm vi địa lý** | 18 thành phố (mục cũ) / 64 tỉnh thành | **63 tỉnh/thành phố** duy nhất (`configs/locations.csv` gồm 64 dòng tính cả header), tương ứng **60 ô lưới ERA5** | Khớp 100% với snapshot dữ liệu thực tế của TV1–TV2; bổ sung báo cáo độ nhạy 60 ô lưới cho 3 cặp tỉnh dùng chung ô lưới. |
| **Nguồn & giấy phép dữ liệu** | Ghi ngắn là `Open-Meteo ERA5` | Khí tượng: **Earth Data Hub / DestinE** (**Copernicus ERA5 / ECMWF**, `CC-BY`); Độ cao: **Open-Meteo Elevation API** | Bảo đảm trích dẫn đúng nguồn thực tế và giấy phép theo `manifest.json` và xác nhận của nhóm dữ liệu. |
| **Kiến trúc mã nguồn** | `src/prediction/` + notebook | Package **`src/prediction/`** (9 module) + CLI **`scripts/run_prediction.py`** + bộ test **`tests/test_prediction.py`** (22 ca) | Tách bạch đọc dữ liệu, gán nhãn, đặc trưng, chia tập, đánh giá, huấn luyện và niêm phong artifact; kiểm chứng tự động chống rò rỉ. |
| **Tách 2 pha & khóa Holdout** | Train/Val/Test cố định, không sửa sau khi xem Test | **Pha 1 (`--stage dev`)** chặn đọc `>= 2024-01-01` trước I/O, xuất mặc định sang `models/prediction_dev/`; **Pha 2 (`--stage evaluate-test`)** cấp biên nhận `COMPLETED` 1 lần duy nhất + **`--mode recover-completed`** chỉ đọc | Ngăn chặn tuyệt đối việc chấm lặp hoặc vô tình ghi đè hiện vật Holdout `Test 2024` đã niêm phong (có khóa độc quyền thư mục đích liên tiến trình và đọc snapshot khóa 1 lần). |
| **Vị trí lưu artifact nặng** | `models/prediction/` | Xuất mặc định ngoài repo (`../_work_data/models/prediction/`); bundle nén `joblib compress=3` còn **24,99 MiB** (`26.206.189 B`) | Không commit nhầm tệp nhị phân lớn; TV4 bàn giao bộ artifact và môi trường tương thích cho TV5 qua kênh nội bộ nhóm đã thống nhất, bảo toàn lock/receipt gốc. |

---

## 2. Định Nghĩa Nhãn, Quy Ước Mốc Giờ Và Chia Tập Theo Thời Gian (`PRED-01`, `PRED-03`)

### 2.1. Định nghĩa nhãn `rain_tomorrow` và kiểm soát chuỗi ngày khuyết
- **Nhãn mục tiêu:** Tại ngày quan sát `obs_date = t` của tỉnh `city_id`, `rain_tomorrow = 1` nếu `precipitation_sum(city_id, t + 1 ngày) >= 1,0 mm`, ngược lại bằng `0` (cột `rain_tomorrow` kiểu `Int8`, ngày không có `t + 1` mang `<NA>`).
- **Bảo vệ hai tầng trước ngày khuyết:** Khác với phép `shift(-1)` đơn thuần (có thể ghép sai `t` với `t + 2` nếu dữ liệu tương lai bị thiếu ngày), TV4 áp dụng:
  1. `validate_input_continuity(..., strict=True)` kiểm tra liên tục lịch từng tỉnh và dừng sớm bằng `ValueError` nếu phát hiện khoảng trống khác 1 ngày trên snapshot chuẩn.
  2. `build_strict_next_day_label` ghép theo khóa lịch tường minh `(city_id, obs_date + 1 ngày)`, trả `<NA>` tại ngày cuối chuỗi hoặc ngay trước ngày khuyết.
- **Kết quả kiểm tra trên snapshot `v1`:** Cả `63/63` tỉnh có đủ `5.479` ngày (`2010-01-01..2024-12-31`, tổng `345.177` dòng), **`0` khoảng trống khác 1 ngày**, **`0` sai lệch nhãn lịch**, đúng **`63` nhãn `<NA>`** tại `2024-12-31`.

### 2.2. Quy ước mốc giờ tích lũy (`tp` và `ssrd`)
- Trên snapshot `v1`, các tệp hourly giữ nguyên `valid_time` ERA5 (**chưa dịch `-1h`**). Hai biến tích lũy `total_precipitation_mm` (`tp`) và `solar_radiation_sum_mj` (`ssrd`) đều tuân theo quy ước **`ending at valid_time`** (giá trị tại `23:00` giờ VN là tổng tích lũy khung `22:00–23:00`).
- Do đó, một ngày quan sát `t` trong `daily_prediction_dataset.parquet` phản ánh khung **`23:00(t − 1) → 23:00(t)`** và khép sổ tại **`23:00` giờ Việt Nam ngày `t`**, **hoàn toàn không chồng lấn** với ngày mục tiêu `t + 1` (`23:00(t) → 23:00(t + 1)`). Biến `ssrd` hoàn tất tại `23:00(t)` nên hợp lệ để đưa vào bộ đặc trưng mở rộng `EXTENDED`.
- *Phân tích độ nhạy mốc giờ:* Nếu dịch `-1h` theo ngày lịch tròn `00:00–24:00` trên tập `train` (`276.003` ngày), có **`2.402` ngày (`0,8703%`)** đổi nhãn `rain_tomorrow`. Toàn bộ dự án thống nhất dùng snapshot `v1` nguyên bản để đồng bộ giữa TV2, TV3, TV4 và TV5.

### 2.3. Phân chia chặt theo thời gian & chống rò rỉ biên năm
Không sử dụng random split hay cross-validation xáo trộn ngẫu nhiên. Toàn bộ dữ liệu được tách cố định theo thời gian và **loại bỏ ngày biên có nhãn vắt sang tập sau**:

| Tập dữ liệu | Khoảng `obs_date` | Số dòng hợp lệ | Số ngày mưa (`= 1`) | Tỷ lệ mưa | Dòng loại trừ & lý do | Cohort key SHA-256 (16 hex đầu) |
|---|---|---:|---:|---:|---|---|
| **Train (`model_ready_train`)** | `2010-01-09 .. 2021-12-30` | **275.562** | 156.591 | `56,83%` | Bỏ `63` dòng `2021-12-31` (nhãn nằm ở `2022-01-01`) và `504` dòng `2010-01-01..2010-01-08` (ngày `2010-01-01` chỉ có 17 giờ `07:00–23:00` + cần 8 ngày lịch sử đủ 24 giờ cho `lag7`/`rolling7` sau `shift(1)`) | `b5f6eb6355db0a92` |
| **Validation (`model_ready_val`)** | `2022-01-01 .. 2023-12-30` | **45.927** | 26.179 | `57,00%` | Bỏ `63` dòng `2023-12-31` (nhãn nằm ở `2024-01-01` thuộc `Test`); lịch sử rolling đầu 2022 lấy hợp lệ từ cuối 2021 | `edde97c70564fda6` |
| **Test Holdout (`model_ready_test`)** | `2024-01-01 .. 2024-12-30` | **22.995** | 12.470 | `54,23%` | Nạp kèm `504` dòng lịch sử `2023-12-24..2023-12-31` chỉ để tính `lag`/`rolling`, không đưa vào đánh giá | `92530407083d5836` |
| **Inference (ngoại mẫu)** | `2024-12-31` | **63** | — (`<NA>`) | — | Không có nhãn thực tế trong snapshot; dùng dự báo cho `2025-01-01` | `N/A` |

> **Tính lại sạch trên `train-only`:** Trong báo cáo EDA của TV2 (tính trên cả kỳ `2010–2024`), xác suất chuyển trạng thái Markov là `81,51%` / `24,14%`. Khi tính lại **chỉ trên `model_ready_train` (`275.562` dòng, không gồm `2022–2024`)**, TV4 thu được **`P(Mưa ngày mai | Hôm nay mưa) = 81,31%`** và **`P(Mưa ngày mai | Hôm nay khô) = 24,60%`** (chênh lệch **`56,71 điểm %`**).

---

## 3. Kỹ Nghệ Đặc Trưng (`Feature Engineering` — `PRED-02`)

Ma trận đầu vào được chọn bằng **danh sách cho phép có thứ tự (allow-list)** và ép kiểu **`float64`** (giảm sai số làm tròn khi trượt tổng/trung bình từ `float32`). Các cột cấm **`rain_tomorrow`**, **`rain_tomorrow_precip_mm`** (lượng mưa ngày mai — rủi ro rò rỉ trực tiếp), **`split`**, **`dataset_version`**, khóa định danh (`city_id`, `obs_date`, `target_date`) và **`region`** (chỉ dùng hậu kiểm) bị tách tuyệt đối. Mọi đặc trưng `rolling` đều gọi **`shift(1)` trong từng tỉnh** trước khi tính cửa sổ 3 và 7 ngày.

Hai bộ đặc trưng được khóa trước khi thử nghiệm:

| Bộ biến | Số cột | Thành phần chi tiết |
|---|---:|---|
| **`CORE`** | **50** | **Địa lý & lịch (7):** `latitude`, `longitude`, `elevation`, `month`, `quarter`, `doy_sin`, `doy_cos`.<br>**Ngày quan sát `t` (13):** `temperature_mean`, `temperature_min`, `temperature_max`, `relative_humidity_mean`, `precipitation_sum`, `precipitation_hours`, `wind_speed_max`, `wind_sin`, `wind_cos`, `pressure_mean`, `cloud_cover_mean`, `rain_today`, `diurnal_temp_range`.<br>**Biến trễ `lag` (22):** `lag 1, 2, 3, 7` của `precipitation_sum`, `precipitation_hours`, `relative_humidity_mean`, `temperature_mean`, `pressure_mean` (20) + `cloud_cover_mean_lag1` + `rain_today_lag1`.<br>**Trung bình/tổng trượt `shift(1)` (8):** `precipitation_sum_roll_sum_{3,7}`, `precipitation_sum_roll_mean_{3,7}`, `relative_humidity_mean_roll_mean_{3,7}`, `temperature_mean_roll_mean_{3,7}`. |
| **`EXTENDED-only`** *(bổ sung)* | **25** | **7 biến synoptic & nhiệt động lực ngày `t`:** `dewpoint_mean`, `dewpoint_depression`, `pressure_msl_mean`, `wind_speed_mean_kmh`, `cape_max`, `tcwv_mean`, `solar_radiation_sum_mj`.<br>**12 biến trễ `lag 1, 2, 3, 7`:** của `dewpoint_depression`, `tcwv_mean`, `pressure_msl_mean`.<br>**6 biến trượt `shift(1)` (3 và 7 ngày):** của `dewpoint_depression`, `tcwv_mean`, `pressure_msl_mean`. |
| **`EXTENDED`** *(tổng)* | **75** | `CORE (50) + EXTENDED-only (25)` — `feature_names_sha256 = 3fa41c4b757d8de3...` |

**Tiền xử lý (`preprocessor`):** Mọi bộ tiền xử lý chỉ `fit` trên `model_ready_train` và không thực hiện điền khuyết (`SimpleImputer` không được sử dụng); mọi ma trận đầu vào chứa giá trị `NaN` hoặc vô hạn (`±Inf`) đều bị **từ chối bằng `ValueError`** cả lúc huấn luyện lẫn lúc suy luận:
- `Logistic Regression`: **`StandardScaler()`** (`fit` chỉ trên `model_ready_train`).
- `Decision Tree` và `Random Forest`: **`FunctionTransformer(validate=False)`** (pass-through giữ nguyên `float64`, không chuẩn hóa biên độ vì mô hình cây bất biến với phép biến đổi đơn điệu).

---

## 4. So Sánh Baseline, Lưới 88 Mô Hình & Chọn Ngưỡng Trên `Validation` (`PRED-04..07`)

### 4.1. Kết quả 3 Baseline đóng băng trên `Validation (2022–2023, n = 45.927)`
Cả 3 baseline đều fit duy nhất trên `model_ready_train` (`275.562` dòng) và lưu trong `baselines_bundle.json` (`29.864 B`):

| Baseline | Mô tả | Ngưỡng | `PR-AUC` | `ROC-AUC` | `F1` | `Precision` | `Recall` | `Accuracy` | `Brier` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BL-1 Majority** | Luôn dự đoán lớp phổ biến (`1`, tỷ lệ train `0,5683`) | `0,50` | `0,5700` | `0,5000` | `0,7261` | `0,5700` | `1,0000` | `0,5700` | `0,4300` |
| **BL-2 Prior (mặc định)** | Tần suất mưa lịch sử theo `756` ô `(city_id × month)` | `0,50` | `0,8486` | `0,8092` | `0,7698` | `0,7746` | `0,7650` | `0,7392` | `0,1762` |
| **BL-2 Prior (val opt)** | Cùng xác suất `BL-2`, ngưỡng tối ưu `F1` trên `Val` | `0,42` | `0,8486` | `0,8092` | `0,7801` | `0,7176` | `0,8545` | `0,7254` | `0,1762` |
| **BL-3 Persistence** | Dự đoán theo trạng thái hôm nay (`rain_today`) | `0,50` | `0,7773` | `0,7932` | `0,8221` | `0,8222` | `0,8220` | `0,7972` | `0,1609` |

### 4.2. So sánh lưới cố định 88 cấu hình trên `Validation`
Thử nghiệm **88 cấu hình** (`random_seed = 42`, đầy đủ trong `validation_comparison.csv` — `88 × 43` cột): `Logistic Regression` (**16** = 8 `CORE` + 8 `EXTENDED`), `Decision Tree` (**48** = 24 `CORE` + 24 `EXTENDED`) và `Random Forest` (**24** = 12 `CORE` + 12 `EXTENDED`). Bảng dưới tóm tắt **cấu hình tốt nhất của từng cặp `(họ mô hình × bộ biến)`**:

| Mã ứng viên (`candidate_id`) | Họ mô hình | Bộ biến (`p`) | `Val PR-AUC` | `Val ROC-AUC` | `Val Brier` | `Val F1 (0,50)` | Ngưỡng opt | `Val F1 (opt)` | Thời gian fit (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`extended__rf__n_120__d_18__leaf_20__cw_none`** | **Random Forest** | **`EXTENDED` (75)** | **`0,915923`** | **`0,896196`** | **`0,128687`** | **`0,842670`** | **`0,46`** | **`0,844413`** | `91,18` |
| `core__rf__n_120__d_18__leaf_20__cw_none` | Random Forest | `CORE` (50) | `0,914145` | `0,893632` | `0,130070` | `0,840553` | `0,46` | `0,841877` | `74,29` |
| `extended__lr__c_1__cw_balanced` | Logistic Regression | `EXTENDED` (75) | `0,911321` | `0,890277` | `0,133492` | `0,830502` | `0,36` | `0,839627` | `7,36` |
| `core__lr__c_1__cw_balanced` | Logistic Regression | `CORE` (50) | `0,908298` | `0,886241` | `0,135887` | `0,827431` | `0,39` | `0,836580` | `2,74` |
| `core__dt__d_10__leaf_100__cw_none` | Decision Tree | `CORE` (50) | `0,898874` | `0,879315` | `0,138483` | `0,831311` | `0,43` | `0,832458` | `15,14` |
| `extended__dt__d_10__leaf_100__cw_balanced` | Decision Tree | `EXTENDED` (75) | `0,898161` | `0,879748` | `0,139331` | `0,825399` | `0,35` | `0,835391` | `26,58` |

**Nhận xét lựa chọn mô hình:**
- *Phân biệt bảng xếp hạng và bộ chọn chính thức:* Bảng trên tóm tắt cấu hình cao nhất theo thuần `val_pr_auc` (phá hòa hiển thị bằng `val_brier_score`) trong từng cặp `(họ mô hình × bộ biến)`. Về `PR-AUC` và `ROC-AUC` trên `Validation`, đại diện tốt nhất của cả 3 họ mô hình đều cao hơn cả 3 baseline (`PR-AUC` tăng từ **`+0,0503`** ở `DT CORE` tới **`+0,0673`** ở `RF EXTENDED` so với `BL-2 Prior 0,8486`; `F1` tại ngưỡng tối ưu `Val` đều vượt `BL-3 Persistence 0,8221`).
- Bổ sung 25 biến synoptic/nhiệt động lực (`EXTENDED`) cải thiện đồng thời `PR-AUC`, `ROC-AUC`, `F1 (opt)` và `Brier` cho cả `Logistic Regression` (`+0,0030` PR-AUC) và `Random Forest` (`+0,0018` PR-AUC) trên tập `Validation`.
- **Quy tắc chọn mô hình chính thức (`src.prediction.evaluate.select_best_candidate`, bất biến theo thứ tự dòng):** Dùng hai ngưỡng dung sai **neo theo giá trị lớn nhất** **`ap_tol = 0,002`** và **`roc_tol = 0,002`** với **biên nghiêm ngặt** (`best − score < tol`, so sánh bằng số thập phân chính xác `Decimal`), rồi phá hòa theo **8 khóa từ điển** `(feature_set_rank [core < extended], model_family_rank [logistic_regression < decision_tree < random_forest], -val_pr_auc, -val_roc_auc, +val_brier_score, complexity_key, class_weight_rank [none < balanced], candidate_id)` *(các chỉ số làm tròn 12 chữ số thập phân trước khi so khóa)*:
  1. **Vòng 1 (`pool_1`, `ap_tol = 0,002`):** So với `best_pr_auc = 0,915923`, có **8 ứng viên** lọt vào `pool_1` (`1` `core` RF là `core__rf__n_120__d_18__leaf_20__cw_none` và `7` `extended` RF).
  2. **Vòng 2 (`pool_2`, `roc_tol = 0,002`):** So với `best_pool_1_roc_auc = 0,896196`, `core__rf__n_120__d_18__leaf_20__cw_none` (`val_roc_auc = 0,893632`, kém **`0,002564 >= 0,002`**) bị loại, còn lại **7 ứng viên** `extended` RF.
  3. **Phá hòa 8 khóa trên `pool_2`:** Cả 7 ứng viên hòa nhau ở khóa 1 (`extended`) và khóa 2 (`random_forest`), nên được phân định duy nhất ở **khóa 3 (`-val_pr_auc`)** với mã lý do **`pool_2_tie_break:val_pr_auc`**. Ứng viên được chọn là **`extended__rf__n_120__d_18__leaf_20__cw_none`** (`n_estimators=120`, `max_depth=18`, `min_samples_leaf=20`, `max_features="sqrt"`, `class_weight=None`, `1.017.752` nút; `val_pr_auc = 0,915923`, cao hơn ứng viên đứng thứ hai `extended__rf__n_120__d_18__leaf_20__cw_balanced` `0,915312` là `+0,000611`).
- Trên độ nhạy 60 ô lưới ở `Validation`, mô hình chọn vẫn giữ kết quả ổn định (`PR-AUC = 0,916984`, `ROC-AUC = 0,896473`, `F1_opt = 0,845880`, `Brier = 0,128315`).
- Đo dung lượng lưu trữ (`joblib`): không nén `compress=0` là `77,702 MiB` (`81.476.907 B`), nén **`compress=3`** giảm `3,109×` xuống **`24,992 MiB`** (`26.206.189 B` ở bản đóng gói niêm phong), thời gian tải `~0,63 s`, sai số xác suất sau reload `3,33e-16 <= 1e-12`.

### 4.3. Chọn ngưỡng quyết định (`threshold = 0,46`) trên `Validation`
Quét **91 ngưỡng** từ `0,05` đến `0,95` (bước `0,01`, lưu tại `threshold_sweep_val.csv`, minh họa ở `val_pr_and_threshold_sweep.png`). Trích đoạn quanh đỉnh `F1`:

| `threshold` | `Val F1` | `Val Recall` | `Val Precision` | `Val Accuracy` | Ghi chú |
|---:|---:|---:|---:|---:|---|
| `0,44` | `0,842992` | `0,882921` | `0,806518` | `0,812529` | Thiên về Recall hơn |
| `0,45` | `0,843706` | `0,879254` | `0,810921` | `0,814314` | Cận đỉnh |
| **`0,46`** | **`0,844413`** | **`0,875282`** | **`0,815648`** | **`0,816143`** | **Ngưỡng được khóa (`locked_selection.json`)** |
| `0,47` | `0,844407` | `0,870163` | `0,820132` | `0,817210` | Thấp hơn `0,000006` |
| `0,50` | `0,842670` | `0,854387` | `0,831271` | `0,818146` | Ngưỡng mặc định (`−0,001743 F1`) |

Ngưỡng **`0,46`** được niêm phong trong `locked_selection.json` **trước khi mở tập `Test 2024`** (`confusion_matrix_opt` trên `Val`: `TN = 14.569`, `FP = 5.179`, `FN = 3.265`, `TP = 22.914`).

---

## 5. Kết Quả Đánh Giá Holdout `Test 2024` (1 Lần Duy Nhất — `PRED-08`)

Sau khi phê duyệt khóa niêm phong (`approved_by_user = true`), tập **`Test 2024` (`22.995` dòng, `2024-01-01..2024-12-30`, `12.470` ngày mưa = `54,23%`)** được đánh giá **đúng một lần** qua `--stage evaluate-test --mode evaluate` (biên nhận `COMPLETED`: `test_eval_receipt__5801293fb62addc47bd597f9de4f49a3.json`). Không điều chỉnh bất kỳ siêu tham số hay ngưỡng nào sau bước này.

### 5.1. So sánh tổng thể với 3 Baseline trên `Test 2024` (`n = 22.995`)

| Mô hình | Ngưỡng | `PR-AUC` | `ROC-AUC` | `F1` | `Precision` | `Recall` | `Accuracy` | `Brier` *(↓ tốt)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Final RF (EXTENDED, 75 biến)`** | **`0,46`** | **`0,9201`** *(0,920062)* | **`0,9135`** *(0,913458)* | **`0,8488`** *(0,848793)* | `0,8173` *(0,817345)* | `0,8828` *(0,882759)* | **`0,8294`** *(0,829441)* | **`0,1186`** *(0,118576)* |
| `BL-3 Persistence` (`rain_today`) | `0,50` | `0,7786` | `0,8118` | `0,8277` | **`0,8279`** | `0,8276` | `0,8132` | `0,1526` |
| `BL-2 Prior` (`city×month`, mặc định) | `0,50` | `0,8467` | `0,8334` | `0,7825` | `0,7687` | `0,7968` | `0,7598` | `0,1664` |
| `BL-2 Prior` (`city×month`, val opt) | `0,42` | `0,8467` | `0,8334` | `0,7751` | `0,6975` | `0,8721` | `0,7255` | `0,1664` |
| `BL-1 Majority` (luôn mưa) | `0,50` | `0,5423` | `0,5000` | `0,7032` | `0,5423` | **`1,0000`** | `0,5423` | `0,4577` |

- **So sánh theo từng chỉ số trên `Test 2024`:** `Final RF` vượt cả 3 baseline trên **5 chỉ số tổng hợp và hiệu chỉnh**: **`+0,0734 PR-AUC`** (so với `BL-2 Prior`), **`+0,0801 ROC-AUC`** (so với `BL-2 Prior`), **`+0,0211 F1`** (so với `BL-3 Persistence`), **`+0,0163 Accuracy`** (so với `BL-3 Persistence`) và giảm **`−0,0340 Brier`** (so với `BL-3 Persistence`). Đổi lại, tại ngưỡng `0,46`, **`Precision` (`0,8173`) thấp hơn `BL-3 Persistence` (`0,8279`, `−0,0105`)** và **`Recall` (`0,8828`) thấp hơn `BL-1 Majority` (`1,0000`, `−0,1172`)** *(do `Majority` luôn dự báo dương cho mọi ngày)*.
- **Ma trận nhầm lẫn (`Confusion Matrix`, `thr = 0,46`):** `TN = 8.065` (`76,63%` ngày khô đúng), **`FP = 2.460`** (`23,37%` báo động giả), **`FN = 1.462`** (`11,72%` bỏ sót mưa), `TP = 11.008` (`88,28%` ngày mưa đúng).
- **Độ hiệu chỉnh xác suất (từ `error_analysis_summary.json`):** `ECE (10 bins) = 0,0291` (`0,029141`).

### 5.2. Dịch chuyển hiệu năng từ `Validation (2022–2023)` sang `Test (2024)`

| Chỉ số | `Validation (2022–2023)` | `Test (2024)` | Chênh lệch (`Test − Val`) |
|---|---:|---:|---:|
| Tỷ lệ mưa dương (`positive_rate`) | `57,00%` | `54,23%` | `−2,77 điểm %` |
| `PR-AUC` | `0,9159` | `0,9201` | **`+0,0041`** |
| `ROC-AUC` | `0,8962` | `0,9135` | **`+0,0173`** |
| `F1` (`thr = 0,46`) | `0,8444` | `0,8488` | **`+0,0044`** |
| `Precision` | `0,8156` | `0,8173` | `+0,0017` |
| `Recall` | `0,8753` | `0,8828` | `+0,0075` |
| `Accuracy` | `0,8161` | `0,8294` | `+0,0133` |
| `Brier score` *(↓ tốt)* | `0,1287` | `0,1186` | **`−0,0101`** |

*Quan sát định lượng:* Tỷ lệ ngày mưa trên `Test (2024)` thấp hơn `Validation (2022–2023)` `−2,77 điểm %`, nhưng cả 7 chỉ số đánh giá của `Final RF` đều cao hơn nhẹ (tương tự, `BL-3 Persistence` cũng tăng từ `Val F1 = 0,8221 / Brier = 0,1609` lên `Test F1 = 0,8277 / Brier = 0,1526`). Chênh lệch `Test > Val` trên một năm duy nhất cho thấy chưa ghi nhận suy giảm hiệu năng khi chuyển sang năm `2024`, nhưng **không đủ để kết luận mô hình hoàn toàn không quá khớp** trong các năm khác (và nguyên nhân khí hậu phía sau độ khô năm `2024`, như khả năng ảnh hưởng của pha El Niño đầu năm, cần được xem là **giả thuyết bối cảnh** vì chưa được kiểm định nhân quả riêng trong phạm vi báo cáo này).

### 5.3. Phân rã theo 4 mùa (`target_date`)

| Mùa (`target_date`) | Số mẫu (`n`) | Tỷ lệ mưa | `PR-AUC` | `ROC-AUC` | `Precision` | `Recall` | `F1` | `Brier` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`DJF`** (Đông: T12, T1, T2) | `5.670` | `34,02%` | `0,8498` | `0,9134` | `0,7685` | `0,7278` | `0,7476` | `0,1148` |
| **`MAM`** (Xuân / chuyển mùa: T3–T5) | `5.796` | `39,01%` | `0,8429` | `0,8980` | `0,7470` | `0,8147` | `0,7794` | `0,1300` |
| **`JJA`** (Hè / mùa mưa: T6–T8) | `5.796` | `79,55%` | `0,9491` | `0,8428` | `0,8584` | `0,9493` | `0,9015` | `0,1160` |
| **`SON`** (Thu: T9–T11) | `5.733` | `64,00%` | `0,9418` | `0,9113` | `0,8305` | `0,9226` | `0,8741` | `0,1134` |

### 5.4. Phân rã theo 8 vùng khí hậu *(hậu kiểm, không đưa vào feature)*

| Vùng khí hậu | Số mẫu (`n`) | Tỷ lệ mưa | `PR-AUC` | `ROC-AUC` | `Precision` | `Recall` | `F1` | `Brier` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Đồng bằng sông Cửu Long** | `4.745` | `56,27%` | **`0,9530`** | **`0,9522`** | **`0,8671`** | **`0,9603`** | **`0,9113`** | **`0,0805`** |
| Đông Nam Bộ | `2.190` | `51,96%` | `0,9360` | `0,9436` | `0,8329` | `0,9464` | `0,8861` | `0,0940` |
| Tây Nguyên | `1.825` | `51,56%` | `0,9462` | `0,9480` | `0,8559` | `0,9150` | `0,8844` | `0,0892` |
| Đông Bắc Bộ | `3.285` | `57,99%` | `0,9247` | `0,9022` | `0,8210` | `0,8740` | `0,8467` | `0,1256` |
| Tây Bắc Bộ | `2.190` | `54,89%` | `0,9164` | `0,9030` | `0,8065` | `0,8702` | `0,8371` | `0,1267` |
| Duyên hải Nam Trung Bộ | `2.920` | `57,05%` | `0,9022` | `0,8774` | `0,7884` | `0,8655` | `0,8252` | `0,1411` |
| Đồng bằng sông Hồng | `3.650` | `49,21%` | `0,8720` | `0,8775` | `0,7746` | `0,7979` | `0,7861` | `0,1439` |
| **Bắc Trung Bộ** | `2.190` | `52,60%` | `0,8664` | `0,8484` | `0,7616` | `0,7986` | **`0,7797`** | `0,1593` |

*Quan sát theo vùng & giả thuyết bối cảnh:* Trên `Test 2024`, ba vùng phía Nam và Tây Nguyên đạt hiệu năng cao nhất (`F1 = 0,8844–0,9113`, `Brier = 0,0805–0,0940`), còn **Bắc Trung Bộ** (`F1 = 0,7797`, `Brier = 0,1593`) và **Đồng bằng sông Hồng** (`F1 = 0,7861`, `Brier = 0,1439`) đạt mức thấp nhất. *Giả thuyết khí tượng (phù hợp mô tả mùa vụ ở báo cáo EDA TV2, chưa kiểm định nhân quả riêng trong mô hình):* sự phân tách mùa mưa–khô rõ nét ở Nam Bộ/Tây Nguyên giúp tín hiệu liên tục dễ học hơn so với chế độ thời tiết pha trộn giữa không khí lạnh, địa hình Trường Sơn và nhiễu động nhiệt đới ở Bắc Trung Bộ và Đồng bằng sông Hồng.

### 5.5. Độ nhạy **60 ô lưới ERA5** & xếp hạng **63 tỉnh**
- **Độ nhạy 60 ô lưới (`metrics_60_grids.csv`):** Hai cách đánh giá `sample_weight_60_grids` (trọng số `0,5` cho mỗi tỉnh thuộc 3 cặp trùng) và `single_representative_60_grids` (giữ 1 đại diện, `eff_n = 21.900`, `11.929` dương = `54,47%`) cho kết quả **trùng khớp hoàn toàn**: **`PR-AUC = 0,9210`** (`+0,0009` so với 63 tỉnh), **`ROC-AUC = 0,9136`**, **`F1 = 0,8499`** (`+0,0011`), **`Brier = 0,1183`**. Cả 3 cặp tỉnh trùng (`binh_duong/dong_nai`, `nam_dinh/thai_binh`, `phu_tho/vinh_phuc`, `365` ngày/cặp) có `labels_identical = True`, `preds_identical = True`, **`max_prob_abs_diff = 0,0`**.
- **63 tỉnh (`metrics_by_city.csv`):** `F1` dao động từ **`0,7352`** đến **`0,9339`** (trung vị `0,8392`, trung bình `0,8456`); `PR-AUC` từ **`0,8020`** đến **`0,9685`** (trung vị `0,9188`).
  - **Top 5 `F1` cao nhất:** Sóc Trăng (`0,9339`), Cà Mau (`0,9289`), Bạc Liêu (`0,9269`), Hà Giang (**`0,9163`**, giá trị gốc `0,916350`, `PR-AUC` cao nhất `0,9685`), Hậu Giang (`0,9144`).
  - **Bottom 5 `F1` thấp nhất:** Thanh Hóa (`0,7352`), Nghệ An (`0,7385`, `PR-AUC` thấp nhất `0,8020`), Hà Tĩnh (`0,7594`), Ninh Thuận (`0,7614`), Ninh Bình (`0,7667`).

---

## 6. Phân Tích Lỗi (`Error Analysis`) & Độ Quan Trọng Đặc Trưng

1. **Cơ cấu lỗi & dải xác suất cận ngưỡng:** Tổng cộng có **`3.922 / 22.995` lỗi (`17,06%`)**, gồm **`FP = 2.460` (`62,72%`)** và **`FN = 1.462` (`37,28%`)**. Riêng dải xác suất cận ngưỡng **`[0,36, 0,56]`** chỉ chiếm **`12,42%`** tổng số ngày (`2.857` mẫu) nhưng tập trung tới **`32,48%` tổng số lỗi (`1.274 / 3.922`, tỷ lệ sai `44,59%`)**. Ở hai cực xác suất, tỷ lệ lỗi thấp hơn rõ rệt (`[0,0, 0,1)`: lỗi `1,03%`, độ lệch hiệu chỉnh `0,0365`; `[0,9, 1,0]`: lỗi `3,40%`, độ lệch hiệu chỉnh `0,0170`); độ lệch hiệu chỉnh lớn nhất nằm ở khoảng `[0,1, 0,2)` (`0,0764`), tổng hợp `ECE (10 bins) = 0,0291` (`error_analysis_summary.json`).
2. **Động học lỗi theo 12 tháng (`2024`):**
   - **Tháng `4/2024`** có tỷ lệ ngày mưa thấp nhất năm (`16,77%`, `317/1.890` mẫu) và **`F1` thấp nhất (`0,5607`, `PR-AUC = 0,6273`)**, trong khi `ROC-AUC` vẫn đạt `0,8656` *(giả thuyết bối cảnh: trùng giai đoạn ít mưa cuối mùa khô 2024; tỷ lệ lớp dương thấp làm `Precision`/`F1` nhạy mạnh với `FP = 181`)*.
   - **Tháng `5/2024` (`21,40%` lỗi) và tháng `11/2024` (`22,80%` lỗi)** có tỷ lệ sai tổng cao nhất, trùng với bước nhảy mạnh của tỷ lệ ngày mưa (`5/2024`: tăng từ `16,77%` lên `76,45%`; `11/2024`: giảm từ `67,74%` xuống `39,58%`; *giả thuyết bối cảnh: gắn với giai đoạn chuyển mùa*).
   - **Tháng `7/2024` (`F1 = 0,9242`, lỗi `13,31%`, tỷ lệ mưa `86,07%`) và tháng `9/2024` (`F1 = 0,9268`, lỗi `13,02%`, tỷ lệ mưa `84,55%`)** ghi nhận `F1` cao nhất và tỷ lệ lỗi thấp nhất năm.
3. **Độ quan trọng đặc trưng (`Gini importance`, `feature_importances.csv`):**
   - **50 biến `CORE`** đóng góp **`76,03%`**; **25 biến `EXTENDED-only`** đóng góp **`23,97%`** (**7/20 biến top đầu** là biến mở rộng).
   - **Top 10 biến:** `precipitation_sum` (`0,1616`), `rain_today` (`0,1107`), `precipitation_hours` (`0,0962`), `relative_humidity_mean` (`0,0426`), **`dewpoint_depression`** (`0,0375` — *mở rộng*), `precipitation_sum_lag1` (`0,0324`), **`tcwv_mean`** (`0,0317` — *mở rộng*), `precipitation_sum_roll_sum_7` (`0,0247`), `precipitation_sum_roll_mean_7` (`0,0207`), `precipitation_hours_lag1` (`0,0204`). Kế tiếp có `cloud_cover_mean` (`0,0198`), **`cape_max`** (`0,0195` — *mở rộng*), `pressure_msl_mean` (`0,0125`), `dewpoint_mean` (`0,0124`).

### Danh mục biểu đồ chính thức (`../_work_data/figures/prediction/`, 6 PNG)
- `val_pr_and_threshold_sweep.png` — Đường cong PR & quét 91 ngưỡng tối ưu `F1` trên `Validation (2022–2023)`.
- `test_confusion_and_baseline_comparison.png` — Confusion Matrix & so sánh `Final RF` với các Baseline trên `Test 2024`.
- `test_pr_roc_curves.png` — Đường cong Precision–Recall và ROC trên `Test 2024`.
- `test_calibration_and_prob_dist.png` — Biểu đồ hiệu chỉnh xác suất (10 bins, `ECE = 0,0291`) & phân bố `prob_rain`.
- `test_season_region_60grid.png` — Hiệu năng theo 4 mùa (`target_date`), 8 vùng khí hậu & đối chiếu 63 tỉnh vs 60 ô lưới.
- `test_city_performance_and_importance.png` — Xếp hạng tỉnh theo `F1` & Top đặc trưng quan trọng (`Gini`).

---

## 7. Hợp Đồng Artifact & Tích Hợp Dashboard (`TV4 → TV5`, `PRED-09`)

### 7.1. Danh sách hiện vật công bố (`../_work_data/models/prediction/`, 12 tệp)

| Tệp | Dung lượng | Nhóm | Nội dung / Vai trò cho TV5 |
|---|---:|---|---|
| `rain_model_bundle.joblib` | `26.206.189 B` | Đóng gói | 21 khóa (đủ 7 khóa bắt buộc Mục 5.4: `model`, `preprocessor`, `feature_names`, `threshold`, `dataset_version`, `model_version`, `created_at` + provenance) |
| `metrics.json` | `4.669 B` | Test 2024 | Đủ 11 khóa bắt buộc Mục 5.4 + `confusion_matrix`, `brier_score`, `baselines_test`, `split_counts`, `library_versions` |
| `metrics_by_city.csv` | `13.781 B` | Test 2024 | Hiệu năng 63 tỉnh (phục vụ bản đồ & bảng lọc tỉnh) |
| `metrics_by_season.csv` | `1.001 B` | Test 2024 | Hiệu năng 4 mùa theo `target_date` (`DJF`, `MAM`, `JJA`, `SON`) |
| `metrics_by_region.csv` | `1.849 B` | Test 2024 | Hiệu năng 8 vùng khí hậu (hậu kiểm) |
| `metrics_60_grids.csv` | `621 B` | Test 2024 | Độ nhạy 60 ô lưới ERA5 (`sample_weight` & `single_representative`) |
| `test_predictions.parquet` | `246.057 B` | Test 2024 | `22.995 × 10` cột (`city_id`, `obs_date`, `target_date`, `region`, `y_true`, `prob_rain`, `pred_rain`, `threshold`, `dataset_version`, `model_version`) |
| `inference_2024_12_31_features.parquet` | `77.425 B` | Suy luận | `63 × 79` cột (`4` metadata + `75` feature `EXTENDED`, **`0` cột nhãn**) cho ngày `2025-01-01` |
| `baselines_bundle.json` | `29.864 B` | Dev | Tham số 3 baseline đóng băng từ `train` |
| `validation_comparison.csv` | `74.018 B` | Dev | Bảng so sánh đủ `88 × 43` cấu hình trên `Validation` |
| `threshold_sweep_val.csv` | `7.377 B` | Dev | Quét `91` ngưỡng `0,05..0,95` trên `Validation` |
| `locked_selection.json` | `2.339 B` | Khóa | Bản ghi khóa mô hình, ngưỡng `0,46`, `approved_by_user = true` & checksum nguồn gốc |

*(Bổ sung 5 tệp phân tích lỗi chi tiết tại `../_work_data/t011_error_analysis/`: `error_analysis_by_month.csv`, `error_analysis_by_prob_bin.csv`, `error_analysis_city_ranking.csv`, `feature_importances.csv`, `error_analysis_summary.json`.)*

### 7.2. Quy tắc gọi suy luận offline cho Dashboard (`TV5`)
- **Kiểm tra phiên bản & tính hữu hạn bắt buộc:** `load_model_bundle` và `predict_rain` **từ chối bằng `ValueError`** nếu `dataset_version` không khớp; `predict_rain` mặc định từ chối mọi cột cấm (`reject_forbidden_cols=True`), cột thừa (`allow_extra_cols=False`) và mọi giá trị đặc trưng không hữu hạn (`NaN`/`±Inf`).
- **Tạo dòng suy luận mới cho 1 tỉnh:** Gọi `src.prediction.features.build_single_city_inference_row(df_history, city_id, obs_date, expected_dataset_version, feature_set="extended")` — yêu cầu `df_history` chỉ chứa **duy nhất 1 tỉnh (`city_id`)** và **đúng `8` ngày lịch sử liên tiếp** `[obs_date − 7 ngày .. obs_date]` (mặc định `require_full_24h=True`, đòi hỏi có cột `hours_in_day` đủ 24 giờ cho cả 8 ngày). Caller **phải tự cắt đúng cửa sổ 8 ngày** trước khi gọi; truyền thiếu (`7` ngày) hoặc dư (`9` ngày) đều bị **từ chối bằng `ValueError`**.

```python
import json
from pathlib import Path
import pandas as pd
from src.prediction.artifacts import load_model_bundle, predict_rain, verify_bundle_matches_metrics
from src.prediction.config import DATASET_VERSION

art_dir = Path("../_work_data/models/prediction")  # hoặc Path("models/prediction") khi đóng gói
bundle = load_model_bundle(art_dir / "rain_model_bundle.joblib", expected_dataset_version=DATASET_VERSION)
metrics = json.loads((art_dir / "metrics.json").read_text(encoding="utf-8"))
verify_bundle_matches_metrics(bundle, metrics)

inf_df = pd.read_parquet(art_dir / "inference_2024_12_31_features.parquet")
preds = predict_rain(bundle, inf_df, expected_dataset_version=DATASET_VERSION)
# Cột trả về: city_id, obs_date, target_date, prob_rain (float64), pred_rain (int8), threshold, dataset_version, model_version
```

### 7.3. Minh họa suy luận ngoại mẫu `2024-12-31 → 2025-01-01`
Chạy `predict_rain` trên `inference_2024_12_31_features.parquet` *(chưa có nhãn thực tế `2025-01-01` trong snapshot `v1` nên đây là minh họa suy luận, không phải đánh giá độ chính xác)* cho **`16 / 63` tỉnh dự báo mưa** (`prob_rain ∈ [0,0492, 0,9740]`). **12/16 tỉnh dự báo mưa tập trung dọc miền Trung** (`8/8` tỉnh Duyên hải Nam Trung Bộ và `4` tỉnh Nam Bắc Trung Bộ: Hà Tĩnh, Quảng Bình, Quảng Trị, Thừa Thiên Huế; cao nhất Phú Yên `0,9740`, Bình Định `0,9599`, Thừa Thiên Huế `0,9241`), kèm Tây Nguyên (`2`), Tây Bắc Bộ (`1` — Lào Cai) và ĐBSCL (`1` — Bến Tre); các tỉnh Đồng bằng sông Hồng và Đông Bắc Bộ có xác suất thấp (Hải Phòng `0,0492`, Quảng Ninh `0,0519`, Lạng Sơn `0,0558`). *(Lưu ý: sự tập trung dự báo ở miền Trung phù hợp về mặt mô tả với mẫu hình mùa Đông thường gặp trong EDA, không phải kiểm chứng nhân quả hay xác nhận mưa thực tế ngày `2025-01-01`.)*

---

## 8. Kiểm Thử Tự Động Và Lệnh Tái Lập

- **Kiểm thử đơn vị tự động (`python -m pytest --strict-markers -q`):**
  - `tests/test_prediction.py`: **`22/22` PASS** (4 nhóm: `stage_data` 7 ca chống rò rỉ tương lai/rolling/2024 và đường dẫn mặc định, `stage_train` 1 ca `train-only`, `stage_select` 12 ca phá hòa/khóa 1 lần/chặn chấm lặp/recovery chỉ đọc và cohort chuẩn, `stage_artifact` 2 ca hợp đồng suy luận & parity reload).
  - `tests/test_preprocessing.py`: **`22/22` PASS**.
  - Lần kiểm chứng bản sửa review dùng Python 3.13.18, pandas 3.1.2, scikit-learn 1.10.0; có cảnh báo deprecation, không có test thất bại. Tests dùng dữ liệu/artifact tổng hợp, **không tái chấm holdout thật hay tái tạo các số liệu mô hình trong báo cáo**.
- **Đầu vào TV4 mặc định** là `<repo>/data/processed/tv4_prediction/daily_prediction_dataset.parquet`, khớp đầu ra TV2. Không còn mặc định đọc `../_work_data/processed/`. Đầu ra model/figures và registry vẫn nằm ngoài repo như trước.
- **Cohort holdout:** evaluator mặc định đối chiếu tập `city_id` trong `configs/locations.csv` (63 tỉnh) trước khi tạo đặc trưng/chấm điểm; thiếu hoặc thay thế cả một tỉnh làm lần chạy thất bại, không được niêm phong `COMPLETED`. Tham số cohort nhỏ chỉ phục vụ kiểm thử tổng hợp qua API; CLI chính thức không cung cấp tùy chọn bỏ kiểm tra này.
- **Chế độ khôi phục chỉ đọc (khuyến nghị khi kiểm tra lại, không chấm lại `Test 2024`):**
  ```powershell
  py -3.13 scripts/run_prediction.py --stage evaluate-test --mode recover-completed `
    --lock-file ..\_work_data\models\prediction\locked_selection.json `
    --output-dir ..\_work_data\models\prediction
  ```
- **Chạy lại pha Dev cô lập** *(xuất mặc định sang `..\_work_data\models\prediction_dev`, chặn ghi đè bản đã niêm phong)*:
  ```powershell
  py -3.13 scripts/run_prediction.py --stage dev
  ```
  Nếu dữ liệu TV2 nằm ngoài đường dẫn mặc định:
  ```powershell
  py -3.13 scripts/run_prediction.py --stage dev `
    --dataset-path D:\weather-data\processed\tv4_prediction\daily_prediction_dataset.parquet
  ```

**Lưu ý bàn giao:** TV4 cung cấp gói `H06` gồm model, kết quả, môi trường và
hướng dẫn suy luận cho TV5 qua kênh nội bộ đã thống nhất, không yêu cầu TV5
chấm lại holdout. Recovery cần receipt gốc và đúng đường dẫn tuyệt đối đã
công bố; copy artifact sang thư mục mới không bảo đảm recovery.
Xem [quy trình bàn giao nội bộ](data_artifact_delivery.md).

---

## 9. Giới Hạn Dự Đoán Và Khuyến Nghị

1. **Độ phân giải lưới ERA5 (`0,25° × 0,25°` ~27 km):** Làm trơn địa hình và làm 3 cặp tỉnh trùng ô lưới (`60` ô duy nhất trên `63` tỉnh). Dashboard cần gắn ghi chú cho 3 cặp tỉnh này.
2. **Thiên lệch mưa phùn tái phân tích (`Model Drizzle Bias`):** ERA5 có xu hướng ước cao số ngày mưa nhẹ (`>= 1 mm`) ở vùng núi so với trạm mặt đất và làm dịu đỉnh mưa đối lưu cục bộ.
3. **Suy giảm ở tháng chuyển mùa & miền Trung:** Tháng `4/2024` (`F1 = 0,5607`), hai tháng giao mùa `5/2024` (`21,40%` lỗi) & `11/2024` (`22,80%` lỗi) và vùng **Bắc Trung Bộ** (`F1 = 0,7797`) là các điểm yếu chính. Hướng cải thiện tương lai: thử ngưỡng thích ứng theo vùng/mùa trên `Validation`, bổ sung đặc trưng gradient khí áp/gió tầng `850/500 hPa` và hiệu chỉnh xác suất (Platt / Isotonic).
4. **Bất định cận ngưỡng `[0,36, 0,56]`:** Chứa `32,48%` tổng lỗi → Dashboard cần **hiển thị trực tiếp xác suất `prob_rain` và dải cảnh báo bất định** thay vì chỉ hiện nhãn `Mưa / Không mưa`.
5. **Diễn giải `Gini importance`:** Random Forest chia sẻ điểm `Gini` giữa các biến tương quan cao (như `roll_sum_7` và `roll_mean_7`); không nên suy diễn nhân quả tuyệt đối nếu chưa bổ sung permutation importance / SHAP.
6. **Phạm vi sử dụng:** Mô hình đánh giá hồi cứu trên dữ liệu tái phân tích ERA5 (mốc `23:00` giờ VN ngày `t`, ngưỡng vận hành `1,0 mm`), phục vụ mục đích học thuật và phân tích dữ liệu, **không thay thế bản tin dự báo nghiệp vụ thời gian thực** của Trung tâm Dự báo Khí tượng Thủy văn Quốc gia (NCHMF).

---

## 10. Tài Liệu Tham Khảo & Ghi Nhận Nguồn Dữ Liệu (Attribution)

- **Dữ liệu khí tượng:** Hersbach, H. et al. (2020), *The ERA5 global reanalysis*, Quarterly Journal of the Royal Meteorological Society, 146(730), 1999–2049. Phân phối qua **Earth Data Hub / Destination Earth (DestinE)**, dẫn xuất từ **Copernicus ERA5 / ECMWF** (Single Levels DOI: `10.24381/cds.adbb2d47`, Pressure Levels DOI: `10.24381/cds.bd0915c6`, giấy phép **`CC-BY`** theo `manifest.json`).
- **Dữ liệu độ cao địa lý (`elevation`):** **Open-Meteo Elevation API** (nguồn nền Copernicus DEM, tích hợp trong `configs/locations.csv`, theo `docs/tv2_report_section.md`).
- **Thư viện mô hình & đánh giá:** `scikit-learn 1.7.2`, `pandas 3.0.3`, `numpy 2.4.4`, `pyarrow 22.0.0`, `joblib 1.5.2`, `matplotlib 3.9.2` (Python `3.13.9`).

---

## 11. Bảng Đối Chiếu Tiêu Chí Nghiệm Thu TV4 (`task.md` Mục 9.5 & 5.4)

| Tiêu chí nghiệm thu | Trạng thái | Bằng chứng kiểm chứng |
|---|---|---|
| Có baseline lớp phổ biến / xác suất lịch sử | **Đạt** | `Majority`, `Historical Prior (city×month)`, `Persistence` trong `baselines_bundle.json` (fit chỉ trên `train`) |
| So sánh ít nhất ba họ mô hình | **Đạt** | `88` cấu hình cố định: `Logistic Regression` (16), `Decision Tree` (48), `Random Forest` (24) trong `validation_comparison.csv` |
| Có test chứng minh rolling không dùng dữ liệu tương lai | **Đạt** | `tests/test_prediction.py` (`18/18` PASS, kiểm `shift(1)`, cô lập tỉnh, chặn 2024 trước I/O) |
| Có Confusion Matrix, Precision, Recall, F1, PR-AUC, ROC-AUC | **Đạt** | `metrics.json` (đủ 11 khóa Mục 5.4 + `confusion_matrix`, `brier_score`, `baselines_test`) |
| Có kết quả riêng theo thành phố / mùa / vùng | **Đạt** | `metrics_by_city.csv` (63 tỉnh), `metrics_by_season.csv` (4 mùa), `metrics_by_region.csv` (8 vùng), `metrics_60_grids.csv` |
| Threshold được chọn trên validation, không phải test | **Đạt** | `threshold = 0,46` quét trên `Validation` (`threshold_sweep_val.csv`), khóa trong `locked_selection.json` trước khi chấm `Test` |
| Model tải lại & dự đoán không cần huấn luyện lại | **Đạt** | `rain_model_bundle.joblib` (đủ 7 khóa bắt buộc Mục 5.4) + `predict_rain` trên `inference_2024_12_31_features.parquet` (`16/63` mưa) |
| Trung thực khi so với baseline & nêu rõ giới hạn | **Đạt** | `Final RF` vượt cả 3 baseline ở **`PR-AUC` (`+0,0734`), `ROC-AUC` (`+0,0801`), `F1` (`+0,0211`), `Accuracy` (`+0,0163`), `Brier` (`−0,0340`)**; nêu rõ `Precision` thấp hơn `Persistence` (`0,8173` vs `0,8279`) & `Recall` thấp hơn `Majority` (`0,8828` vs `1,0000`), cùng 6 giới hạn ở Mục 6 và Mục 9 |
| Notebook `04_rain_prediction.ipynb` chạy sạch, không chấm lại Test | **Đạt** | Thực thi hoàn toàn chỉ đọc (`recover_completed` 7/7 checksum, đối soát tính lại độc lập `max_abs_diff < 1e-12`) |
