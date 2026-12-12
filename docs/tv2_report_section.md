# Báo Cáo Chuyên Môn Thành Viên 2 (TV2): Chất Lượng Dữ Liệu, Tiền Xử Lý Và Phân Tích Khám Phá (EDA)

> **Phạm vi tài liệu:** Nội dung chuyên môn của **TV2** (theo Mục 7.6 và Tiêu chí nghiệm thu Mục 7.5 của `task.md`), dùng để **TV5** biên tập trực tiếp vào báo cáo tổng kết và đối chiếu số liệu toàn dự án.
> - **Phiên bản dữ liệu (`dataset_version`):** `era5_hourly_vietnam_63_locations_2010_2024_v1`
> - **Dữ liệu đầu vào:** 15 tệp ERA5 theo giờ (`data/PROCESSED/hourly/era5_hourly_2010..2024.parquet`, 8.284.248 bản ghi × 82 cột)
> - **Dữ liệu đầu ra chuẩn:** `data/processed/weather_daily.parquet` (345.177 bản ghi ngày × 22 cột, 63 tỉnh/thành, `2010-01-01` đến `2024-12-31`)

---

## 1. Thay đổi thực tế so với đặc tả ban đầu (`task.md`)

Do bộ dữ liệu đầu vào thực tế được thu thập theo cấu hình mở rộng (toàn quốc cấp tỉnh, độ phân giải giờ), TV2 đã điều chỉnh thiết kế kỹ thuật trên nguyên tắc **giữ nguyên toàn bộ bất biến Data Contract** và thống nhất luồng dữ liệu cho TV3, TV4, TV5:

| Hạng mục | Đặc tả ban đầu (`task.md`) | Thực tế triển khai (đề xuất chốt với nhóm) | Lý do kỹ thuật |
|---|---|---|---|
| **Phạm vi địa lý** | 18 thành phố (`configs/locations.csv`) | **63 tỉnh/thành phố** Việt Nam (từ `an_giang` đến `yen_bai`) | Dữ liệu đầu vào đã phủ đủ 63 địa phương; mở rộng giúp phân cụm khí hậu (TV3) và dự đoán mưa (TV4) đại diện toàn lãnh thổ, giữ được ranh giới hành chính 63 tỉnh + Hoàng Sa, Trường Sa. |
| **Nguồn đầu vào** | Raw daily snapshot (`Open-Meteo`) | **15 file ERA5 hourly** (`2010–2024`, 82 cột) tại `data/PROCESSED/hourly/` | Cho phép tính chính xác `precipitation_hours`, `temperature_min/max`, hướng gió vector trung bình ngày và bổ sung biến synoptic (`dewpoint`, `cape`, `tcwv`, `pressure_msl`) cho TV4. |
| **Cấu trúc mã nguồn** | 1 file `src/data/preprocess.py` | Package **`src/preprocessing/`** (7 module tách giai đoạn) + CLI **`scripts/run_preprocessing.py`** | Tách bạch trách nhiệm đọc, kiểm định, làm sạch, tổng hợp, xuất artifact và kiểm thử đơn vị (`tests/test_preprocessing.py`). |
| **Đầu ra cho TV3 & TV4** | Dùng chung `weather_daily.parquet` | Giữ nguyên `weather_daily.parquet` **và tách thêm 2 thư mục** `data/processed/tv3_clustering/` và `data/processed/tv4_prediction/` | Tránh lặp lại công đoạn tổng hợp 22 đặc trưng khí hậu cấp tỉnh (TV3) và tạo nhãn `rain_tomorrow` chống rò rỉ (TV4), đảm bảo không dùng nhầm biến địa lý khi phân cụm. |
| **Ngưỡng giờ mưa (`precipitation_hours`)** | Chưa chốt ngưỡng giờ | **`>= 0.1 mm/giờ`** (chuẩn WMO cho lượng mưa đo được) | Loại bỏ `34,05%` số giờ có mưa phùn nhiễu mô hình (`0 < p < 0.1 mm/h`) vốn đặc trưng của lưới tái phân tích ERA5. |
| **Metadata độ cao & vùng** | Từ `TV1` (`configs/locations.csv`) | Bổ sung `configs/locations.csv` (63 tỉnh, độ cao từ Open-Meteo Elevation API, phân 8 vùng khí hậu chuẩn) và ranh giới GeoJSON | Bảo đảm đủ 22 cột của Data Contract mà không cần tải lại toàn bộ chuỗi thời gian raw. |

---

## 2. Kiểm Định Chất Lượng Dữ Liệu (Data Quality Audit)

Quá trình kiểm định được tự động hóa trong `src/preprocessing/validator.py` và trực quan hóa đầy đủ trong `notebooks/01_data_quality.ipynb`:

1. **Tính đầy đủ & trùng lặp (`Completeness & Uniqueness`):**
   - Tổng số bản ghi đầu vào: **8.284.248 dòng** (= 63 địa điểm × 11 năm thường × 8.760 giờ + 63 địa điểm × 4 năm nhuận × 8.784 giờ).
   - Số bản ghi trùng khóa `(location_id, timestamp_utc)`: **0**.
   - Pipeline hiện **dừng trước tổng hợp/xuất tệp** khi có khóa giờ trùng, null trong cột hourly bắt buộc hoặc sai tập địa điểm. Null của biến tùy chọn như `cin_j_kg` không bị coi là lỗi.
   - **81/82 cột** có tỷ lệ thiếu **`0,00%`**. Duy nhất cột `cin_j_kg` (Convective Inhibition) thiếu **3.709.405 dòng (`44,78%`)** — đây là đặc trưng vật lý tự nhiên của ERA5 khi khí quyển không tồn tại lớp ức chế đối lưu; cột này không nằm trong 22 cột bắt buộc của `weather_daily.parquet`.
2. **Bất thường phạm vi vật lý (`Physical Bounds`):**
   - `relative_humidity_2m_pct`: phát hiện **1.645 bản ghi theo giờ (`0,02%`)** vượt ngưỡng `100%`, giá trị cực đại là **`101,6869%`** (tập trung chủ yếu tại các tỉnh vùng núi phía Bắc như Điện Biên 277 giờ, Lào Cai 208 giờ, Lai Châu 170 giờ, Hòa Bình 155 giờ). Nguyên nhân do sai số nội suy/làm tròn `float32` khi tính độ ẩm bão hòa từ nhiệt độ và điểm sương trong điều kiện siêu bão hòa nhẹ.
   - `total_precipitation_mm`, `wind_speed_10m_ms`, `total_cloud_cover_fraction`, `wind_direction_10m_deg`: không có giá trị âm (`< 0`).
   - Cường độ mưa theo giờ: `39,61%` giờ khô hoàn toàn (`0 mm`), **`34,05%`** (`2.820.441` giờ) nằm trong khoảng nhiễu `0 < p < 0,1 mm/h`, **`26,34%`** (`2.182.239` giờ) có mưa đo được `>= 0,1 mm/h`.
3. **Kiểm tra ngoại lệ theo vùng và mùa (`Outlier Policy`):**
   - Tuân thủ quy tắc không xóa ngoại lệ máy móc theo IQR/Z-score. Kiểm tra phân tầng theo 8 vùng × 4 mùa xác nhận các cực trị lớn đều khớp hoàn toàn với hiện tượng thời tiết thực tế (ví dụ: mưa ngày cực đại **`374,60 mm`** tại Quảng Nam ngày `2021-09-12` trong mùa bão miền Trung; gió cực đại ngày **`66,44 km/h`** tại Hải Phòng ngày `2012-10-28` trùng bão Sơn Tinh; nhiệt độ từ `1,10°C` vùng núi Bắc Bộ mùa Đông đến `41,35°C` mùa Hè). Do đó, **0 bản ghi ngoại lệ bị loại bỏ**.

---

## 3. Tiền Xử Lý Và Chuẩn Hóa Dữ Liệu (Preprocessing & Standardization)

Toàn bộ dữ liệu gốc trong `data/PROCESSED/hourly/` được giữ **bất biến (read-only)**. Pipeline `scripts/run_preprocessing.py` thực hiện tuần tự 5 bước tái lập:

1. **Gộp liên tục & quy đổi múi giờ (`UTC` → `Asia/Ho_Chi_Minh`):**
   - Nạp liên tục toàn bộ 15 file theo năm trước khi nhóm theo ngày nhằm tránh xé đôi ngày `01/01` của các năm `2011–2024` tại ranh giới `00:00–06:00 UTC+7`.
   - Sau khi quy đổi sang `Asia/Ho_Chi_Minh`, lọc đúng giai đoạn `[2010-01-01, 2024-12-31]`, loại bỏ **441 dòng** (= 63 tỉnh × 7 giờ) tràn sang sáng `2025-01-01`. Ngày biên đầu tiên `2010-01-01` có **17 giờ** (`07:00–23:00` giờ Việt Nam) và được giữ nguyên kèm ghi nhận trong `location_coverage.csv`.
   - Trước tổng hợp, đối chiếu **từng timestamp giờ của từng địa điểm** với toàn khoảng này; chỉ chấp nhận ngoại lệ 17 giờ của ngày đầu. Thiếu năm, ngày, một giờ hoặc timestamp lệch lưới giờ đều gây `ValueError`; kết quả kiểm tra được ghi ở `hourly_coverage` trong quality report.
2. **Làm sạch giá trị & chuẩn hóa đơn vị:**
   - Cắt ngưỡng (`clip`) `relative_humidity_2m_pct` về `[0.0, 100.0]` (xử lý dứt điểm 1.645 giờ vượt 100%).
   - Chuẩn hóa `-0.0` IEEE-754 về `+0.0`; đưa `wind_direction_10m_deg` về `[0, 360)`.
   - Quy đổi đơn vị thống nhất toàn dự án: gió `m/s × 3,6 → km/h`, mây `0..1 × 100 → %`.
3. **Tổng hợp cấp ngày (`weather_daily.parquet`):**
   - Nhiệt độ (`mean`, `min`, `max`), độ ẩm (`mean`), tổng lượng mưa (`sum`), số giờ mưa (`count` giờ có `>= 0,1 mm`), tốc độ gió cực đại ngày (`max` km/h), khí áp bề mặt (`mean` hPa), độ che phủ mây (`mean` %), thuộc tính lịch (`month`, `quarter`, `day_of_year`).
   - **Hướng gió trung bình ngày:** Không dùng trung bình số học góc độ (gây sai lệch quanh `0°/360°`) mà tính từ trung bình vector thành phần gió ngày `(u_mean, v_mean)` theo quy ước khí tượng: `wind_direction = mod(degrees(arctan2(-u_mean, -v_mean)), 360)`, sau đó biến đổi tuần hoàn thành `wind_sin` và `wind_cos`.
4. **Kiểm chứng Data Contract tự động (`validate_daily_contract`):**
   - Khẳng định **PASS** toàn bộ 7 bất biến: 0 trùng khóa `(city_id, date)`, `T_min <= T_mean <= T_max`, mưa/gió không âm, độ ẩm và mây trong `[0, 100]%`, hướng gió trong `[0, 360)`, không có giá trị `Null`, `dataset_version` đồng nhất `era5_hourly_vietnam_63_locations_2010_2024_v1`.
   - Luồng chính còn yêu cầu đúng tập `city_id` từ locations và đủ mọi ngày `2010-01-01..2024-12-31` **riêng cho mỗi địa điểm**. Hàm validator dùng độc lập vẫn hỗ trợ fixture nhỏ nếu không truyền khoảng lịch bắt buộc.
5. **Đóng gói dữ liệu đầu ra riêng cho `TV3` và `TV4`:**
   - `data/processed/tv3_clustering/`: Bảng `city_climate_profiles.parquet` (63 tỉnh × 22 đặc trưng khí hậu gồm nhiệt TB, biên độ ngày/năm, tổng mưa năm, số ngày mưa, số ngày mưa lớn `>= 20 mm`, tỷ lệ mưa 3 tháng ẩm nhất, chỉ số mùa vụ Walsh–Lawler `SI`, số tháng khô `< 60 mm`, ẩm, gió, áp suất, mây, bức xạ, hơi nước cột). Tách riêng `latitude`, `longitude`, `elevation`, `region` sang `city_metadata.csv`.
   - `data/processed/tv4_prediction/`: Bảng `daily_prediction_dataset.parquet` sắp xếp theo `(city_id, date)`, gán nhãn `rain_tomorrow` (`precipitation_sum >= 1,0 mm` ngày kế tiếp) bằng phép `shift(-1)` **bên trong từng nhóm `city_id` và chỉ khi ngày sau đúng bằng ngày hiện tại + 1**. Trước khoảng trống lịch và ở ngày cuối `2024-12-31`, cả nhãn và lượng mưa ngày mai là `<NA>`; không nhảy qua ngày thiếu hoặc sang tỉnh khác. Nhãn `split` cố định (`train`: 2010–2021 gồm 276.129 dòng; `validation`: 2022–2023 gồm 45.990 dòng; `test`: 2024 gồm 22.995 dòng).

TV4 mặc định đọc đúng `data/processed/tv4_prediction/daily_prediction_dataset.parquet`
do TV2 tạo. Nếu dùng `scripts/run_preprocessing.py --output-dir <thư-mục-riêng>`,
truyền `--dataset-path <thư-mục-riêng>/tv4_prediction/daily_prediction_dataset.parquet`
cho `scripts/run_prediction.py`. TV2 bàn giao các gói dữ liệu cho TV3, TV4 và TV5
theo `H02–H04`; người nhận không phải tự tìm URL hoặc chạy lại hourly để dùng đầu ra.
Xem [quy trình bàn giao nội bộ](data_artifact_delivery.md) và phân công tại `task.md`.

---

## 4. Kết Quả Phân Tích Khám Phá Dữ Liệu (EDA)

1. **Bức tranh không gian & hoàn lưu gió mùa (Synoptic 4 mùa):**
   - Nhiệt độ trung bình toàn quốc đạt **`25,32°C`**; cao nhất tại Tây Ninh (**`28,50°C`**) và An Giang (`28,02°C`), thấp nhất tại Lai Châu (**`20,20°C`**) và Lâm Đồng (`20,53°C`).
   - Trường đẳng áp `MSLP` và vector gió 10m phản ánh rõ hai hệ thống gió mùa chi phối: **Mùa Đông (DJF)** áp cao lục địa phía Bắc (`~1018–1020 hPa`) đẩy gió Đông Bắc lạnh xuống đồng bằng và Trung Bộ; **Mùa Hè (JJA)** vùng áp thấp nóng phía Bắc (`~1001–1005 hPa`) kết hợp gió mùa Tây Nam thổi mạnh từ vịnh Thái Lan lên Nam Bộ và Tây Nguyên.
2. **Phân hóa chế độ mưa & lệch pha mùa vụ (8 vùng khí hậu):**
   - Lượng mưa trung bình năm cao nhất tại **Thừa Thiên Huế (`3.132,9 mm/năm`)** và Quảng Nam (`2.930,4 mm/năm`); thấp nhất tại **Ninh Thuận (`1.179,1 mm/năm`)** và Đắk Lắk (`1.254,2 mm/năm`).
   - Số ngày mưa (`>= 1 mm`) dao động từ `147,9 ngày/năm` (Thanh Hóa) đến `255,6 ngày/năm` (Hà Giang) và `253,4 ngày/năm` (Cà Mau).
   - **Hiện tượng lệch pha mùa mưa rõ nét:** Bắc Bộ đạt đỉnh mưa vào **tháng 8** (`362,5–371,3 mm/tháng`), Tây Nguyên & Đông Nam Bộ vào **tháng 9** (`298,4–305,5 mm`), ĐBSCL vào **tháng 10** (`323,1 mm`), trong khi **Bắc Trung Bộ đạt đỉnh tháng 10 (`499,2 mm`)** và **Duyên hải Nam Trung Bộ lùi sang tháng 11 (`377,2 mm`)** do tương tác gió Đông Bắc ẩm, địa hình Trường Sơn và xoáy thuận nhiệt đới.
   - Đỉnh nhiệt độ tháng ở Tây Nguyên, Đông Nam Bộ và ĐBSCL rơi vào **tháng 4** (`25,3°C–29,3°C` trước khi mùa mưa bắt đầu), còn Bắc Bộ và Trung Bộ rơi vào **tháng 6** (`26,8°C–30,6°C`).
3. **Cơ sở định lượng cho `TV3` (Phân cụm vùng khí hậu):**
   - Chiếu PCA trên **22 đặc trưng khí hậu chuẩn hóa** (không chứa tọa độ/vùng) cho thấy 2 thành phần chính đầu tiên giải thích **`54,78%` tổng phương sai** (`PC1 = 34,02%`, `PC2 = 20,76%`), phân tách rõ các cụm khí hậu tự nhiên: miền núi phía Bắc (nhiệt độ thấp, biên độ năm cao), đồng bằng Bắc Bộ (mùa vụ rõ, ẩm cao), Trung Bộ (tổng mưa Thu–Đông vượt trội), Tây Nguyên (ôn hòa độ cao, biên độ ngày lớn), Nam Bộ (nóng ổn định quanh năm, gió mùa Tây Nam) và vùng khô hạn Nam Trung Bộ (Ninh Thuận).
4. **Cơ sở định lượng cho `TV4` (Dự đoán mưa ngày kế tiếp `rain_tomorrow`):**
   - **Phân bố lớp mục tiêu:** Tỷ lệ ngày mưa (`>= 1 mm`) toàn tập là **`56,62%`** (chênh lệch theo vùng từ `40,51%` tại Thanh Hóa đến `69,97%` tại Hà Giang; tập `train` `56,77%`, `validation` `56,95%`, `test` `54,23%`).
   - **Tương quan tuyến tính với `rain_tomorrow`:** Mạnh nhất là `precipitation_hours` (`r = +0,5241`), `relative_humidity_mean` (`r = +0,4545`), `tcwv_mean` (`r = +0,4488`), `dewpoint_depression` (`r = -0,4387`), `cloud_cover_mean` (`r = +0,4018`), `precipitation_sum` (`r = +0,3408`), `pressure_msl_mean` (`r = -0,2749`).
   - **Tính bền vững chuỗi mưa (Markov Persistence):** `P(Mưa ngày mai | Hôm nay mưa) = 81,51%` so với `P(Mưa ngày mai | Hôm nay khô) = 24,14%` (chênh lệch **`57,37 điểm %`**). Điều này khẳng định các đặc trưng trễ `lag` (1–7 ngày) và trung bình trượt `rolling` (3–7 ngày, có `shift(1)`) là yếu tố then chốt để mô hình vượt baseline.
   - **Xu hướng ấm lên giai đoạn 2010–2024:** Nhiệt độ TB toàn quốc tăng tuyến tính **`+0,51°C / thập kỷ`** (`2010: 25,41°C` → `2024: 25,93°C`), đòi hỏi TV4 cần kiểm tra kỹ hiện tượng dịch chuyển phân phối (concept/covariate shift) trên tập `Test (2024)`.

---

## 5. Giới Hạn Của Dữ Liệu Tái Phân Tích ERA5

Khi diễn giải mô hình phân cụm, dự đoán mưa và trình bày trên dashboard, cần nêu rõ 5 giới hạn cố hữu của nguồn ERA5:

1. **Độ phân giải không gian lưới `0,25° × 0,25°` (~27 km):** Làm trơn địa hình dốc (đỉnh núi cao như Fansipan hay đèo Hải Vân bị đại diện bằng độ cao trung bình ô lưới) và khiến **3 cặp tỉnh lân cận dùng chung cùng một ô lưới ERA5** nên có chuỗi dữ liệu trùng lặp hoàn toàn:
   - `(11,00°N, 106,75°E)`: Bình Dương & Đồng Nai
   - `(20,50°N, 106,25°E)`: Nam Định & Thái Bình
   - `(21,25°N, 105,50°E)`: Phú Thọ & Vĩnh Phúc
2. **Nhiễu mưa phùn mô hình (`Model Drizzle Bias`):** Mô hình đồng hóa toàn cầu thường phát sinh lượng mưa rất nhỏ (`0 < p < 0,1 mm/h`) ở `34,05%` tổng số giờ, đồng thời có xu hướng đánh giá cao tần suất ngày mưa nhẹ (`>= 1 mm/ngày`) ở vùng núi (ví dụ Hà Giang tới `255,6 ngày/năm`) so với quan trắc trạm mặt đất, và ngược lại làm giảm đỉnh cực trị của các cơn giông đối lưu quy mô nhỏ.
3. **Khuyết dữ liệu theo bản chất biến đối lưu (`cin_j_kg`):** Thiếu `44,78%` (`3.709.405` giờ) do chỉ số CIN không xác định khi không tồn tại tầng ức chế đối lưu; cần gán giá trị quy ước hoặc loại khỏi tập biến bắt buộc nếu dùng ở quy mô ngày.
4. **Hiệu ứng biên múi giờ (`2010-01-01`):** Do dữ liệu nguồn cắt theo chuẩn UTC từ `2010-01-01 00:00 UTC`, ngày đầu tiên theo giờ Việt Nam (`2010-01-01`) chỉ chứa **17 giờ** (`07:00–23:00`).
5. **Sai số siêu bão hòa nhẹ (`RH > 100%`):** Xuất hiện ở `1.645` giờ vùng núi cao trước khi chuẩn hóa clip về `100%`.

---

## 6. Bảng Đối Chiếu Tiêu Chí Nghiệm Thu TV2 (`task.md` Mục 7.5)

| Tiêu chí nghiệm thu | Trạng thái | Bằng chứng kiểm chứng |
|---|---|---|
| Không còn bản ghi trùng theo `city_id + date` | **Đạt** | `duplicate_keys = 0` trong `quality_report.json` & `validate_daily_contract` |
| Có báo cáo tỷ lệ thiếu theo thành phố và thuộc tính | **Đạt** | `quality_report.json`, `location_coverage.csv`, `dq01_completeness_and_missingness.png` |
| Có kiểm tra các bất biến trong data contract | **Đạt** | `validator.py`, `tests/test_preprocessing.py` (22/22 pass trên dữ liệu tổng hợp, gồm regression trùng/null/thiếu lịch/biên múi giờ), `dq05_contract_invariants_dashboard.png` |
| Dataset processed có `dataset_version` khớp manifest | **Đạt** | Cùng khớp `era5_hourly_vietnam_63_locations_2010_2024_v1` trong `manifest.json` |
| Notebook chạy lại từ đầu với kernel sạch | **Đạt** | Đã chạy thực thi toàn bộ `01_data_quality.ipynb` và `02_eda.ipynb` qua `nbconvert --execute` |
| Có tối thiểu 8 biểu đồ phục vụ câu hỏi nghiên cứu | **Đạt** | 14 biểu đồ tĩnh (5 DQ + 9 EDA) + 1 bản đồ tương tác HTML (bao gồm Hoàng Sa, Trường Sa) |
| Mọi quyết định loại hoặc biến đổi dữ liệu được ghi trong báo cáo | **Đạt** | Ghi đầy đủ trong tài liệu này (`docs/tv2_report_section.md`) và `quality_report.json` |
