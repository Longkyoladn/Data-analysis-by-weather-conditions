# EDA & Data Quality Figures (`TV2`)

Thư mục này chứa toàn bộ biểu đồ phân tích khám phá dữ liệu (`eda01`–`eda09`) và **Bản đồ Thời Tiết Tương Tác Việt Nam** (`vietnam_interactive_weather_map.html`) cho bộ dữ liệu **ERA5 63 tỉnh/thành (2010–2024)**, kèm liên kết đối chiếu tới 5 biểu đồ kiểm định chất lượng tại `../data_quality/`.

---

## 1. Hướng dẫn chạy toàn bộ phần việc của TV2

Thực hiện các lệnh từ **thư mục gốc của dự án** (`Data-analysis-by-weather-conditions/`):

```bash
# 1) Cài đặt thư viện cần thiết
python3 -m pip install -r requirements.txt

# 2) Chạy pipeline tiền xử lý & chuẩn hóa (sinh weather_daily.parquet, tv3_clustering/, tv4_prediction/)
python3 scripts/run_preprocessing.py

# 3) Chạy kiểm thử đơn vị & kiểm chứng Data Contract (kỳ vọng: 4 passed)
python3 -m pytest -v tests/test_preprocessing.py

# 4) Chạy lại toàn bộ 2 notebook từ kernel sạch (sinh lại toàn bộ hình DQ, EDA & bản đồ HTML)
python3 -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 notebooks/01_data_quality.ipynb
python3 -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 notebooks/02_eda.ipynb
```

### Cách mở Bản đồ Thời Tiết Tương Tác (`vietnam_interactive_weather_map.html`)
Bản đồ đã nhúng sẵn toàn bộ GeoJSON 63 tỉnh + Quần đảo Hoàng Sa + Quần đảo Trường Sa và dữ liệu 17 mốc thời gian (toàn năm, 4 mùa, 12 tháng), **không cần backend**:

- **Cách 1 (macOS / Trình duyệt trực tiếp):**
  ```bash
  open reports/figures/eda/vietnam_interactive_weather_map.html
  ```
- **Cách 2 (Chạy HTTP server cục bộ nếu trình xem IDE chặn `file://`):**
  ```bash
  python3 -m http.server 8000
  # Mở trình duyệt tại: http://localhost:8000/reports/figures/eda/vietnam_interactive_weather_map.html
  ```
- **Tính năng trên bản đồ:** Zoom/pan tự do; chuyển 7 lớp khí tượng (Nhiệt độ, Mưa, Số ngày mưa, Độ ẩm, Gió cực đại, Áp suất MSLP, Mây); lọc theo mùa hoặc từng tháng; bật/tắt đường đẳng áp (`hPa`) và mũi tên hướng gió; di chuột/bấm vào từng tỉnh hoặc Hoàng Sa, Trường Sa để xem bảng thông số chi tiết. *(Cần kết nối Internet để tải lớp nền Leaflet/CartoDB).*

---

## 2. Nghiệm thu bộ biểu đồ EDA (`reports/figures/eda/`)

| Tiêu chí (`task.md` Mục 7.4 – 7.5) | Đáp ứng |
|---|---|
| Số lượng tối thiểu 8 biểu đồ phục vụ câu hỏi nghiên cứu | **9 biểu đồ tĩnh `.png` + 1 bản đồ tương tác `.html`** (cộng 5 biểu đồ DQ ở `../data_quality/`) |
| Đủ tiêu đề, đơn vị đo, chú thích và nguồn dữ liệu ERA5 | **Đạt trên 100% biểu đồ** |
| Bao gồm bản đồ Việt Nam đầy đủ chủ quyền | **Đạt:** hiển thị rõ 63 tỉnh, **QĐ. Hoàng Sa (Đà Nẵng)** và **QĐ. Trường Sa (Khánh Hòa)** |
| Tái lập được từ notebook với kernel sạch | **Đạt:** sinh trực tiếp khi chạy `notebooks/02_eda.ipynb` |

---

## 3. Giải thích chuyên môn từng biểu đồ EDA

### `eda01_synoptic_weather_maps_4seasons.png` — Bản đồ Synoptic 4 mùa Việt Nam
![Bản đồ khí tượng Synoptic 4 mùa Việt Nam](./eda01_synoptic_weather_maps_4seasons.png)

- **Tại sao vẽ:** Để nhìn tổng thể cấu trúc hoàn lưu gió mùa chi phối khí hậu Việt Nam theo 4 mùa (`DJF`, `MAM`, `JJA`, `SON`) — kết hợp đồng thời trường nhiệt độ nền, đường đẳng áp mực biển (`MSLP`) và vector gió 10m giống chuẩn bản tin khí tượng synoptic.
- **Rút ra từ biểu đồ:**
  - **Mùa Đông (`DJF`):** Áp cao lục địa phía Bắc (`1018–1020 hPa`) tạo gradient áp giảm dần về Nam (`1010–1012 hPa`), đẩy gió Đông Bắc mang không khí lạnh khiến Bắc Bộ giảm xuống `15–19°C` trong khi Nam Bộ vẫn ấm `26–28°C`.
  - **Mùa Hè (`JJA`):** Vùng áp thấp nóng phía Bắc (`1001–1005 hPa`) đảo chiều hoàn toàn trường gió thành gió mùa Tây Nam thổi mạnh vào Nam Bộ và Tây Nguyên, nhiệt độ đồng bằng Bắc Bộ và Bắc Trung Bộ tăng lên `29–31°C`.
  - **Ý nghĩa cho TV3/TV4:** Khẳng định vĩ độ và chế độ gió mùa tạo ra sự khác biệt cấu trúc nhiệt – áp – gió rõ rệt giữa các miền, là cơ sở vật lý cho việc chọn feature mùa vụ và vector gió `(wind_sin, wind_cos)`.

---

### `eda02_precipitation_synoptic_map.png` — Bản đồ phân bố lượng mưa & tính mùa vụ
![Bản đồ lượng mưa và số ngày mưa năm](./eda02_precipitation_synoptic_map.png)

- **Tại sao vẽ:** Phân biệt hai khía cạnh khác nhau của mưa: **tổng lượng mưa năm** (phụ thuộc địa hình chắn gió và bão) với **tần suất số ngày mưa (`>= 1 mm`)** và **chỉ số mùa vụ Walsh–Lawler (`SI`)**.
- **Rút ra từ biểu đồ:**
  - Tâm mưa lớn nhất cả nước nằm tại **Bắc & Trung Trung Bộ** (Thừa Thiên Huế `3.132,9 mm/năm`, Quảng Nam `2.930,4 mm/năm`), đối lập với vùng khuất gió cực khô tại **Ninh Thuận (`1.179,1 mm/năm`)**.
  - Nhiều tỉnh miền núi phía Bắc như Hà Giang có **số ngày mưa rất cao (`255,6 ngày/năm`)** nhưng tổng lượng mưa không quá cực đoan (do mưa phùn/mưa nhẹ dai dẳng), khác với Trung Bộ mưa tập trung cường độ lớn theo mùa bão.
  - **Ý nghĩa cho TV3:** Bộ feature phân cụm bắt buộc phải gồm cả `precip_annual_mean_mm`, `rainy_days_per_year`, `heavy_rain_days_per_year` và `precip_seasonality_index` thay vì chỉ dùng tổng mưa.

---

### `eda03_seasonal_cycles_by_region.png` — Chu kỳ mùa vụ 12 tháng theo 8 vùng
![Chu kỳ mùa vụ 12 tháng theo 8 vùng khí hậu](./eda03_seasonal_cycles_by_region.png)

- **Tại sao vẽ:** Kiểm tra **độ lệch pha (phase shift)** của chu kỳ nhiệt độ và lượng mưa qua 12 tháng giữa 8 vùng sinh thái/khí hậu, phục vụ trực tiếp việc phân cụm theo đặc trưng mùa vụ.
- **Rút ra từ biểu đồ:**
  - **Lệch pha đỉnh mưa:** Bắc Bộ đạt đỉnh tháng 8 (`362–371 mm`), Tây Nguyên & Đông Nam Bộ đạt đỉnh tháng 9 (`298–306 mm`), ĐBSCL tháng 10 (`323 mm`), còn **Bắc Trung Bộ (`499,2 mm` tháng 10)** và **Nam Trung Bộ (`377,2 mm` tháng 11)** lệch pha hẳn sang Thu–Đông.
  - **Lệch pha đỉnh nhiệt:** Tây Nguyên và Nam Bộ nóng nhất vào **tháng 4** (`25,3°C–29,3°C` trước gió mùa Tây Nam), trong khi Bắc Bộ và Trung Bộ nóng nhất vào **tháng 6** (`26,8°C–30,6°C`).
  - **Ý nghĩa cho TV3 & TV4:** Chỉ dùng nhiệt độ/lượng mưa trung bình năm sẽ làm mất đặc trưng lệch pha của miền Trung; cần dùng `top3_wettest_months_ratio`, `dry_months_count` cho TV3 và giữ các thuộc tính lịch (`month`, `day_of_year`) cho TV4.

---

### `eda04_distributions_by_region.png` — Phân phối đơn biến theo 8 vùng khí hậu
![Phân phối đơn biến nhiệt độ, độ ẩm, gió, mây theo 8 vùng](./eda04_distributions_by_region.png)

- **Tại sao vẽ:** Đánh giá hình dạng phân phối (độ lệch, phân bố hai đỉnh `bimodal`, độ trải) của 4 biến nền (`temperature_mean`, `relative_humidity_mean`, `wind_speed_max`, `cloud_cover_mean`) trên từng vùng trước khi chuẩn hóa đưa vào mô hình.
- **Rút ra từ biểu đồ:**
  - Nhiệt độ các vùng phía Bắc có phân phối trải rộng (`~10°C` đến `33°C`), còn Đông Nam Bộ và ĐBSCL co cụm rất hẹp quanh `26–30°C`.
  - `wind_speed_max` lệch phải rõ rệt ở vùng duyên hải (ĐB Sông Hồng, Bắc & Nam Trung Bộ) do tác động gió mùa mạnh và bão biển.
  - **Ý nghĩa cho TV3 & TV4:** Các feature lệch phải mạnh (`precipitation_sum`, `wind_speed_max`) nên dùng `StandardScaler` cẩn thận hoặc kết hợp thêm mô hình cây (`Decision Tree / Random Forest`) không nhạy phân phối chuẩn ở TV4.

---

### `eda05_wind_rose_by_region.png` — Biểu đồ hoa gió 4 địa phương đại diện
![Biểu đồ hoa gió tại 4 vùng đại diện](./eda05_wind_rose_by_region.png)

- **Tại sao vẽ:** Kiểm chứng biến đổi hướng gió tuần hoàn theo vùng địa lý và phát hiện các hành lang gió thịnh hành mà giá trị trung bình vô hướng không thể hiện được.
- **Rút ra từ biểu đồ:**
  - Hà Nội và Đà Nẵng nổi bật trục gió **Đông Nam (SE)** và **Đông Bắc (NE)**; Pleiku (Tây Nguyên) phân cực rõ hai hướng đối nghịch **Đông – Đông Bắc (`> 28 km/h`)** vào mùa khô và **Tây (`W`)** vào mùa mưa Tây Nam; TP.HCM chịu chi phối bởi gió **Tây Nam (SW)** và **Đông Nam (SE)**.
  - **Ý nghĩa cho TV2/TV4:** Chứng minh việc mã hóa hướng gió sang cặp liên tục `(wind_sin, wind_cos)` là bắt buộc để tránh đứt gãy toán học tại `0°/360°`.

---

### `eda06_multivariate_correlations_and_rain_drivers.png` — Tương quan đa biến & Tín hiệu dự báo mưa (`TV4`)
![Ma trận tương quan và tín hiệu dự báo rain_tomorrow](./eda06_multivariate_correlations_and_rain_drivers.png)

- **Tại sao vẽ:** Sàng lọc các biến ngày `t` có liên hệ mạnh nhất với biến mục tiêu **`rain_tomorrow` (ngày `t+1`)** và phát hiện đa cộng tuyến giữa các biến khí tượng.
- **Rút ra từ biểu đồ:**
  - Các biến tương quan thuận mạnh nhất với `rain_tomorrow`: `precipitation_hours` (`r = +0,52`), `relative_humidity_mean` (`r = +0,45`), `tcwv_mean` (`r = +0,45`), `cloud_cover_mean` (`r = +0,40`); tương quan nghịch mạnh nhất là `dewpoint_depression` (`T - Td`, `r = -0,44`) và `pressure_msl_mean` (`r = -0,27`).
  - `temperature_mean` và `dewpoint_mean` tương quan rất cao với nhau — nên giữ `dewpoint_depression` (mức độ gần bão hòa của không khí) để giảm đa cộng tuyến cho Logistic Regression.
  - **Ý nghĩa cho TV4:** Các biến ẩm cột (`tcwv_mean`), số giờ mưa ngày hôm trước (`precipitation_hours`) và `dewpoint_depression` là bộ đặc trưng dự báo rất giá trị có sẵn trong `tv4_prediction/daily_prediction_dataset.parquet`.

---

### `eda07_climate_clustering_preview_pca.png` — Không gian đặc trưng khí hậu 63 tỉnh (`TV3`)
![PCA 63 tỉnh và hồ sơ Z-score theo 8 vùng](./eda07_climate_clustering_preview_pca.png)

- **Tại sao vẽ:** Kiểm tra trực quan khả năng phân tách tự nhiên của 63 tỉnh thành trên **22 đặc trưng khí hậu thuần túy** (loại bỏ hoàn toàn `region`, `lat`, `lon`, `elevation`) trước khi TV3 chạy K-Means / Agglomerative Clustering.
- **Rút ra từ biểu đồ:**
  - `PC1 (34,02%)` đại diện cho trục nhiệt độ – biên độ nhiệt năm (tách biệt Bắc Bộ/Tây Nguyên mát hơn ở bên trái với Nam Bộ nóng ổn định ở bên phải); `PC2 (20,76%)` đại diện cho trục cường độ mưa – bão (đẩy nhóm Bắc Trung Bộ như Huế, Đà Nẵng lên vùng trên).
  - Các tỉnh cùng đặc trưng khí hậu tự tụ cụm khá mạch lạc ngay cả khi không đưa nhãn vùng địa lý vào đầu vào.
  - **Ý nghĩa cho TV3:** Khẳng định tập feature trong `tv3_clustering/city_climate_profiles.parquet` đủ tín hiệu phân biệt các vùng khí hậu Việt Nam và gợi ý số cụm hợp lý nằm trong khoảng `k = 4..6` để TV3 kiểm chứng bằng Silhouette, Davies-Bouldin và Calinski-Harabasz.

---

### `eda08_interannual_trends_and_splits.png` — Xu hướng 15 năm & Kiểm tra chia tập thời gian (`TV4`)
![Xu hướng nhiệt độ, mưa 2010–2024 và chia tập Train/Val/Test](./eda08_interannual_trends_and_splits.png)

- **Tại sao vẽ:** Kiểm tra tính dừng (stationarity) và sự tương đồng phân phối giữa 3 tập chia theo thời gian: `Train (2010–2021)`, `Validation (2022–2023)` và `Test (2024)`.
- **Rút ra từ biểu đồ:**
  - Nhiệt độ trung bình toàn quốc tăng theo xu hướng **`+0,51°C / thập kỷ`** (`2010: 25,41°C` lên đỉnh `2024: 25,93°C`), kéo theo số ngày nắng nóng (`T_max >= 35°C`) gia tăng mạnh vào các năm El Niño (`2015–2016`, `2019–2020`, `2023–2024`).
  - Năm `Test (2024)` vừa nóng hơn trung bình giai đoạn `Train`, vừa có tỷ lệ mưa thấp hơn nhẹ (`54,23%` so với `56,77%`).
  - **Ý nghĩa cho TV4:** Cảnh báo sự tồn tại của **covariate shift** theo thời gian thực tế — không được chia ngẫu nhiên (random split) và cần ưu tiên chuẩn hóa chỉ fit trên `Train`, theo dõi `PR-AUC` / `F1` trên `Validation` trước khi chốt ngưỡng cho `Test (2024)`.

---

### `eda09_rain_imbalance_and_persistence.png` — Mất cân bằng lớp & Tính bền vững chuỗi mưa (`TV4`)
![Tỷ lệ mưa theo tỉnh và xác suất Markov persistence](./eda09_rain_imbalance_and_persistence.png)

- **Tại sao vẽ:** Đo lường mức độ lệch lớp `rain_tomorrow` giữa 63 tỉnh và kiểm chứng giả thuyết Markov bậc 1 (hôm nay mưa thì ngày mai có dễ mưa tiếp không).
- **Rút ra từ biểu đồ:**
  - Tỷ lệ dương toàn tập là **`56,62%`**, nhưng phân hóa mạnh theo địa phương: thấp nhất ở Thanh Hóa (`40,51%`), cao nhất ở Hà Giang (`69,97%`).
  - **Tín hiệu bền vững (Persistence) cực mạnh:** Xác suất ngày mai mưa khi hôm nay có mưa đạt **`81,51%`**, cao gấp **`3,38 lần`** so với khi hôm nay không mưa (**`24,14%`**) và duy trì khoảng cách lớn trên cả 12 tháng.
  - **Ý nghĩa cho TV4:** Mô hình baseline theo persistence (`dự báo giống hôm nay`) đã là đối thủ mạnh; do đó TV4 bắt buộc phải xây dựng đầy đủ `lag 1, 2, 3, 7` ngày và `rolling` (có `shift(1)`) nếu muốn các mô hình ML (Logistic Regression, Decision Tree, Random Forest) vượt qua baseline một cách thực chất.

---

## 4. Liên kết bộ biểu đồ kiểm định chất lượng (`../data_quality/`)

Các hình kiểm định chất lượng chi tiết được lưu tại `../data_quality/` và sinh từ `notebooks/01_data_quality.ipynb`:
- [dq01_completeness_and_missingness.png](../data_quality/dq01_completeness_and_missingness.png) — Độ phủ 63 tỉnh × 15 năm & tỷ lệ thiếu trên 82 cột ERA5 (`cin_j_kg` thiếu `44,78%`).
- [dq02_rh_anomaly_and_precip_thresholds.png](../data_quality/dq02_rh_anomaly_and_precip_thresholds.png) — Chẩn đoán 1.645 giờ `RH > 100%` & phân tầng nhiễu mưa phùn `< 0,1 mm/h`.
- [dq03_spatial_grid_and_elevation.png](../data_quality/dq03_spatial_grid_and_elevation.png) — Độ cao địa hình & phát hiện 3 cặp tỉnh trùng ô lưới ERA5 0,25°.
- [dq04_outlier_inspection_by_region_season.png](../data_quality/dq04_outlier_inspection_by_region_season.png) — Kiểm tra cực trị nhiệt, mưa, gió theo vùng và mùa (không xóa bằng IQR).
- [dq05_contract_invariants_dashboard.png](../data_quality/dq05_contract_invariants_dashboard.png) — Bảng xác nhận PASS toàn bộ 7 bất biến Data Contract trên `weather_daily.parquet`.
