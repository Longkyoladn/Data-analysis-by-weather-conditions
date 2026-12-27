# Bộ Nội Dung Slide Thuyết Trình Bảo Vệ Đồ Án (16 Slides — Nhóm 5 Thành Viên)

> **Tài liệu thuộc phạm vi sở hữu & điều phối:** Thành viên 5 (**TV5** — theo `task.md` Mục 10.3 `DOC-01..03`, Mục 10.6 và `docs/data_artifact_delivery.md`).
> - **Đề tài:** *Khai phá đặc trưng vùng khí hậu và dự đoán khả năng mưa ngày kế tiếp tại Việt Nam (ERA5 2010–2024)*.
> - **Thời lượng bảo vệ mục tiêu:** `15–18 phút` trình bày + `5–10 phút` Demo trực tiếp & Hỏi đáp (Q&A).
> - **Đối soát số liệu:** `100%` con số trên 16 slide dưới đây được khóa chéo với [`docs/number_reconciliation_matrix.md`](number_reconciliation_matrix.md), [`docs/final_report.md`](final_report.md), [`docs/tv1_report_section.md`](tv1_report_section.md), [`docs/tv2_report_section.md`](tv2_report_section.md) và [`docs/tv4_report_section.md`](tv4_report_section.md).
> - **Nguyên tắc trung thực học thuật:** Slide 3 của **TV1** đã hoàn thiện theo manifest nguồn thực tế `H01`; hai slide phân cụm của **TV3** (Slide 8–9) đã điền số liệu thật từ gói `H05`, **`[CHỜ TV4 REVIEW]`** trước khi chốt.

---

## Phân Bổ Thời Lượng Và Người Trình Bày (`TV1`–`TV5`)

| Nhóm Slide | Người trình bày | Nội dung trọng tâm | Thời lượng dự kiến |
|---|---|---|---:|
| **Slide 1 – 2** | **TV5** *(Mở đầu)* | Giới thiệu đề tài, bài toán khoa học & phạm vi dữ liệu chuẩn (`63` tỉnh / `60` ô lưới) | `1,5 phút` |
| **Slide 3** | **TV1** | Nguồn dữ liệu Copernicus ERA5 / DestinE, giấy phép, kiến trúc hợp đồng & luồng bàn giao `H01–H08` | `2,0 phút` |
| **Slide 4 – 7** | **TV2** | Kiểm định chất lượng `8,28M` dòng giờ, chuẩn hóa `weather_daily` (`22` cột) & các phát hiện EDA cốt lõi | `4,0 phút` |
| **Slide 8 – 9** | **TV3** | Tuyển chọn đặc trưng khí hậu, so sánh thuật toán phân cụm, kiểm định độ ổn định & diễn giải vùng khí hậu | `3,0 phút` |
| **Slide 10 – 13** | **TV4** | Thiết kế chống rò rỉ thời gian, thực nghiệm `88` mô hình, Holdout `Test 2024` & phân tích lỗi/bất định | `4,0 phút` |
| **Slide 14 – 16** | **TV5** *(Kết & Demo)* | Kiến trúc Dashboard offline 5 trang, truyền thông rủi ro, Demo trực tiếp, giới hạn & kết luận | `3,5 phút` |

---

## Chi Tiết Nội Dung Từng Slide

### Slide 1 — Trang Bìa Đồ Án Môn Học Data Mining
- **Người trình bày:** TV5 (`0:30`)
- **Bố cục trình chiếu:**
  - **Tiêu đề chính:** KHAI PHÁ ĐẶC TRƯNG VÙNG KHÍ HẬU VÀ DỰ ĐOÁN KHẢ NĂNG MƯA NGÀY KẾ TIẾP TẠI VIỆT NAM
  - **Tiêu đề phụ:** Phân tích chuỗi tái phân tích ERA5 giai đoạn `2010–2024` trên `63` tỉnh/thành phố (`60` ô lưới `0,25° × 0,25°`)
  - **Học phần:** Khai phá Dữ liệu (*Data Mining*)
  - **Nhóm thực hiện (5 thành viên):**
    - `TV1`: Nguồn dữ liệu, cấu hình chuẩn, quản lý phiên bản & điều phối tích hợp *(điền tên thật tại Mục 16 `task.md`)*
    - `TV2`: Kiểm định chất lượng dữ liệu, tiền xử lý chuẩn hóa & phân tích khám phá (EDA)
    - `TV3`: Tuyển chọn đặc trưng, phân cụm không giám sát & diễn giải vùng khí hậu
    - `TV4`: Kỹ nghệ đặc trưng chuỗi thời gian, mô hình dự đoán mưa & niêm phong Holdout
    - `TV5`: Kiến trúc Dashboard Streamlit offline, đối soát số liệu, biên tập báo cáo & Demo
- **Hình minh họa nền:** Bản đồ Synoptic 4 mùa `reports/figures/eda/eda01_synoptic_weather_maps_4seasons.png` (hiển thị rõ 63 tỉnh cùng Quần đảo Hoàng Sa & Quần đảo Trường Sa).
- **Ghi chú thuyết trình (Speaker Notes):** Chào hội đồng, nêu ngắn gọn hai nhánh khai phá dữ liệu bổ trợ nhau của đồ án: học không giám sát (phân vùng khí hậu tự nhiên) và học có giám sát theo thời gian (dự đoán mưa ngày `t + 1`).

---

### Slide 2 — Đặt Vấn Đề, Mục Tiêu Và Phạm Vi Chuẩn Hóa
- **Người trình bày:** TV5 (`1:00`)
- **Nội dung chính (Bullets):**
  - **Bối cảnh vật lý:** Việt Nam trải dài `> 15°` vĩ tuyến, địa hình chia cắt kết hợp gió mùa Đông Bắc – Tây Nam làm chế độ nhiệt – ẩm – mưa phân hóa mạnh và lệch pha theo vùng.
  - **Hai câu hỏi nghiên cứu cốt lõi:**
    1. *Phân cụm không giám sát:* Các chỉ số khí hậu dài hạn có tự tách `63` tỉnh/thành thành các vùng khí hậu có ý nghĩa vật lý khi **không dùng nhãn vùng/tọa độ** để ép cụm?
    2. *Dự đoán có giám sát:* Mô hình học máy cấp ngày (khép sổ `23:00` giờ VN ngày `t`) dự báo mưa ngày `t + 1` (`>= 1,0 mm`) vượt các đường cơ sở khí hậu & tính bền vững chuỗi mưa ở mức nào?
  - **Phạm vi snapshot thống nhất toàn nhóm:**
    - Phiên bản: `era5_hourly_vietnam_63_locations_2010_2024_v1`
    - Thời gian: `2010-01-01` đến `2024-12-31` (`15` năm = **`5.479` ngày**, múi giờ `Asia/Ho_Chi_Minh`)
    - Không gian: **`63` tỉnh/thành phố** Việt Nam tương ứng **`60` ô lưới ERA5 duy nhất** (`0,25° × 0,25°`, ~`27 km`).
- **Hình/Bảng đi kèm:** Sơ đồ khối tổng quan 2 nhánh bài toán + hộp thông số Snapshot `v1`.
- **Ghi chú thuyết trình:** Nhấn mạnh ngay từ đầu sự khác biệt minh bạch giữa `63` đơn vị hành chính cấp tỉnh và `60` ô lưới vật lý ERA5 để hội đồng thấy tính chặt chẽ về dữ liệu không gian.

---

### Slide 3 — Nguồn Dữ Liệu, Giấy Phép Và Luồng Hợp Đồng 5 Thành Viên
- **Người trình bày:** TV1 (`2:00`)
- **Nội dung chính (Bullets):**
  - **Nguồn dữ liệu & Attribution chuẩn xác:**
    - Chuỗi khí tượng tái phân tích theo giờ: **Earth Data Hub / Destination Earth (DestinE)**, dẫn xuất từ **Copernicus ERA5 / ECMWF** (Hersbach et al., 2020; Single Levels DOI `10.24381/cds.adbb2d47`, Pressure Levels DOI `10.24381/cds.bd0915c6`, giấy phép **`CC-BY`**).
    - Độ cao địa hình tĩnh (`elevation` trong `configs/locations.csv`): **Open-Meteo Elevation API** (nền Copernicus DEM).
    - Ranh giới bản đồ offline: `configs/geojson/vietnam_provinces.geojson` (đủ `63` tỉnh/thành + **QĐ. Hoàng Sa** & **QĐ. Trường Sa**).
  - **Kiến trúc bàn giao nội bộ theo hợp đồng (`H01` → `H08`):**
    - `TV1 (H01)` → `TV2 (H02, H03, H04)` → `TV3 (H05)` & `TV4 (H06)` → `TV5 + TV1 (H07, H08)`.
    - Mọi gói kiểm nhận bằng mã băm **SHA-256**, `dataset_version`, `model_version` và kiểm thử tự động (`pytest`).
  - **Manifest nguồn `H01` & Quy trình khôi phục (`docs/tv1_report_section.md`, `H01_receipt.md`):**
    - Kho lưu trữ chỉ đọc `DataMining_Weather` (`spec_fingerprint: e06a8bff...`, **`Final QA: PASS`**): **`15` tệp Parquet Hourly** (`8.284.248` dòng × `82` cột = **`784,72 MiB`**) + **`1.890` tệp RAW `jsonl.gz`** (`1,726 GiB`) + `5` tệp `METADATA/*` = **`1.910` tệp (`2,492 GiB`)**, `100%` đối chiếu **SHA-256** (`0` lỗi, `0` trùng khóa, `0` dòng pressure-level bị mask dưới địa hình).
    - **Khôi phục & Tái lập:** Tải `15` tệp từ Google Drive vào `data/PROCESSED/hourly/` (lưu ý `PROCESSED` hoa khác `processed` thường trên Linux) hoặc chạy lại `notebooks/00_era5_hourly_collection.ipynb` (`PILOT → FULL`, xác thực `EDH_API_KEY`, ghi nguyên tử & resume); đồng bộ môi trường qua `requirements.txt` (Python `3.13`, lưu ý tương thích `scikit-learn 1.7.2` khi nạp bundle TV4).
- **Hình/Bảng đi kèm:** Sơ đồ luồng phối hợp `TV1 → TV2 → {TV3, TV4} → TV5` (từ Mục 3 `task.md`).
- **Ghi chú thuyết trình:** Làm rõ rằng toàn bộ dữ liệu khí tượng lấy từ Copernicus ERA5 qua DestinE (không phải toàn bộ từ Open-Meteo), và mọi thành viên tiêu thụ cùng một `dataset_version`.

---

### Slide 4 — Kiểm Định Chất Lượng Dữ Liệu Nguồn ERA5 Theo Giờ (`TV2`)
- **Người trình bày:** TV2 (`1:00`)
- **Nội dung chính (Bullets):**
  - **Quy mô kiểm định tự động (`src/preprocessing/validator.py`):**
    - Đầu vào: **`15` tệp Parquet theo giờ** (`2010–2024`), **`8.284.248` dòng × `82` cột** (`11` năm thường × `551.880` + `4` năm nhuận × `553.392`).
    - Trùng khóa `(location_id, timestamp_utc)`: **`0` dòng** (pipeline chặn xuất ngay nếu trùng khóa hoặc thiếu giờ/ngày/năm).
    - Độ đầy đủ: **`81/82` cột thiếu `0,00%`**; riêng cột đối lưu tùy chọn `cin_j_kg` thiếu tự nhiên **`3.709.405` dòng (`44,78%`)** khi không có tầng ức chế đối lưu.
  - **Xử lý biên múi giờ & bất thường vật lý (có nhật ký `quality_report.json`):**
    - Quy đổi `UTC` → `Asia/Ho_Chi_Minh`: loại **`441` dòng** (`63 tỉnh × 7 giờ`) tràn sang sáng `2025-01-01`, còn **`8.283.807` dòng**; ngày biên đầu tiên `2010-01-01` có đúng **`17` giờ** (`07:00–23:00` VN), toàn bộ `5.478` ngày sau đủ `24` giờ/ngày.
    - Độ ẩm siêu bão hòa nhẹ `RH > 100%`: phát hiện **`1.645` giờ (`0,02%`**, cực đại `101,6869%` ở vùng núi cao phía Bắc) → clip chuẩn về `[0, 100]%`.
    - Nhiễu mưa phùn tái phân tích (*Model Drizzle Bias*): `0 < p < 0,1 mm/h` chiếm tới **`34,05%` (`2.820.441` giờ)** → áp ngưỡng chuẩn WMO **`>= 0,1 mm/giờ`** (`26,34%` = `2.182.239` giờ mưa đo được).
    - Chính sách ngoại lệ: **`0` bản ghi bị xóa theo IQR** (giữ nguyên cực trị bão/lũ thật như mưa ngày `374,60 mm` tại Quảng Nam `2021-09-12`, gió `66,44 km/h` tại Hải Phòng `2012-10-28`).
- **Hình minh họa:** `reports/figures/data_quality/dq01_completeness_and_missingness.png` & `reports/figures/data_quality/dq02_rh_anomaly_and_precip_thresholds.png`.
- **Ghi chú thuyết trình:** Nhấn mạnh hai quyết định kỹ thuật có căn cứ khí tượng: ngưỡng `0,1 mm/h` khử mưa phùn mô hình ERA5 và không dùng IQR xóa nhầm các ngày bão lịch sử.

---

### Slide 5 — Hợp Đồng Dữ Liệu Ngày (`22` Cột), `60` Ô Lưới Và Ba Gói Đầu Ra (`TV2`)
- **Người trình bày:** TV2 (`1:00`)
- **Nội dung chính (Bullets):**
  - **Bảng chuẩn `weather_daily.parquet` (`345.177` dòng × `22` cột = `5.479` ngày × `63` tỉnh):**
    - Quy đổi đơn vị chuẩn: gió `m/s × 3,6 → km/h`, mây `0..1 × 100 → %`, hướng gió trung bình ngày tính bằng **trung bình vector `(u_mean, v_mean)`** → `wind_direction ∈ [0, 360)` và `(wind_sin, wind_cos)`.
    - Vượt qua **7/7 bất biến Data Contract** (`PASSED`, `22/22` unit tests trong `tests/test_preprocessing.py`).
  - **Phát hiện không gian quan trọng — `63` tỉnh trên `60` ô lưới ERA5 (`0,25°`):**
    - **3 cặp tỉnh lân cận dùng chung tâm ô lưới ERA5:** Bình Dương & Đồng Nai `(11,00°N, 106,75°E)`; Nam Định & Thái Bình `(20,50°N, 106,25°E)`; Phú Thọ & Vĩnh Phúc `(21,25°N, 105,50°E)`.
  - **Phân tách 3 gói dữ liệu chuyên biệt chống rò rỉ:**
    - `H02 → TV3`: `city_climate_profiles` (`63` tỉnh × `22` đặc trưng khí hậu thuần túy; tách riêng tọa độ/vùng sang `city_metadata.csv`).
    - `H03 → TV4`: `daily_prediction_dataset.parquet` (`345.177 × 35` cột, thêm biến synoptic `dewpoint_depression`, `cape_max`, `tcwv_mean`, `pressure_msl_mean`, `solar_radiation_sum_mj` và nhãn ngày kế tiếp theo lịch tường minh).
    - `H04 → TV5`: `weather_daily.parquet` + `quality_report.json` + `14` hình PNG + bản đồ tương tác HTML.
- **Hình minh họa:** `reports/figures/data_quality/dq03_spatial_grid_and_elevation.png` & `reports/figures/data_quality/dq05_contract_invariants_dashboard.png`.
- **Ghi chú thuyết trình:** Giải thích vì sao hướng gió không được lấy trung bình cộng góc độ (`359°` và `1°` trung bình số học ra `180°` là sai vật lý) mà phải qua thành phần vector `(u, v)`.

---

### Slide 6 — Khám Phá Khí Hậu EDA (1): Hoàn Lưu Gió Mùa Và Phân Hóa Không Gian (`TV2`)
- **Người trình bày:** TV2 (`1:00`)
- **Nội dung chính (Bullets):**
  - **Hoàn lưu gió mùa đối lập rõ rệt theo mùa (`eda01`):**
    - *Mùa Đông (`DJF`):* Áp cao lục địa phía Bắc (**`~1018–1020 hPa`**) đẩy gió Đông Bắc lạnh xuống Bắc Bộ & Trung Bộ.
    - *Mùa Hè (`JJA`):* Vùng áp thấp nóng phía Bắc (**`~1001–1005 hPa`**) kết hợp gió mùa Tây Nam ẩm thổi mạnh vào Nam Bộ & Tây Nguyên.
  - **Bức tranh nhiệt độ (`2010–2024`):**
    - Trung bình toàn quốc: **`25,32°C`**.
    - Cao nhất: **Tây Ninh (`28,50°C`)**, An Giang (`28,02°C`); Thấp nhất: **Lai Châu (`20,20°C`)**, Lâm Đồng (`20,53°C`).
  - **Đối lập giữa Tổng lượng mưa năm và Số ngày mưa (`>= 1 mm`, `eda02`):**
    - Tổng mưa cao nhất tại tâm mưa bão miền Trung: **Thừa Thiên Huế (`3.132,9 mm/năm`)**, Quảng Nam (`2.930,4 mm/năm`); khô nhất tại vùng khuất gió **Ninh Thuận (`1.179,1 mm/năm`)**, Đắk Lắk (`1.254,2 mm/năm`).
    - Tần suất ngày mưa từ **`147,9 ngày/năm`** (Thanh Hóa) tới **`255,6 ngày/năm`** (Hà Giang) và `253,4 ngày/năm` (Cà Mau).
- **Hình minh họa:** `reports/figures/eda/eda01_synoptic_weather_maps_4seasons.png` & `reports/figures/eda/eda02_precipitation_synoptic_map.png`.
- **Ghi chú thuyết trình:** Chỉ ra trên bản đồ vì sao Huế mưa lớn theo đợt bão Thu–Đông còn Hà Giang số ngày mưa nhiều do mưa nhẹ vùng núi và hiệu ứng drizzle của lưới ERA5.

---

### Slide 7 — Khám Phá Khí Hậu EDA (2): Lệch Pha Mùa Mưa Và Động Lực Mưa Ngày Kế Tiếp (`TV2`)
- **Người trình bày:** TV2 (`1:00`)
- **Nội dung chính (Bullets):**
  - **Hiện tượng lệch pha đỉnh mưa dọc lãnh thổ (`eda03`):**
    - Bắc Bộ đạt đỉnh **tháng 8** (`362,5–371,3 mm`); Tây Nguyên & Đông Nam Bộ **tháng 9** (`298,4–305,5 mm`); ĐBSCL **tháng 10** (`323,1 mm`); **Bắc Trung Bộ tháng 10 (`499,2 mm`)** và **Duyên hải Nam Trung Bộ lùi sang tháng 11 (`377,2 mm`)**.
    - Đỉnh nhiệt Tây Nguyên & Nam Bộ rơi vào **tháng 4** (trước mùa mưa), trong khi Bắc Bộ & Trung Bộ rơi vào **tháng 6**.
  - **Xu hướng ấm lên 15 năm (`eda08`):** Nhiệt độ TB tăng tuyến tính **`+0,51°C / thập kỷ`** (`2010: 25,41°C` → `2024: 25,93°C`) → bắt buộc chia tập theo thời gian, không random split!
  - **Cơ sở định lượng cho dự đoán `rain_tomorrow` (`eda06`, `eda09`, toàn kỳ `2010–2024`):**
    - Tỷ lệ ngày mưa toàn tập **`56,62%`** (Thanh Hóa `40,51%` .. Hà Giang `69,97%`).
    - Tương quan mạnh nhất với mưa ngày mai: `precipitation_hours` (**`r = +0,5241`**), `relative_humidity_mean` (**`+0,4545`**), `tcwv_mean` (**`+0,4488`**), `dewpoint_depression` (**`-0,4387`**), `cloud_cover_mean` (`+0,4018`).
    - Tính bền vững chuỗi mưa (*Markov Persistence* 15 năm): `P(Mưa t+1 | Mưa t) =` **`81,51%`** vs `P(Mưa t+1 | Khô t) =` **`24,14%`** (chênh **`57,37 điểm %`**) → khẳng định vai trò sống còn của biến trễ `lag` và trượt `rolling`.
- **Hình minh họa:** `reports/figures/eda/eda03_seasonal_cycles_by_region.png` & `reports/figures/eda/eda09_rain_imbalance_and_persistence.png` (hoặc `eda06`).
- **Ghi chú thuyết trình:** Chuyển ý mạch lạc từ EDA của TV2 sang hai mô hình chuyên sâu của TV3 (cần đặc trưng mùa vụ/lệch pha) và TV4 (cần đặc trưng ẩm cột synoptic + chuỗi trễ).

---

### Slide 8 — Phân Cụm Khí Hậu (1): Không Gian Đặc Trưng & Thiết Kế Phương Pháp (`TV3`)
- **Người trình bày:** TV3 (`1:30`)
- **Cơ sở đầu vào đã xác thực từ gói `H02` (TV2 → TV3):**
  - Bảng `city_climate_profiles` (`63` tỉnh × `22` biến khí hậu thuần túy: nền nhiệt, biên độ nhiệt ngày/năm, tổng mưa, ngày mưa, ngày mưa lớn `>= 20 mm`, chỉ số mùa vụ Walsh–Lawler `SI`, số tháng khô `< 60 mm`, ẩm, gió, áp, mây, bức xạ, `TCWV`).
  - **Kỷ luật chống ép cụm:** Tuyệt đối loại bỏ `city_id`, `region`, `latitude`, `longitude`, `elevation` khỏi ma trận huấn luyện; chỉ dùng địa lý ở bước hậu kiểm và vẽ bản đồ.
  - **Cơ sở tham chiếu từ EDA Preview của TV2 (`eda07`):** Phép chiếu PCA trên `22` biến chuẩn hóa giải thích **`54,78%` tổng phương sai** (`PC1 = 34,02%` trục nhiệt – biên độ năm; `PC2 = 20,76%` trục cường độ mưa Thu–Đông).
- **Chọn đặc trưng: `22` → `17` biến:**
  - Loại `pressure_mean_annual` vì gần như là độ cao (`r = −0,93`).
  - Loại `4` biến trùng thông tin (`abs(r) >= 0,95`): `temp_min_mean`, `temp_std_daily`, `wind_speed_mean_annual`, `wind_speed_max_p95`.
  - Chuẩn hóa bằng `StandardScaler`.
- **Thiết kế so sánh:**
  - K-Means và Agglomerative (Ward), `k = 2..7`, đánh giá bằng Silhouette, Davies–Bouldin và Calinski–Harabasz.
  - Fit trên **`60` ô lưới duy nhất** rồi gán nhãn cho `63` tỉnh, để `3` cặp tỉnh trùng ô lưới không bị tính hai lần.
- **Hình minh họa:** `reports/figures/clustering/clu01_k_selection.png`.
- **Ghi chú thuyết trình:** Nhấn mạnh mô hình không biết tỉnh nằm ở đâu, chỉ nhìn thấy khí hậu. Bản đồ ở slide sau vì thế là kết quả, không phải đầu vào.
- **Trạng thái:** `[CHỜ TV4 REVIEW H05]`.

---

### Slide 9 — Phân Cụm Khí Hậu (2): Lựa Chọn Số Cụm, Độ Ổn Định & Diễn Giải Vùng Khí Hậu (`TV3`)
- **Người trình bày:** TV3 (`1:30`)
- **Chọn K-Means, `k = 5`:**

  | Mô hình (`60` ô lưới) | Silhouette *(↑)* | Davies–Bouldin *(↓)* | Calinski–Harabasz *(↑)* | Cụm nhỏ nhất |
  |---|---:|---:|---:|---:|
  | K-Means `k = 4` | `0,3585` | `1,0374` | `23,31` | 7 |
  | **K-Means `k = 5`** | **`0,3764`** | **`1,0225`** | **`23,31`** | **6** |
  | Ward `k = 5` | `0,3599` | `1,0269` | `21,76` | 6 |
  | Ward `k = 6` | `0,3792` | `1,0461` | `22,63` | 5 |
  | Ward `k = 7` | `0,3697` | `0,9458` | `20,87` | 2 |

- **Ổn định (ARI):** `30` seed `1,0000`; lấy mẫu con `80%` `0,9294`; so với Ward `0,9143`; ba giai đoạn 5 năm so với toàn kỳ `0,9137` / `0,9643` / `0,9637`. Mỗi giai đoạn chỉ `1–2` tỉnh đổi cụm; `3` cặp tỉnh trùng ô lưới luôn cùng cụm.
- **5 cụm khí hậu:**

  | Cụm | Đặc điểm | Số tỉnh | Nhiệt độ TB | Mưa năm | Nơi phân bố |
  |---:|---|---:|---:|---:|---|
  | 0 | Mát ẩm, nhiều ngày mưa | 7 | `21,2°C` | `2.099 mm` | Miền núi phía Bắc và Lâm Đồng |
  | 1 | Ít mưa, biên độ nhiệt ngày lớn | 6 | `23,5°C` | `1.698 mm` | Tây Nguyên, Điện Biên, Sơn La |
  | 2 | Biên độ nhiệt năm lớn, ít nắng | 19 | `24,5°C` | `1.930 mm` | Đồng bằng và trung du Bắc Bộ, Thanh Hóa, Nghệ An |
  | 3 | Mưa nhiều, không có tháng khô | 9 | `26,0°C` | `2.523 mm` | Hà Tĩnh đến Phú Yên |
  | 4 | Nóng quanh năm, nhiều nắng | 22 | `27,6°C` | `1.996 mm` | Nam Bộ, Khánh Hòa, Ninh Thuận, Bình Thuận |

- **So với 8 vùng hành chính:** `ARI = 0,415`. Tìm lại được Đồng bằng sông Hồng, Đông Nam Bộ và ĐBSCL, nhưng gộp Tây Nguyên với Điện Biên, Sơn La và tách đôi hai vùng ven biển miền Trung.
- **Hình minh họa:** `reports/figures/clustering/clu03_map.png` và `clu04_profiles.png`.
- **Ghi chú thuyết trình:** Nói rõ giới hạn: Silhouette `0,3764` là mức tách biệt vừa phải, vì khí hậu thay đổi dần. Nếu bị hỏi vì sao không chọn Ward `k = 6` hay `k = 7`: `k = 6` chỉ hơn ở Silhouette và kém hai chỉ số kia; `k = 7` có cụm chỉ `2` ô lưới.
- **Trạng thái:** `[CHỜ TV4 REVIEW H05]`.

---

### Slide 10 — Thiết Kế Dự Đoán Mưa Ngày Kế Tiếp: Chống Rò Rỉ & `75` Đặc Trưng `EXTENDED` (`TV4`)
- **Người trình bày:** TV4 (`1:00`)
- **Nội dung chính (Bullets):**
  - **Định nghĩa nhãn & Quy ước mốc giờ tích lũy (`valid_time` snapshot `v1`):**
    - Tại ngày quan sát `obs_date = t` (khép sổ **`23:00` giờ VN ngày `t`**), dự báo `rain_tomorrow = 1` nếu lượng mưa ngày lịch kế tiếp `(city_id, t + 1) >= 1,0 mm` (kiểm soát độ nhạy dịch `-1h`: chỉ `0,8703%` = `2.402/276.003` ngày train đổi nhãn).
    - Ghép nhãn theo khóa lịch tường minh `(city_id, obs_date + 1 ngày)` — không bao giờ nhảy qua ngày khuyết hay xuyên tỉnh.
  - **Chia tập chặt theo thời gian & cắt biên chống rò rỉ (`model-ready`):**
    - **Train (`2010-01-09 .. 2021-12-30`):** **`275.562` dòng** (`56,83%` mưa; bỏ `504` dòng 8 ngày đầu làm lịch sử 24h & `63` dòng `2021-12-31` vắt nhãn sang 2022; Markov `train-only`: `81,31%` vs `24,60%`).
    - **Validation (`2022-01-01 .. 2023-12-30`):** **`45.927` dòng** (`57,00%` mưa; bỏ `63` dòng `2023-12-31` vắt nhãn sang Test 2024).
    - **Test Holdout (`2024-01-01 .. 2024-12-30`):** **`22.995` dòng** (`54,23%` mưa); ngày cuối `2024-12-31` (`63` dòng `<NA>`) tách riêng làm suy luận ngoại mẫu cho `2025-01-01`.
  - **Kỹ nghệ đặc trưng nhân quả (`float64`, mọi rolling đều `shift(1)` trong từng tỉnh):**
    - **`CORE` (`50` biến):** `7` địa lý/lịch + `13` biến ngày `t` + `22` biến trễ (`lag 1, 2, 3, 7`) + `8` biến trượt (`3, 7` ngày).
    - **`EXTENDED` (`75` biến = `50 CORE + 25 EXTENDED-only`):** bổ sung `dewpoint_mean`, `dewpoint_depression`, `pressure_msl_mean`, `wind_speed_mean_kmh`, `cape_max`, `tcwv_mean`, `solar_radiation_sum_mj` cùng `12` lag & `6` rolling `shift(1)`.
- **Hình/Bảng đi kèm:** Sơ đồ trục thời gian Train / Val / Test (cắt ngày biên `12-31`) & bảng cấu trúc `75` biến `EXTENDED`.

---

### Slide 11 — Tuyển Chọn Lưới `88` Mô Hình, Khóa Ngưỡng `0,46` Và Niêm Phong Holdout (`TV4`)
- **Người trình bày:** TV4 (`1:00`)
- **Nội dung chính (Bullets):**
  - **Lưới thực nghiệm cố định `88` ứng viên trên `Validation (2022–2023, n = 45.927)`:**
    - `Logistic Regression` (`16`), `Decision Tree` (`48`), `Random Forest` (`24`) × 2 bộ biến (`CORE` 50 / `EXTENDED` 75), `random_seed = 42`.
    - Đại diện tốt nhất của cả 3 họ đều vượt xa 3 Baseline trên Validation; bộ biến `EXTENDED` cải thiện đồng thời `PR-AUC`, `ROC-AUC`, `F1` và `Brier` cho cả LR (`+0,0030` PR-AUC) và RF (`+0,0018` PR-AUC).
  - **Quy tắc chọn mô hình bất biến & Khóa niêm phong trước khi mở Test:**
    - Lọc dung sai `ap_tol = 0,002`, `roc_tol = 0,002` + phá hòa 8 khóa → chọn **`extended__rf__n_120__d_18__leaf_20__cw_none`** (`Val PR-AUC = 0,915923`, `Val ROC-AUC = 0,896196`, `Val Brier = 0,128687`).
    - Quét `91` ngưỡng (`0,05..0,95`) trên Validation → khóa **`threshold = 0,46`** đạt đỉnh **`Val F1 = 0,844413`** (`Precision = 0,8156`, `Recall = 0,8753`).
  - **Kỷ luật Holdout 1 lần duy nhất (`One-shot Atomic Receipt`):**
    - Khóa `lock-tv4-extended__rf__n_120__d_18__leaf_20__cw_none-20261207-v1`, nén `rain_model_bundle.joblib` (`compress=3`) còn **`24,992 MiB`** (`~0,63 s` nạp, sai số reload `3,33e-16`), chặn chấm lặp bằng biên nhận bất biến `COMPLETED`.
- **Hình minh họa:** `reports/figures/prediction/val_pr_and_threshold_sweep.png`.

---

### Slide 12 — Kết Quả Holdout `Test 2024` Và Đối Sánh Trung Thực Với 3 Baseline (`TV4`)
- **Người trình bày:** TV4 (`1:00`)
- **Bảng kết quả trung tâm trên `Test 2024` (`2024-01-01 .. 2024-12-30`, `n = 22.995`, mưa dương `54,23%`):**

| Mô hình / Đường cơ sở | Ngưỡng | `PR-AUC` | `ROC-AUC` | `F1` | `Precision` | `Recall` | `Accuracy` | `Brier` *(↓)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Final RF (EXTENDED, 75 biến)`** | **`0,46`** | **`0,9201`** | **`0,9135`** | **`0,8488`** | `0,8173` | `0,8828` | **`0,8294`** | **`0,1186`** |
| `BL-3 Persistence` (`rain_today`) | `0,50` | `0,7786` | `0,8118` | `0,8277` | **`0,8279`** | `0,8276` | `0,8132` | `0,1526` |
| `BL-2 Historical Prior` (`city×month`) | `0,50` | `0,8467` | `0,8334` | `0,7825` | `0,7687` | `0,7968` | `0,7598` | `0,1664` |
| `BL-1 Majority` (luôn dự báo mưa) | `0,50` | `0,5423` | `0,5000` | `0,7032` | `0,5423` | **`1,0000`** | `0,5423` | `0,4577` |

- **Nhận xét khoa học trung thực:**
  - `Final RF` vượt toàn bộ 3 baseline trên cả 5 chỉ số tổng hợp & hiệu chỉnh: **`+0,0734 PR-AUC`**, **`+0,0801 ROC-AUC`**, **`+0,0211 F1`**, **`+0,0163 Accuracy`**, giảm **`−0,0340 Brier`**; hiệu chỉnh xác suất tốt với **`ECE (10 bins) = 0,0291`**.
  - Ma trận nhầm lẫn (`thr = 0,46`): `TN = 8.065`, `FP = 2.460`, `FN = 1.462`, `TP = 11.008`.
  - Đánh đổi tại ngưỡng tối ưu `F1` (`0,46`): `Precision` thấp hơn nhẹ so với `BL-3 Persistence` (`0,8173` vs `0,8279`, `−0,0105`) để tăng mạnh `Recall` lên `0,8828` (`+0,0552` so với `BL-3`).
- **Hình minh họa:** `reports/figures/prediction/test_confusion_and_baseline_comparison.png` & `reports/figures/prediction/test_pr_roc_curves.png`.

---

### Slide 13 — Phân Rã Hiệu Năng Theo Mùa/Vùng/`60` Lưới Và Phân Tích Lỗi (`TV4`)
- **Người trình bày:** TV4 (`1:00`)
- **Nội dung chính (Bullets):**
  - **Theo 4 mùa (`target_date`) & 8 vùng khí hậu:**
    - Mạnh nhất vào mùa mưa `JJA` (**`F1 = 0,9015`**, `PR-AUC = 0,9491`) và `SON` (`F1 = 0,8741`); thấp hơn vào mùa khô/giao mùa `DJF` (`F1 = 0,7476`) & `MAM` (`F1 = 0,7794`).
    - Theo vùng: cao nhất tại **ĐBSCL (`F1 = 0,9113`, `PR-AUC = 0,9530`, `Brier = 0,0805`)**, Đông Nam Bộ (`0,8861`), Tây Nguyên (`0,8844`); thách thức nhất tại **Bắc Trung Bộ (`F1 = 0,7797`, `Brier = 0,1593`)** và ĐB Sông Hồng (`0,7861`).
    - Theo 63 tỉnh: `F1` từ **`0,7352` (Thanh Hóa)**, `0,7385` (Nghệ An) đến **`0,9339` (Sóc Trăng)**, `0,9289` (Cà Mau); `PR-AUC` cao nhất tại **Hà Giang (`0,9685`)**.
  - **Kiểm định độ nhạy `60` ô lưới ERA5 (`eff_n = 21.900`):**
    - `PR-AUC = 0,9210` (`+0,0009`), `ROC-AUC = 0,9136`, `F1 = 0,8499` (`+0,0011`), `Brier = 0,1183`; `max_prob_abs_diff = 0,0` trên cả 3 cặp tỉnh trùng lưới → không làm sai lệch kết luận.
  - **Cơ cấu lỗi & Động lực đặc trưng (`Gini`):**
    - Dải xác suất cận ngưỡng **`[0,36, 0,56]`** chỉ chiếm `12,42%` mẫu nhưng tập trung **`32,48%` tổng lỗi** (`1.274 / 3.922` lỗi; tỷ lệ sai trong dải `44,59%`); tháng giao mùa `4/2024` (`F1 = 0,5607`), `5/2024` (`21,40%` lỗi) và `11/2024` (`22,80%` lỗi) là điểm yếu chính.
    - `50` biến `CORE` đóng góp **`76,03%`** Gini, `25` biến `EXTENDED-only` đóng góp **`23,97%`** (`7/20` biến top đầu, nổi bật `dewpoint_depression` hạng 5 và `tcwv_mean` hạng 7).
- **Hình minh họa:** `reports/figures/prediction/test_season_region_60grid.png`, `reports/figures/prediction/test_city_performance_and_importance.png` & `reports/figures/prediction/test_calibration_and_prob_dist.png`.

---

### Slide 14 — Kiến Trúc Dashboard Streamlit 5 Trang & Bảo Vệ Hợp Đồng Offline (`TV5`)
- **Người trình bày:** TV5 (`1:30`)
- **Nội dung chính (Bullets):**
  - **Kiến trúc chỉ đọc, `100%` offline (`app/config.py`, `app/contracts.py`, `app/ui_components.py`, `app/streamlit_app.py`):**
    - Tuyệt đối không gọi API thời tiết ngoài, không fit lại clustering, không retrain model và không chấm lại Holdout `Test 2024`.
    - Bộ nhớ đệm `@st.cache_data` / `@st.cache_resource` gắn khóa vân tay tệp `(resolved_path, mtime_ns, size_bytes)` → tự làm mới ngay khi đổi tệp/phiên bản, giữ tốc độ dựng trang **`< 3,0 giây`** sau nạp đầu.
    - Ánh xạ đường dẫn ngoài repo qua CLI / biến môi trường / Sidebar mà không sửa tệp niêm phong `locked_selection.json`.
  - **Ba chốt chặn an toàn giao diện & Truyền thông rủi ro:**
    1. *Chẩn đoán `BLOCKED` tường minh:* Khi thiếu/lệch phiên bản `H04/H05/H06`, khóa riêng thành phần phụ thuộc và chỉ đích danh chủ gói xử lý (`TV2/TV3/TV4`), không âm thầm fallback; chế độ khung `[MOCK]` tách biệt hoàn toàn với biểu ngữ cảnh báo đỏ.
    2. *Chuẩn hóa không gian & thời gian:* Bản đồ GeoJSON offline hiển thị đủ `63` tỉnh + **QĐ. Hoàng Sa & QĐ. Trường Sa**; tách bạch rõ **`obs_date` (khép sổ 23:00 VN)** và **`target_date` (`t + 1`)**.
    3. *Ba lớp cảnh báo suy luận:* Cảnh báo dải bất định **`[0,36, 0,56]`**, ghi chú **3 cặp tỉnh trùng ô lưới ERA5**, và cảnh báo **ngoại mẫu `2024-12-31 → 2025-01-01`** (`16/63` tỉnh dự báo mưa, `12/16` tỉnh dọc miền Trung — Phú Yên `0,9740`, Bình Định `0,9599`, Huế `0,9241`; minh họa suy luận, không có nhãn thực tế).
- **Hình/Bảng đi kèm:** Sơ đồ kiến trúc 5 trang Dashboard + Ảnh chụp màn hình Trang 4 (Thanh xác suất `prob_rain`, vạch ngưỡng `0,46` và vùng bất định `[0,36, 0,56]`).

---

### Slide 15 — Trình Diễn Hệ Thống (Live Demo), Kiểm Thử Tự Động & Giới Hạn Nghiên Cứu (`TV5`)
- **Người trình bày:** TV5 (`1:00` + chuyển sang Live Demo)
- **Nội dung chính (Bullets):**
  - **Hệ thống kiểm chứng tự động toàn kho mã (`77+` bài kiểm thử `pytest` + CLI kiểm nhận):**
    - `tests/test_preprocessing.py` (`22` ca), `tests/test_prediction.py` (`22` ca), `tests/test_app_integration.py` (`33+` ca) + `scripts/verify_tv5_handoffs.py` xuất biên bản SHA-256 theo mẫu `H04–H06`.
  - **Lộ trình Demo trực tiếp 5 trang trên Dashboard:**
    - `Trang 1` (Tổng quan & Hợp đồng `H04–H06`) → `Trang 2` (EDA & Bản đồ Việt Nam) → `Trang 3` (Trạng thái kiểm nhận phân cụm `H05`) → `Trang 4` (Suy luận 8 ngày lịch sử 1 tỉnh & toàn quốc `63` tỉnh) → `Trang 5` (Hiệu năng Holdout & Giới hạn).
  - **6 giới hạn cốt lõi được truyền thông minh bạch:**
    1. Độ phân giải lưới ERA5 `0,25°` (~`27 km`) làm trơn địa hình dốc & tạo `3` cặp tỉnh trùng ô lưới (`60` lưới / `63` tỉnh).
    2. Thiên lệch mưa phùn mô hình (*Drizzle bias*: `34,05%` giờ có `0 < p < 0,1 mm/h`) & ước cao tần suất mưa nhẹ vùng núi.
    3. Thiếu tự nhiên `44,78%` ở biến đối lưu `cin_j_kg`.
    4. Biên múi giờ ngày đầu `2010-01-01` (`17` giờ) & quy ước tích lũy khép sổ `23:00` giờ VN.
    5. Độ chính xác giảm vào tháng giao mùa (`T4, T5, T11`) và vùng Bắc Trung Bộ (`F1 = 0,7797`).
    6. Bất định tập trung ở `[0,36, 0,56]` (`32,48%` lỗi) & phạm vi nghiên cứu học thuật (không thay thế dự báo nghiệp vụ thời gian thực của NCHMF).
- **Phương án dự phòng sẵn sàng:** Bộ `20` biểu đồ PNG độ phân giải cao (`5` DQ + `9` EDA + `6` Prediction) + bản đồ tự chứa `vietnam_interactive_weather_map.html`.

---

### Slide 16 — Tổng Kết Đóng Góp, Hướng Phát Triển Và Thảo Luận (Q&A)
- **Người trình bày:** TV5 (`1:00`)
- **Nội dung chính (Bullets):**
  - **Đóng góp nổi bật của đồ án:**
    1. Xây dựng chuỗi dữ liệu khí hậu Việt Nam chuẩn hóa 15 năm (`2010–2024`, `345.177` dòng ngày × `22` cột từ `8,28` triệu bản ghi giờ ERA5) có kiểm định bất biến tự động và phân tích EDA khí tượng toàn diện.
    2. Thiết lập khuôn khổ phân cụm vùng khí hậu khách quan không bị dẫn dắt bởi nhãn địa lý *(hoàn tất tích hợp ngay khi chốt gói `H05` của TV3)*.
    3. Xây dựng mô hình `Random Forest (75 biến EXTENDED, thr = 0,46)` tuân thủ kỷ luật chống rò rỉ nghiêm ngặt và niêm phong Holdout 1 lần, đạt `PR-AUC = 0,9201`, `ROC-AUC = 0,9135`, `F1 = 0,8488`, `ECE = 0,0291` trên `Test 2024`.
    4. Triển khai Dashboard Streamlit 5 trang offline có chốt chặn hợp đồng dữ liệu và cơ chế cảnh báo bất định xác suất/ngoại mẫu/trùng lưới.
  - **Hướng phát triển tiếp theo:**
    - Tối ưu ngưỡng quyết định thích ứng theo mùa/vùng khí hậu trên tập Validation và thử nghiệm hiệu chỉnh xác suất hậu nghiệm (*Platt / Isotonic*).
    - Kết hợp dữ liệu trạm đo mưa mặt đất để hiệu chỉnh thiên lệch mưa phùn (*bias correction*) của lưới ERA5 và bổ sung biến hoàn lưu mực cao (`850 / 500 hPa`) cùng giải thích mô hình bằng `SHAP`.
  - **Lời cảm ơn & Mời Hội đồng đặt câu hỏi (Q&A).**
