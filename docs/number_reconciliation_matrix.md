# Ma Trận Đối Chiếu Số Liệu Toàn Dự Án (`Number Reconciliation Matrix`)

> **Người nắm giữ & duy trì:** Thành viên 5 (**TV5** — theo phân công tại `docs/data_artifact_delivery.md` dòng 159 và `task.md` Mục 10.3 `DOC-01..03`).
> **Mục đích:** Bảo đảm **100% số liệu định lượng** xuất hiện trên **Dashboard (`app/`)**, **Báo cáo tổng kết (`docs/final_report.md`)** và **Slide thuyết trình (`docs/slide_deck.md`)** khớp tuyệt đối với hiện vật dữ liệu gốc (`METADATA/manifest.json` nguồn, `quality_report.json`, `split_summary.csv`, `data/PROCESSED/manifest.json`, `locations.csv`) và các báo cáo chuyên môn đã bàn giao (`docs/tv1_report_section.md`, `docs/tv2_report_section.md`, `docs/tv4_report_section.md`).
> **Quy tắc bất biến:** Không tự ý làm tròn lệch quy ước, không trộn số liệu giữa các phiên bản và **tuyệt đối không điền số ước đoán** cho các gói đang chờ. Số liệu `H05/H07` của TV3 đã điền từ hiện vật thật và đang chờ TV4 review.

---

## 1. Giải Thích Rõ 5 Cặp Số Dễ Gây Nhầm Lẫn Khi Đọc Báo Cáo & Bảo Vệ Đề Tài

Khi hội đồng chấm hoặc người đọc đối chiếu chéo giữa phần Tiền xử lý/EDA (TV2) và phần Mô hình dự đoán mưa (TV4), có **5 cặp con số hoàn toàn nhất quán về toán học** nhưng dễ bị hiểu nhầm là mâu thuẫn nếu không nêu rõ ngữ cảnh tính toán:

### 1.1. `63` tỉnh/thành phố vs `60` ô lưới ERA5 (`0,25° × 0,25°`)
- **Con số hành chính (`63` địa điểm):** `configs/locations.csv` (gồm `64` dòng tính cả dòng tiêu đề header) định nghĩa đúng **`63` `city_id` duy nhất** đại diện cho 63 tỉnh/thành phố Việt Nam (từ `an_giang` đến `yen_bai`). Toàn bộ bảng dữ liệu chuẩn đều nhân theo `63` địa điểm (`5.479 ngày × 63 = 345.177 dòng`).
- **Con số vật lý không gian (`60` ô lưới ERA5):** Lưới tái phân tích ERA5 có độ phân giải góc `0,25° × 0,25°` (~`27 km`). Do khoảng cách tâm hành chính của một số tỉnh lân cận nhỏ hơn bước lưới, có **3 cặp tỉnh rơi vào cùng một tâm ô lưới ERA5**:
  1. `binh_duong` (Bình Dương) & `dong_nai` (Đồng Nai) — cùng ô lưới **`(11,00°N, 106,75°E)`**
  2. `nam_dinh` (Nam Định) & `thai_binh` (Thái Bình) — cùng ô lưới **`(20,50°N, 106,25°E)`**
  3. `phu_tho` (Phú Thọ) & `vinh_phuc` (Vĩnh Phúc) — cùng ô lưới **`(21,25°N, 105,50°E)`**
- **Hệ quả kiểm soát:** `63 − 3 = 60` chuỗi thời gian khí tượng độc lập. Trên `Test 2024`, TV4 đã kiểm định độ nhạy 60 ô lưới (`metrics_60_grids.csv` với `eff_n = 21.900`, xác nhận `max_prob_abs_diff = 0,0` giữa các cặp trùng) cho thấy `PR-AUC = 0,9210` và `F1 = 0,8499` chỉ chênh `+0,0009` và `+0,0011` so với kết quả trên 63 tỉnh (`PR-AUC = 0,9201`, `F1 = 0,8488`).

### 1.2. `8.284.248` dòng hourly thô vs `8.283.807` dòng hourly sau lọc biên múi giờ
- **Trước khi quy đổi múi giờ (`8.284.248` dòng):** 15 tệp Parquet gốc (`era5_hourly_2010..2024.parquet`) cắt theo chuẩn giờ quốc tế `UTC` (`2010-01-01 00:00 UTC` đến `2024-12-31 23:00 UTC`), gồm `11` năm thường (`551.880` dòng/năm) + `4` năm nhuận `2012, 2016, 2020, 2024` (`553.392` dòng/năm) = **`8.284.248` dòng × `82` cột**.
- **Sau khi đổi sang `Asia/Ho_Chi_Minh` (`UTC+7`) và lọc giai đoạn `[2010-01-01, 2024-12-31]` (`8.283.807` dòng):**
  - `7` khung giờ cuối của ngày `2024-12-31` theo `UTC` (`17:00..23:00 UTC`) khi cộng `+7 giờ` đã tràn sang rạng sáng **`2025-01-01` (`00:00..06:00` giờ VN)**. Pipeline loại bỏ đúng `63 tỉnh × 7 giờ =` **`441` dòng tràn năm**, còn lại `8.284.248 − 441 =` **`8.283.807` dòng**.
  - Ở đầu chuỗi, mốc `2010-01-01 00:00 UTC` tương ứng `2010-01-01 07:00` giờ VN, nên riêng ngày đầu tiên `2010-01-01` mỗi tỉnh chỉ có **`17` giờ** (`07:00–23:00` giờ VN), còn toàn bộ `5.478` ngày từ `2010-01-02` đến `2024-12-31` đều đủ **`24` giờ/ngày** (`63 × 17 + 63 × 5.478 × 24 = 1.071 + 8.282.736 = 8.283.807` dòng — khớp tuyệt đối!).

### 1.3. Số dòng chia tập thô của TV2 (`split_summary.csv`) vs Số dòng `model-ready` chống rò rỉ của TV4
TV2 gắn cột `split` theo năm lịch trên các ngày có nhãn `rain_tomorrow` (`345.114` dòng có nhãn + `63` dòng ngày cuối `2024-12-31` mang nhãn `<NA>` = `345.177` dòng), trong khi TV4 thực hiện thêm bước lọc chống rò rỉ biên năm và bảo đảm cửa sổ lịch sử 8 ngày đủ 24 giờ cho đặc trưng trễ/trượt (`lag 1..7`, `rolling 3..7` với `shift(1)`):

| Tập dữ liệu | TV2 `split_summary.csv` (Đầu vào `H03`) | TV4 `model-ready` (Đưa vào huấn luyện/đánh giá) | Chênh lệch số dòng & Giải thích toán học chính xác |
|---|---:|---:|---|
| **Train** | **`276.129`** dòng (`2010-01-01..2021-12-31`)<br/>`156.753` mưa (**`56,77%`**) | **`275.562`** dòng (`2010-01-09..2021-12-30`)<br/>`156.591` mưa (**`56,83%`**) | **Chênh `−567` dòng (`= 9 ngày × 63 tỉnh`):**<br/>• Bỏ **`504` dòng** (`8 ngày × 63 tỉnh`, `2010-01-01..2010-01-08`): ngày `2010-01-01` chỉ có 17 giờ và cần đủ 8 ngày lịch sử 24 giờ cho `lag7`/`rolling7` sau `shift(1)`.<br/>• Bỏ **`63` dòng** (`1 ngày × 63 tỉnh`, `2021-12-31`): vì nhãn `rain_tomorrow` của ngày này là mưa ngày `2022-01-01` (thuộc tập Validation) — giữ lại sẽ gây rò rỉ biên năm! |
| **Validation** | **`45.990`** dòng (`2022-01-01..2023-12-31`)<br/>`26.192` mưa (**`56,95%`**) | **`45.927`** dòng (`2022-01-01..2023-12-30`)<br/>`26.179` mưa (**`57,00%`**) | **Chênh `−63` dòng (`= 1 ngày × 63 tỉnh`):**<br/>• Bỏ **`63` dòng** ngày `2023-12-31` vì nhãn `rain_tomorrow` nằm ở `2024-01-01` (thuộc tập Holdout Test 2024).<br/>• Ngày đầu `2022-01-01` không bị mất vì cửa sổ lịch sử 8 ngày cuối năm 2021 được lấy hợp lệ từ quá khứ. |
| **Test (2024)** | **`22.995`** dòng (`2024-01-01..2024-12-30`)<br/>`12.470` mưa (**`54,23%`**) | **`22.995`** dòng (`2024-01-01..2024-12-30`)<br/>`12.470` mưa (**`54,23%`**) | **Chênh `0` dòng (`365 ngày × 63 tỉnh = 22.995`):**<br/>• Năm 2024 là năm nhuận (`366` ngày); ngày cuối `2024-12-31` (`63` dòng) không có ngày `2025-01-01` nên nhãn là `<NA>`, dùng riêng cho suy luận ngoại mẫu (`63` dòng). TV4 nạp kèm `504` dòng lịch sử `2023-12-24..2023-12-31` chỉ để tính `lag`/`rolling`, không đưa vào mẫu chấm điểm. |

### 1.4. Xác suất chuyển trạng thái Markov (`Persistence`) toàn kỳ của TV2 vs Tính lại sạch `train-only` của TV4
- **Trong EDA của TV2 (`docs/tv2_report_section.md` Mục 4.4):** Tính mô tả khám phá trên toàn bộ chuỗi có nhãn 15 năm `2010–2024` (`345.114` dòng):
  - `P(Mưa ngày mai | Hôm nay mưa) = 81,51%`
  - `P(Mưa ngày mai | Hôm nay khô) = 24,14%`
  - Độ chênh lệch bền vững: **`57,37 điểm %`** (cao gấp `3,38 lần`).
- **Trong báo cáo Mô hình của TV4 (`docs/tv4_report_section.md` Mục 2.3):** Để tuân thủ kỷ luật không nhìn dữ liệu `2022–2024` trong giai đoạn thiết kế mô hình, TV4 tính lại chỉ trên **`model_ready_train` (`275.562` dòng, `2010-01-09..2021-12-30`)**:
  - `P(Mưa ngày mai | Hôm nay mưa) = 81,31%`
  - `P(Mưa ngày mai | Hôm nay khô) = 24,60%`
  - Độ chênh lệch bền vững: **`56,71 điểm %`**.
- **Quy tắc trích dẫn của TV5:** Khi nói về quy luật khí hậu 15 năm ở phần EDA (Chương 3 / Slide EDA), ghi rõ *(toàn kỳ 2010–2024: `81,51%` vs `24,14%`)*. Khi nói về cơ sở huấn luyện mô hình ở phần Dự đoán mưa (Chương 5 / Slide TV4), ghi rõ *(trên tập `model_ready_train`: `81,31%` vs `24,60%`)*.

### 1.5. Nguồn dữ liệu khí tượng thực tế vs Ghi chú cũ trong tài liệu tham khảo ban đầu
- **Nguồn chính xác bắt buộc dùng thống nhất:** Dữ liệu chuỗi thời gian khí tượng tái phân tích lấy từ **Earth Data Hub / Destination Earth (DestinE)**, dẫn xuất từ **Copernicus ERA5 / ECMWF** (Hersbach et al., 2020; Single Levels DOI `10.24381/cds.adbb2d47`, Pressure Levels DOI `10.24381/cds.bd0915c6`, giấy phép **`CC-BY`**); chỉ riêng thuộc tính độ cao tĩnh (`elevation` trong `configs/locations.csv`) được trích từ **Open-Meteo Elevation API** (dựa trên Copernicus DEM).
- **Cảnh báo tránh nhầm lẫn:** Dòng ghi chú ngắn cũ trong đặc tả ban đầu hoặc tệp `docs/eda_references.md` từng gọi vắn tắt là *"Open-Meteo Historical Weather API"*; cả `task.md` Mục 1, `docs/tv2_report_section.md` Mục 1 và `docs/tv4_report_section.md` Mục 1 & 10 đều đã đính chính rõ **không được mô tả nhầm toàn bộ snapshot 15 file hourly 82 cột là tải từ Open-Meteo**.

---

## 2. Bảng Đối Chiếu Định Lượng Xuyên Suốt Toàn Dự Án

### 2.1. Nhóm A — Nguồn Dữ Liệu, Không Gian, Thời Gian & Kiểm Định Chất Lượng (`TV1` & `TV2`)

| Chỉ tiêu / Đại lượng | Giá trị chuẩn xác | Tệp hiện vật nguồn (`JSON/CSV/Code`) | Báo cáo chuyên môn (`TV2/TV4`) | Dashboard (`app/`) | Báo cáo tổng (`final_report.md`) | Slide (`slide_deck.md`) | Trạng thái |
|---|---|---|---|---|---|---|---|
| Mã phiên bản dữ liệu (`dataset_version`) | `era5_hourly_vietnam_63_locations_2010_2024_v1` | `Drive METADATA/manifest.json`, `quality_report.json`, `data/PROCESSED/manifest.json` | TV1, TV2, TV4 | `app/config.py:31` | Chương 1–6 | Slide 2, 3, 4, 11, 14 | **KHỚP 100%** |
| Vân tay đặc tả nguồn (`spec_fingerprint`) & số trường nguồn | `e06a8bff69a373e3...` (`57` trường nguồn = `29` SL + `7×4` PL `850/700/500/300 hPa`, gồm `4` biến thay thế Zarr `skt, ptype, swvl1, swvl2`) | `Drive METADATA/manifest.json`, `variable_catalog.csv` | TV1 Mục 1.1 & 3.2 | Metadata TV1 | Chương 2 (Mục 2.4) | Slide 3 | **KHỚP 100%** |
| Quy mô kho nguồn `H01` (`1.910` tệp manifest nguồn) | **`15` Parquet Hourly** = `822.835.809 B` (**`784,72 MiB`** / `0,766 GiB`); **`1.890` RAW `jsonl.gz`** = `1.852.870.172 B` (**`1,726 GiB`**); `5` METADATA = `76.134 B`; tổng **`2,492 GiB`** (`0` lỗi SHA-256) | `Drive METADATA/manifest.json`, `checksums.sha256`, `reports/handoff_receipts/H01_receipt.md` | TV1 Mục 5.1–5.2 | Metadata TV1 | Chương 2 (Mục 2.4) | Slide 3 | **KHỚP 100%** |
| Khoảng cách ánh xạ lưới ERA5 & mặt đất áp suất (`below_terrain`) | Khoảng cách tới tâm lưới gần nhất: `min 1,85 km / mean 10,41 km / max 17,16 km`; số dòng pressure-level bị mask dưới địa hình: **`0`** trên cả 4 tầng | `Drive METADATA/grid_mapping.csv`, `Drive METADATA/quality_report.json` | TV1 Mục 3.1 & 3.3 | Metadata TV1 | Chương 2 (Mục 2.4) | Slide 3 | **KHỚP 100%** |
| Số tỉnh/thành phố (`city_id`) | **`63`** (`an_giang` .. `yen_bai`) | `configs/locations.csv` (64 dòng cả header) | TV2 Mục 1, TV4 Mục 1 | `EXPECTED_CITY_COUNT = 63` | Chương 1, 2, 3, 5, 6 | Slide 2, 4, 6, 12 | **KHỚP 100%** |
| Số ô lưới ERA5 duy nhất (`0,25° × 0,25°`) | **`60`** ô lưới (`3` cặp tỉnh trùng lưới) | `src/prediction/config.py:42-47` | TV2 Mục 5.1, TV4 Mục 1 & 5.5 | `EXPECTED_GRID_COUNT = 60` | Chương 1, 2, 3, 5, 6, 7 | Slide 2, 5, 13, 15 | **KHỚP 100%** |
| Tọa độ 3 cặp tỉnh trùng lưới ERA5 | Bình Dương–Đồng Nai `(11,00°N, 106,75°E)`; Nam Định–Thái Bình `(20,50°N, 106,25°E)`; Phú Thọ–Vĩnh Phúc `(21,25°N, 105,50°E)` | `configs/locations.csv` | TV2 Mục 5.1, TV4 Mục 5.5 | `DUPLICATE_GRID_COORDS` (`app/config.py:48-52`) | Chương 3, 5, 6 | Slide 5, 13 | **KHỚP 100%** |
| Khoảng thời gian & múi giờ chuẩn | `2010-01-01` đến `2024-12-31` (`Asia/Ho_Chi_Minh`, `5.479` ngày) | `quality_report.json:114-118, 131-132` | TV2 Đầu trang & Mục 3.1 | `DATE_START`, `DATE_END`, `EXPECTED_DAYS_PER_CITY = 5479` | Chương 1, 3, 5, 6 | Slide 2, 4 | **KHỚP 100%** |
| Quy mô đầu vào hourly gốc (UTC) | **`15` tệp**, **`8.284.248` dòng × `82` cột** (`11` năm × `551.880` + `4` năm nhuận × `553.392`) | `quality_report.json:4-85` | TV2 Đầu trang & Mục 2.1 | Trang 1 KPI (`quality_report`) | Chương 3 (Mục 3.2) | Slide 4 | **KHỚP 100%** |
| Dòng trùng khóa hourly & daily | **`0`** trùng hourly; **`0`** trùng `(city_id, date)` daily | `quality_report.json:91, 133` | TV2 Mục 2.1 & 3.4 | `validate_daily_dataframe_contract` | Chương 3 (Mục 3.2, 3.3) | Slide 4, 5 | **KHỚP 100%** |
| Tỷ lệ thiếu cột hourly (`cin_j_kg`) | `81/82` cột thiếu `0,00%`; `cin_j_kg` thiếu **`3.709.405` dòng (`44,78%`)** | `notebooks/01_data_quality.ipynb` | TV2 Mục 2.1 & 5.3 | Trang 1 Quality Summary | Chương 3 (Mục 3.2, 3.5) | Slide 4 | **KHỚP 100%** |
| Dòng tràn sang `2025-01-01` bị loại & dòng còn lại | Loại **`441` dòng** (`63 × 7h`), còn **`8.283.807` dòng** | `quality_report.json:119-120` | TV2 Mục 3.1 | Trang 1 Cleaning Log | Chương 3 (Mục 3.3) | Slide 4 | **KHỚP 100%** |
| Số giờ ngày biên đầu tiên `2010-01-01` | **`17` giờ** (`07:00–23:00` giờ VN); các ngày sau đủ `24` giờ | `quality_report.json:121`, `location_coverage.csv` | TV2 Mục 3.1 & 5.4 | `FIRST_BOUNDARY_HOURS = 17` (`app/config.py:37`) | Chương 3 (Mục 3.3, 3.5) | Slide 4, 10 | **KHỚP 100%** |
| Bất thường độ ẩm `RH > 100%` | **`1.645` giờ (`0,02%`)**, cực đại **`101,6869%`**, clip về `[0, 100]%` | `quality_report.json:96-98, 122` | TV2 Mục 2.2, 3.2 & 5.5 | Trang 1 Cleaning Log | Chương 3 (Mục 3.2, 3.3) | Slide 4 | **KHỚP 100%** |
| Phân bố cường độ mưa giờ & ngưỡng giờ mưa | Ngưỡng **`>= 0,1 mm/h`**; khô `0 mm`: **`39,61%`**; mưa phùn nhiễu `0 < p < 0,1 mm/h`: **`34,05%` (`2.820.441` giờ)**; mưa đo được `>= 0,1 mm/h`: **`26,34%` (`2.182.239` giờ)** | `quality_report.json:101-102`, `src/preprocessing/config.py:19` | TV2 Mục 1 & 2.2 | `PRECIP_HOUR_THRESHOLD_MM = 0.1` | Chương 3 (Mục 3.2, 3.5) | Slide 4, 5 | **KHỚP 100%** |
| Chính sách ngoại lệ (`Outliers`) | **`0` dòng bị xóa theo IQR** (giữ cực trị thực: mưa ngày max `374,60 mm` Quảng Nam `2021-09-12`; gió max `66,44 km/h` Hải Phòng `2012-10-28`; nhiệt `1,10°C..41,35°C`) | `quality_report.json:124-125` | TV2 Mục 2.3 | Trang 1 Cleaning Log | Chương 3 (Mục 3.2) | Slide 4 | **KHỚP 100%** |
| Quy mô bảng chuẩn `weather_daily.parquet` | **`345.177` dòng × `22` cột** (`5.479` ngày × `63` tỉnh), `PASSED` 7 bất biến | `quality_report.json:128-134`, `manifest.json:6-9` (`sha256: 4ce61712...`) | TV2 Đầu trang & Mục 3.4 | `EXPECTED_DAILY_ROWS = 345_177`, `DAILY_CONTRACT_COLUMNS` | Chương 3 (Mục 3.3) | Slide 5 | **KHỚP 100%** |
| Gói đầu vào phân cụm `H02` (`city_climate_profiles`) | **`63` tỉnh × `22` đặc trưng khí hậu** (+ `city_id`, `dataset_version`), tách riêng metadata địa lý | `data/PROCESSED/tv3_clustering/city_climate_profiles.csv`, `manifest.json:12-25` | TV2 Mục 3.5 | `paths.climate_profiles_path` | Chương 3 (Mục 3.3), Chương 4 | Slide 5, 8 | **KHỚP 100%** |
| Gói đầu vào dự đoán `H03` (`daily_prediction_dataset`) | **`345.177` dòng × `35` cột**, ngưỡng ngày mưa **`>= 1,0 mm`** | `src/prediction/config.py:66-102`, `manifest.json:27-30` (`sha256: b916c788...`) | TV2 Mục 3.5, TV4 Mục 2.1 | `TV2_PREDICTION_DATASET_COLUMNS` | Chương 3 (Mục 3.3), Chương 5 | Slide 5, 10 | **KHỚP 100%** |

---

### 2.2. Nhóm B — Thống Kê Khám Phá Dữ Liệu Khí Hậu EDA (`TV2`)

| Chỉ tiêu / Phát hiện EDA | Giá trị chuẩn xác | Nguồn kiểm chứng | Báo cáo tổng (`final_report.md`) | Slide (`slide_deck.md`) | Trạng thái |
|---|---|---|---|---|---|
| Nhiệt độ trung bình toàn quốc & hai cực tỉnh | Toàn quốc **`25,32°C`**; cao nhất Tây Ninh **`28,50°C`** (`28,4970°C`), An Giang `28,02°C`; thấp nhất Lai Châu **`20,20°C`** (`20,1994°C`), Lâm Đồng `20,53°C` | `location_coverage.csv`, `docs/tv2_report_section.md` Mục 4.1 | Chương 3 (Mục 3.4.1) | Slide 6 | **KHỚP 100%** |
| Dải khí áp mực biển `MSLP` hoàn lưu 2 mùa chính | Mùa Đông (`DJF`) phía Bắc **`~1018–1020 hPa`** (giảm về Nam `1010–1012 hPa`); Mùa Hè (`JJA`) áp thấp nóng phía Bắc **`~1001–1005 hPa`** | `docs/tv2_report_section.md` Mục 4.1, `reports/figures/eda/README.md` (`eda01`) | Chương 3 (Mục 3.4.1) | Slide 6 | **KHỚP 100%** |
| Tổng lượng mưa TB năm cao nhất / thấp nhất | Cao nhất: **Thừa Thiên Huế `3.132,9 mm/năm`** (`3.132,85`), Quảng Nam `2.930,4 mm/năm`; Thấp nhất: **Ninh Thuận `1.179,1 mm/năm`** (`1.179,12`), Đắk Lắk `1.254,2 mm/năm` | `location_coverage.csv`, `city_climate_profiles.csv`, `docs/tv2_report_section.md` Mục 4.2 | Chương 3 (Mục 3.4.2) | Slide 6 | **KHỚP 100%** |
| Số ngày mưa (`>= 1 mm`) trung bình năm | Thấp nhất Thanh Hóa **`147,9 ngày/năm`**; cao nhất Hà Giang **`255,6 ngày/năm`**, Cà Mau `253,4 ngày/năm` | `docs/tv2_report_section.md` Mục 4.2 (`eda02`) | Chương 3 (Mục 3.4.2) | Slide 6 | **KHỚP 100%** |
| Lệch pha đỉnh mưa theo vùng khí hậu | Bắc Bộ: **T8** (`362,5–371,3 mm`); Tây Nguyên & ĐNB: **T9** (`298,4–305,5 mm`); ĐBSCL: **T10** (`323,1 mm`); Bắc Trung Bộ: **T10 (`499,2 mm`)**; Duyên hải Nam Trung Bộ: **T11 (`377,2 mm`)** | `docs/tv2_report_section.md` Mục 4.2 (`eda03`) | Chương 3 (Mục 3.4.2) | Slide 7 | **KHỚP 100%** |
| Lệch pha đỉnh nhiệt độ tháng | Tây Nguyên, ĐNB, ĐBSCL: **tháng 4** (`25,3°C–29,3°C`); Bắc Bộ & Trung Bộ: **tháng 6** (`26,8°C–30,6°C`) | `docs/tv2_report_section.md` Mục 4.2 (`eda03`) | Chương 3 (Mục 3.4.2) | Slide 7 | **KHỚP 100%** |
| Phương sai giải thích PCA preview của TV2 (22 biến khí hậu) | **`54,78%`** tổng phương sai (`PC1 = 34,02%`, `PC2 = 20,76%`) — *chỉ nêu là preview EDA của TV2, không thay kết quả TV3* | `docs/tv2_report_section.md` Mục 4.3 (`eda07`) | Chương 3 (Mục 3.4.3), Chương 4 | Slide 8 | **KHỚP 100%** |
| Tỷ lệ ngày mưa toàn tập có nhãn (`2010–2024`) | **`56,62%`** (dao động từ `40,51%` tại Thanh Hóa đến `69,97%` tại Hà Giang) | `docs/tv2_report_section.md` Mục 4.4 (`eda09`) | Chương 3 (Mục 3.4.4) | Slide 7 | **KHỚP 100%** |
| Hệ số tương quan tuyến tính `r` với `rain_tomorrow` | `precipitation_hours` **`+0,5241`**, `relative_humidity_mean` **`+0,4545`**, `tcwv_mean` **`+0,4488`**, `dewpoint_depression` **`-0,4387`**, `cloud_cover_mean` **`+0,4018`**, `precipitation_sum` `+0,3408`, `pressure_msl_mean` `-0,2749` | `docs/tv2_report_section.md` Mục 4.4 (`eda06`) | Chương 3 (Mục 3.4.4) | Slide 7 | **KHỚP 100%** |
| Xu hướng nhiệt độ toàn quốc 15 năm (`2010–2024`) | **`+0,51°C / thập kỷ`** (`2010: 25,41°C` → `2024: 25,93°C`) | `docs/tv2_report_section.md` Mục 4.4 (`eda08`) | Chương 3 (Mục 3.4.4) | Slide 7 | **KHỚP 100%** |
| Số lượng biểu đồ TV2 bàn giao trong `H04` | **`14` hình PNG tĩnh** (`5` hình `dq01..dq05` + `9` hình `eda01..eda09`) + **`1` bản đồ tương tác HTML** (`vietnam_interactive_weather_map.html`) | `reports/figures/data_quality/`, `reports/figures/eda/` | Chương 3, Chương 6 | Slide 4, 6, 7, 15 | **KHỚP 100%** |

---

### 2.3. Nhóm C — Phân Cụm Khí Hậu (`TV3`)

| Chỉ tiêu / Đại lượng | Giá trị chuẩn xác | Nguồn kiểm chứng (`H05`) | Báo cáo tổng (`final_report.md`) | Slide (`slide_deck.md`) | Trạng thái |
|---|---|---|---|---|---|
| Mô hình được chọn (`model_version`) | **K-Means, `k = 5`** (`n_init = 50`, `random_state = 42`), `StandardScaler`, fit trên `60` ô lưới; `kmeans_k5_17feat_v1` | `models/clustering/metrics.json` | Chương 4 (Mục 4.2, 4.3) | Slide 8, 9 | **ĐÃ ĐIỀN — CHỜ TV4 REVIEW** |
| Số đặc trưng đầu vào | **`17`** trong `22` biến; loại `pressure_mean_annual`, `temp_min_mean`, `temp_std_daily`, `wind_speed_mean_annual`, `wind_speed_max_p95` | `metrics.json`, `dropped_features.csv` | Chương 4 (Mục 4.2) | Slide 8 | **ĐÃ ĐIỀN — CHỜ TV4 REVIEW** |
| Ba chỉ số trên `60` ô lưới | **Silhouette `0,3764`**, **Davies–Bouldin `1,0225`**, **Calinski–Harabasz `23,31`** (`0,376394`; `1,022484`; `23,308242`) | `metrics.json`, `model_comparison.csv` | Chương 4 (Mục 4.3) | Slide 9 | **ĐÃ ĐIỀN — CHỜ TV4 REVIEW** |
| Ba chỉ số trên `63` tỉnh *(chỉ tham khảo, không dùng để chọn mô hình)* | Silhouette `0,3875`, Davies–Bouldin `1,0220`, Calinski–Harabasz `24,90` | `metrics.json` (`scores_on_63_locations`) | — | — | **ĐÃ ĐIỀN — CHỜ TV4 REVIEW** |
| Độ ổn định theo seed, lấy mẫu con, thuật toán (ARI) | `1,0000` (thấp nhất qua `30` seed); `0,9294` (trung bình `200` lần lấy `80%`); `0,9143` (so với Ward) | `stability.csv` | Chương 4 (Mục 4.4) | Slide 9 | **ĐÃ ĐIỀN — CHỜ TV4 REVIEW** |
| Độ ổn định theo giai đoạn (ARI so với toàn kỳ) | `2010–2014`: `0,9137`; `2015–2019`: `0,9643`; `2020–2024`: `0,9637` | `period_stability.csv` | Chương 4 (Mục 4.4) | Slide 9 | **ĐÃ ĐIỀN — CHỜ TV4 REVIEW** |
| ARI giữa các cặp giai đoạn | Trung bình `0,8951`, thấp nhất `0,8760` | `period_pairwise_ari.csv` | Chương 4 (Mục 4.4) | — | **ĐÃ ĐIỀN — CHỜ TV4 REVIEW** |
| Số tỉnh mỗi cụm (cụm `0..4`) | `7 / 6 / 19 / 9 / 22` (tổng `63`) | `cluster_profiles.csv`, `cluster_assignments.csv` | Chương 4 (Mục 4.5) | Slide 9 | **ĐÃ ĐIỀN — CHỜ TV4 REVIEW** |
| Nhiệt độ TB theo cụm (`0..4`) | `21,17 / 23,54 / 24,50 / 25,99 / 27,56°C` | `cluster_profiles.csv` | Chương 4 (Mục 4.5) | Slide 9 *(làm tròn 1 chữ số)* | **ĐÃ ĐIỀN — CHỜ TV4 REVIEW** |
| Lượng mưa năm theo cụm (`0..4`) | `2.099 / 1.698 / 1.930 / 2.523 / 1.996 mm` | `cluster_profiles.csv` | Chương 4 (Mục 4.5) | Slide 9 | **ĐÃ ĐIỀN — CHỜ TV4 REVIEW** |
| Mức trùng với 8 vùng hành chính (ARI, `63` tỉnh) | `0,415` | `docs/tv3_report_section.md` Mục 5.3 | Chương 4 (Mục 4.5) | Slide 9 | **ĐÃ ĐIỀN — CHỜ TV4 REVIEW** |
| Phương sai giải thích PCA của TV3 (`17` đặc trưng) | `55,0%` (`PC1 = 30,9%`, `PC2 = 24,1%`) — *khác `54,78%` của TV2 vì TV2 dùng `22` biến* | `docs/tv3_report_section.md` Mục 5.5, `clu02_pca.png` | Chương 4 (Mục 4.5) | — | **ĐÃ ĐIỀN — CHỜ TV4 REVIEW** |

---

### 2.4. Nhóm D — Mô Hình Dự Đoán Mưa Ngày Kế Tiếp & Holdout `Test 2024` (`TV4`)

| Chỉ tiêu / Đại lượng | Giá trị chuẩn xác | Nguồn kiểm chứng (`TV4` / Code) | Dashboard (`app/`) | Báo cáo tổng (`final_report.md`) | Slide (`slide_deck.md`) | Trạng thái |
|---|---|---|---|---|---|---|
| Phiên bản mô hình được chọn (`model_version`) | `tv4_extended__rf__n_120__d_18__leaf_20__cw_none_v1` | `docs/tv4_report_section.md` Đầu trang & Mục 4.2 | Hiển thị từ `bundle["model_version"]` | Chương 5 (Mục 5.3, 5.4) | Slide 11, 12 | **KHỚP 100%** |
| Mã khóa niêm phong (`lock_id`) & Receipt | `lock-tv4-extended__rf__n_120__d_18__leaf_20__cw_none-20261207-v1`; receipt `test_eval_receipt__5801293fb62addc47bd597f9de4f49a3.json` | `docs/tv4_report_section.md` Đầu trang & Mục 5 | Trang 5 Provenance (`locked_selection.json`) | Chương 5 (Mục 5.3, 5.4) | Slide 11 | **KHỚP 100%** |
| Cấu trúc siêu tham số Random Forest được khóa | `n_estimators=120`, `max_depth=18`, `min_samples_leaf=20`, `max_features="sqrt"`, `class_weight=None`, `random_seed=42` (`1.017.752` nút; bundle nén `compress=3` = **`24,992 MiB` / `26.206.189 B`**) | `docs/tv4_report_section.md` Mục 1, 4.2, 7.1 | `rain_model_bundle.joblib` | Chương 5 (Mục 5.3, 5.6) | Slide 11 | **KHỚP 100%** |
| Số đặc trưng đầu vào (`CORE` vs `EXTENDED`) | **`75` biến `EXTENDED`** = `50 CORE` + `25 EXTENDED-only` (`feature_names_sha256 = 3fa41c4b757d8de3...`) | `src/prediction/config.py:182-225`, TV4 Mục 3 | `len(bundle["feature_names"]) == 75` | Chương 5 (Mục 5.2) | Slide 10, 11 | **KHỚP 100%** |
| Độ nhạy dịch mốc giờ `-1h` trên tập `train` | **`2.402 / 276.003` ngày (`0,8703%`)** đổi nhãn `rain_tomorrow`; toàn dự án giữ nguyên `valid_time` snapshot `v1` (khép sổ `23:00` giờ VN) | `docs/tv4_report_section.md` Mục 2.2 | Chú thích `obs_date` khép sổ `23:00` VN | Chương 5 (Mục 5.1) | Slide 10 | **KHỚP 100%** |
| Quy mô lưới thử nghiệm trên `Validation` | **`88` ứng viên** (`16` Logistic Regression + `48` Decision Tree + `24` Random Forest); quét **`91` ngưỡng** (`0,05..0,95`, bước `0,01`) | `docs/tv4_report_section.md` Mục 4.2 & 4.3 | `validation_comparison.csv`, `threshold_sweep_val.csv` | Chương 5 (Mục 5.3) | Slide 11 | **KHỚP 100%** |
| Ngưỡng quyết định được khóa & hiệu năng trên `Validation (n = 45.927)` | **`threshold = 0,46`**; `Val PR-AUC = 0,915923`, `Val ROC-AUC = 0,896196`, `Val Brier = 0,128687`, `Val F1(opt) = 0,844413` (`Val F1@0,50 = 0,842670`), `Val Precision = 0,815648`, `Val Recall = 0,875282`, `Val Accuracy = 0,816143` (`TN=14.569, FP=5.179, FN=3.265, TP=22.914`) | `docs/tv4_report_section.md` Mục 4.2, 4.3 & 5.2 | Trang 4 & Trang 5 | Chương 5 (Mục 5.3, 5.4) | Slide 11, 12 | **KHỚP 100%** |
| Hiệu năng Holdout `Test 2024` (`n = 22.995`, chấm 1 lần) | **`PR-AUC = 0,9201`** (`0,920062`)<br/>**`ROC-AUC = 0,9135`** (`0,913458`)<br/>**`F1 = 0,8488`** (`0,848793`)<br/>**`Precision = 0,8173`** (`0,817345`)<br/>**`Recall = 0,8828`** (`0,882759`)<br/>**`Accuracy = 0,8294`** (`0,829441`)<br/>**`Brier = 0,1186`** (`0,118576`)<br/>**`ECE (10 bins) = 0,0291`** (`0,029141`) | `docs/tv4_report_section.md` Mục 5.1 | Trang 5 (`metrics.json`) | Chương 5 (Mục 5.4) | Slide 12 | **KHỚP 100%** |
| Ma trận nhầm lẫn trên `Test 2024` (`thr = 0,46`) | **`TN = 8.065`**, **`FP = 2.460`**, **`FN = 1.462`**, **`TP = 11.008`** (Tổng lỗi **`3.922 / 22.995 = 17,06%`**; `FP` chiếm `62,72%`, `FN` chiếm `37,28%`) | `docs/tv4_report_section.md` Mục 5.1 & 6.1 | Trang 5 Confusion Matrix | Chương 5 (Mục 5.4, 5.5) | Slide 12, 13 | **KHỚP 100%** |
| Đối sánh trung thực với 3 Baseline trên `Test 2024` | Vượt cả 3 baseline ở 5 chỉ số (`+0,0734 PR-AUC` vs `BL-2 0,8467`; `+0,0801 ROC-AUC` vs `BL-2 0,8334`; `+0,0211 F1` vs `BL-3 0,8277`; `+0,0163 Accuracy` vs `BL-3 0,8132`; `−0,0340 Brier` vs `BL-3 0,1526`). **Lưu ý trung thực:** `Precision` thấp hơn `BL-3 Persistence` (**`0,8173` vs `0,8279`**, `−0,0105`) và `Recall` thấp hơn `BL-1 Majority` (**`0,8828` vs `1,0000`**, `−0,1172`) | `docs/tv4_report_section.md` Mục 5.1 & 11 | Trang 5 Baseline Table | Chương 5 (Mục 5.4) | Slide 12 | **KHỚP 100%** |
| Dải xác suất bất định cận ngưỡng | **`[0,36, 0,56]`**: chiếm **`12,42%`** số ngày (`2.857` mẫu) nhưng chứa **`32,48%` tổng số lỗi** (`1.274 / 3.922`, tỷ lệ sai trong dải `44,59%`) | `docs/tv4_report_section.md` Mục 6.1 & 9.4 | `UNCERTAINTY_BAND = (0.36, 0.56)` (`app/config.py:45`, `app/contracts.py:1073-1077`) | Chương 5 (Mục 5.5), Chương 6 | Slide 13, 14 | **KHỚP 100%** |
| Độ nhạy `60` ô lưới ERA5 trên `Test 2024` | `eff_n = 21.900` (`54,47%` mưa): **`PR-AUC = 0,9210`**, **`ROC-AUC = 0,9136`**, **`F1 = 0,8499`**, **`Brier = 0,1183`**; `max_prob_abs_diff = 0,0` trên cả 3 cặp trùng | `docs/tv4_report_section.md` Mục 5.5 | Trang 5 (`metrics_60_grids.csv`) | Chương 5 (Mục 5.4.5) | Slide 13 | **KHỚP 100%** |
| Phân rã 4 mùa (`target_date`) trên `Test 2024` | `DJF`: `F1=0,7476, PR-AUC=0,8498` (`34,02%` mưa); `MAM`: `F1=0,7794, PR-AUC=0,8429` (`39,01%` mưa); `JJA`: **`F1=0,9015, PR-AUC=0,9491`** (`79,55%` mưa); `SON`: `F1=0,8741, PR-AUC=0,9418` (`64,00%` mưa) | `docs/tv4_report_section.md` Mục 5.3 | Trang 5 (`metrics_by_season.csv`) | Chương 5 (Mục 5.4.3) | Slide 13 | **KHỚP 100%** |
| Phân rã 8 vùng & 63 tỉnh trên `Test 2024` | Vùng cao nhất: **ĐBSCL** (`F1=0,9113, PR-AUC=0,9530, Brier=0,0805`); thấp nhất: **Bắc Trung Bộ** (`F1=0,7797, PR-AUC=0,8664, Brier=0,1593`). Tỉnh cao nhất `F1`: **Sóc Trăng (`0,9339`)**, Cà Mau (`0,9289`), Bạc Liêu (`0,9269`); thấp nhất `F1`: **Thanh Hóa (`0,7352`)**, Nghệ An (`0,7385`, `PR-AUC` thấp nhất `0,8020`); `PR-AUC` cao nhất: **Hà Giang (`0,9685`)** | `docs/tv4_report_section.md` Mục 5.4 & 5.5 | Trang 5 (`metrics_by_region.csv`, `metrics_by_city.csv`) | Chương 5 (Mục 5.4.4, 5.4.5) | Slide 13 | **KHỚP 100%** |
| Động học lỗi theo tháng (`2024`) & đóng góp đặc trưng `Gini` | Tháng `4/2024` mưa `16,77%`, `F1` thấp nhất **`0,5607`**; lỗi tổng cao nhất ở T5 (`21,40%`) & T11 (`22,80%`); `F1` cao nhất ở T7 (`0,9242`) & T9 (`0,9268`). Đóng góp Gini: `50 CORE` = **`76,03%`**, `25 EXTENDED-only` = **`23,97%`** (`7/20` top đầu; dẫn đầu `precipitation_sum = 0,1616`, `rain_today = 0,1107`, `precipitation_hours = 0,0962`) | `docs/tv4_report_section.md` Mục 6.2 & 6.3 | Trang 5 Hình & Phân tích lỗi | Chương 5 (Mục 5.5) | Slide 13 | **KHỚP 100%** |
| Minh họa suy luận ngoại mẫu `2024-12-31 → 2025-01-01` | **`16 / 63` tỉnh dự báo mưa** (`prob_rain ∈ [0,0492, 0,9740]`), **`12/16` tỉnh dọc miền Trung** (cao nhất Phú Yên `0,9740`, Bình Định `0,9599`, Thừa Thiên Huế `0,9241`; thấp nhất Hải Phòng `0,0492`) — *không có nhãn thực tế* | `docs/tv4_report_section.md` Mục 7.3 | Trang 4 Batch Inference + Cảnh báo ngoại mẫu | Chương 5 (Mục 5.6), Chương 6 | Slide 14 | **KHỚP 100%** |
| Bộ hiện vật `H06` & biểu đồ dự đoán mưa | **`12` tệp artifact** trong `../_work_data/models/prediction/` + **`6` hình PNG** trong `reports/figures/prediction/` (và `../_work_data/figures/prediction/`) | `docs/data_artifact_delivery.md` Mục 2, TV4 Mục 6 & 7.1 | `H06_FULL_12_FILES` (`app/contracts.py:71-84`) | Chương 5, Chương 6 | Slide 11–13, 15 | **KHỚP 100%** |

---

## 3. Quy Trình Kiểm Tra Lại Trước Khi Chốt Gói Nộp Cuối `H08`

1. **Gói `H05` & `H07` từ TV3 (đã điền số liệu, chờ TV4 review):**
   - TV5 chạy `python scripts/verify_tv5_handoffs.py` để xác thực `cluster_assignments.csv` (`63` tỉnh), `cluster_profiles.csv` và `metrics.json` (`dataset_version == "era5_hourly_vietnam_63_locations_2010_2024_v1"`).
   - Bổ sung các con số thực nghiệm đã được TV4 review của TV3 (`k`, `Silhouette`, `Davies–Bouldin`, `Calinski–Harabasz`, kích thước từng cụm) vào Mục 2.3 của bảng này trước khi điền vào Chương 4 `docs/final_report.md` và Slide 8–9 `docs/slide_deck.md`.
2. **Gói `H07` từ TV1 (`ĐÃ HOÀN TẤT — 2026-12-27`):**
   - Đã đối chiếu `100%` `15` mã SHA-256 của tệp `era5_hourly_2010..2024.parquet`, `5` tệp `METADATA/*`, `2` tệp `configs/*` và thông tin môi trường chuẩn từ [`docs/tv1_report_section.md`](tv1_report_section.md) và [`reports/handoff_receipts/H01_receipt.md`](../reports/handoff_receipts/H01_receipt.md) vào Chương 2 [`docs/final_report.md`](final_report.md) và Slide 3 [`docs/slide_deck.md`](slide_deck.md).
3. **Ký xác nhận chéo (`Sign-off`):**
   - Từng thành viên `TV1–TV4` đối chiếu lại cột số liệu thuộc phạm vi sở hữu của mình trên bảng này và ký xác nhận vào Phụ lục B của `docs/final_report.md` trước khi đóng gói `H08`.
