# Báo Cáo Chuyên Môn Thành Viên 5 (TV5): Thiết Kế Dashboard Tích Hợp, Bảo Vệ Hợp Đồng Dữ Liệu Và Truyền Thông Rủi Ro Khí Tượng

> **Phạm vi tài liệu:** Nội dung chuyên môn của **TV5** (theo Mục 10.1–10.6 của `task.md` và quy trình bàn giao tại `docs/data_artifact_delivery.md`), phục vụ tích hợp vào Báo cáo tổng kết toàn dự án (`docs/final_report.md`), bộ Slide bảo vệ (`docs/slide_deck.md`) và kịch bản Demo/đóng gói `H08` (`docs/demo_runbook_and_h08_checklist.md`).
> - **Phiên bản dữ liệu chuẩn (`dataset_version`):** `era5_hourly_vietnam_63_locations_2010_2024_v1` (`63` tỉnh/thành phố, tương ứng `60` ô lưới ERA5 `0,25° × 0,25°`, giai đoạn `2010-01-01 .. 2024-12-31`, múi giờ `Asia/Ho_Chi_Minh`).
> - **Phạm vi mã nguồn & tài liệu sở hữu của TV5:** `app/streamlit_app.py`, `app/config.py`, `app/contracts.py`, `app/ui_components.py`, `app/mock_fixtures.py`, công cụ kiểm nhận `scripts/verify_tv5_handoffs.py`, kiểm thử tích hợp giao diện và bộ 5 tài liệu tổng hợp tại `docs/`.
> - **Nguyên tắc cốt lõi:** Chỉ đọc (`read-only`) dữ liệu đã xử lý và hiện vật mô hình đã niêm phong; vận hành **100% offline** sau khi nhận gói; **tuyệt đối không tự tải lại dữ liệu, không tự fit lại phân cụm, không huấn luyện lại mô hình mưa và không tái chấm tập Holdout `Test 2024`**.

---

## 1. Đặt Vấn Đề, Mục Tiêu Nghiên Cứu Tổng Thể Và Cấu Trúc Tích Hợp 5 Thành Viên

### 1.1. Bối cảnh và bài toán nghiên cứu
Việt Nam trải dài trên hơn `15` vĩ độ Bắc với địa hình chia cắt mạnh và chịu sự chi phối đan xen của hai hệ thống gió mùa Đông Bắc – Tây Nam cùng dải hội tụ nhiệt đới và bão Biển Đông. Sự tương tác giữa hoàn lưu quy mô lớn và địa hình (như dãy Hoàng Liên Sơn, dãy Trường Sơn hay cao nguyên Tây Nguyên) tạo ra sự phân hóa khí hậu sâu sắc theo không gian và độ lệch pha mùa mưa rõ rệt giữa các miền. Trong bối cảnh khai phá dữ liệu khí tượng (*Meteorological Data Mining*), hai câu hỏi khoa học trung tâm được đặt ra là:
1. **Bài toán học không giám sát (Unsupervised Learning — Phân cụm vùng khí hậu):** Khi loại bỏ hoàn toàn nhãn vùng hành chính/địa lý và tọa độ không gian, liệu các đặc trưng khí hậu dài hạn (`2010–2024`) có tự động phân tách `63` tỉnh/thành Việt Nam thành các cụm khí hậu tự nhiên có ý nghĩa vật lý và ổn định hay không?
2. **Bài toán học có giám sát theo chuỗi thời gian (Supervised Temporal Learning — Dự đoán mưa ngày kế tiếp):** Với dữ liệu tái phân tích cấp ngày khép sổ tại `23:00` giờ địa phương ngày `t`, các mô hình học máy có thể dự đoán khả năng có mưa đo được ngày kế tiếp (`rain_tomorrow`, ngưỡng `>= 1,0 mm` tại ngày `t + 1`) vượt qua các đường cơ sở khí hậu và tính bền vững chuỗi mưa (*Markov persistence*) một cách trung thực, không rò rỉ dữ liệu tương lai hay không?

### 1.2. Mục tiêu của khâu tích hợp hệ thống (TV5)
Trong một dự án Data Mining gồm 5 thành viên làm việc song song trên chuỗi dữ liệu lớn (`8.284.248` bản ghi giờ đầu vào, `345.177` bản ghi ngày chuẩn hóa và các mô hình lưu trữ ngoài kho mã nguồn), rủi ro lớn nhất ở khâu cuối không chỉ nằm ở thuật toán mà còn ở **đứt gãy hợp đồng dữ liệu (data contract drift)**, **lệch phiên bản giữa ứng dụng – báo cáo – slide**, và **hiểu sai ý nghĩa xác suất hoặc phạm vi hiệu lực của mô hình trên giao diện người dùng**. Vai trò của **TV5** được thiết kế để giải quyết triệt để ba bài toán kỹ thuật đó:

- **Thống nhất một nguồn sự thật duy nhất (Single Source of Truth):** Mọi con số, biểu đồ và kết quả suy luận trên Dashboard Streamlit, Báo cáo tổng kết và Slide thuyết trình đều đọc trực tiếp từ cùng một phiên bản dữ liệu `era5_hourly_vietnam_63_locations_2010_2024_v1` và cùng các gói bàn giao đã kiểm nhận (`H04`, `H05`, `H06`, `H07`).
- **Tôn trọng ranh giới sở hữu chuyên môn giữa 5 thành viên (`TV1`–`TV5`):**

| Thành viên | Vai trò chuyên môn cốt lõi | Gói giao cho TV5 | Trách nhiệm của TV5 khi tích hợp |
|---|---|---|---|
| **TV1** | Nguồn dữ liệu, giấy phép, danh mục `63` địa điểm / `60` ô lưới, GeoJSON chủ quyền, quản lý phiên bản & điều phối tích hợp | Metadata nền (`configs/`), `H07` (Chương 2), đồng đóng gói `H08` | Kiểm tra khóa `63 city_id` và GeoJSON; biên tập phần nguồn/kiến trúc đúng attribution Copernicus ERA5 / DestinE & Open-Meteo Elevation; phối hợp đóng gói `H08`. |
| **TV2** | Kiểm định chất lượng hourly (`15` tệp), làm sạch, tổng hợp ngày (`22` cột) & phân tích khám phá EDA | **`H04`** (`weather_daily.parquet`, `quality_report.json`, `location_coverage.csv`, `14` hình PNG + `1` bản đồ HTML) & **`H07`** | Kiểm chứng `7` bất biến Data Contract trên `345.177 × 22`; hiển thị bộ lọc tỉnh/thời gian đúng đơn vị chuẩn; tích hợp nguyên vẹn số liệu vào Chương 3. |
| **TV3** | Lựa chọn đặc trưng khí hậu, chuẩn hóa, phân cụm không giám sát, kiểm định độ ổn định & diễn giải vùng khí hậu | **`H05`** (`cluster_assignments.csv`, `cluster_profiles.csv`, `metrics.json`, hình cụm) & **`H07`** | Chỉ đọc và join đúng `63 city_id`; kiểm tra `3` chỉ số (`Silhouette`, `Davies–Bouldin`, `Calinski–Harabasz`) và tính nhất quán `3` cặp trùng lưới; **tuyệt đối không fit lại clustering** hay bịa số cụm khi chờ `H05`. |
| **TV4** | Kỹ nghệ đặc trưng trễ/trượt chống rò rỉ (`75` biến `EXTENDED`), chia tập thời gian, chọn mô hình/ngưỡng trên Validation & niêm phong Holdout `Test 2024` | **`H06`** (bộ `12` tệp tại `../_work_data/models/prediction/`, `6` hình PNG, API suy luận) & **`H07`** | Nạp model qua `load_model_bundle`, đối chiếu `verify_bundle_matches_metrics`, cắt đúng cửa sổ `8` ngày gọi `build_single_city_inference_row` + `predict_rain`; **không chạm vào receipt/lock gốc, không tái chấm Holdout**. |
| **TV5** | Kiến trúc Dashboard 5 trang, bảo vệ hợp đồng offline, đối chiếu số liệu toàn dự án, biên tập báo cáo tổng, thiết kế slide & dẫn dắt demo | Sản phẩm tích hợp **`H08`** (cùng TV1) để cả nhóm nghiệm thu | Bảo đảm giao diện tải nhanh (`< 3 giây` sau cache đầu), minh bạch hóa trạng thái `READY` / `BLOCKED` / `[MOCK]`, truyền thông trung thực mọi giới hạn và đối soát số liệu `100%` khớp nguồn. |

---

## 2. Thiết Kế Kiến Trúc Dashboard Streamlit 5 Trang (`app/`)

Hệ thống giao diện được tổ chức theo kiến trúc phân tách rõ **tầng cấu hình & định vị đường dẫn**, **tầng kiểm định hợp đồng & suy luận chỉ đọc**, **tầng thành phần hiển thị tái sử dụng**, **tầng dữ liệu giả lập kiểm thử khung** và **tầng điều phối trang Streamlit**:

```mermaid
flowchart TD
    CFG["app/config.py<br/>Hằng số chuẩn, đơn vị đo, DashboardPaths<br/>CLI / Env / Sidebar & File Fingerprints"]
    CTR["app/contracts.py<br/>Kiểm định H04, H05, H06 chỉ đọc<br/>Wrapper API TV4 (8 ngày lịch sử -> predict_rain)"]
    MCK["app/mock_fixtures.py<br/>Sinh dữ liệu mẫu [MOCK] đúng schema<br/>Chỉ bật khi người dùng gạt công tắc tường minh"]
    UIC["app/ui_components.py<br/>Thẻ trạng thái hợp đồng, cảnh báo khí tượng,<br/>biểu đồ/bản đồ chủ quyền & bảng chuẩn đơn vị"]
    APP["app/streamlit_app.py<br/>Ứng dụng chính điều hướng 5 trang<br/>Quản lý st.cache_data / st.cache_resource theo fingerprint"]

    H04[("Gói H04 (TV2)<br/>weather_daily.parquet<br/>quality_report.json + 14 PNG + HTML")]
    H05[("Gói H05 (TV3)<br/>cluster_assignments.csv<br/>cluster_profiles.csv + metrics.json")]
    H06[("Gói H06 (TV4)<br/>rain_model_bundle.joblib<br/>metrics.json + breakdowns + 6 PNG")]
    META[("Metadata (TV1)<br/>configs/locations.csv (63 tỉnh)<br/>vietnam_provinces.geojson")]

    META --> CTR
    H04 --> CTR
    H05 --> CTR
    H06 --> CTR
    CFG --> CTR
    CFG --> MCK
    CTR --> APP
    MCK -. "Chỉ khi bật chế độ [MOCK]" .-> APP
    UIC --> APP
```

### 2.1. Phân rã trách nhiệm 5 mô-đun trong `app/`
1. **`app/config.py` — Cấu hình chuẩn, từ điển đơn vị & khóa vân tay tệp (`Cache Fingerprints`):**
   - Tái sử dụng trực tiếp các hằng số gốc từ `src.preprocessing.config` và `src.prediction.config` (`EXPECTED_DATASET_VERSION = "era5_hourly_vietnam_63_locations_2010_2024_v1"`, `EXPECTED_CITY_COUNT = 63`, `EXPECTED_GRID_COUNT = 60`, `EXPECTED_DAYS_PER_CITY = 5.479`, `EXPECTED_DAILY_ROWS = 345.177`, `DAILY_CONTRACT_COLUMNS` 22 cột, `PRECIP_HOUR_THRESHOLD_MM = 0,1`, `RAIN_DAY_THRESHOLD_MM = 1,0`) để loại bỏ nguy cơ khai báo lệch hằng số giữa pipeline và giao diện.
   - Chuẩn hóa từ điển nhãn hiển thị và đơn vị vật lý (`UNIT_SPECS` cho 11 biến ngày/địa hình và `CLIMATE_PROFILE_LABELS` cho 17 chỉ số khí hậu dài hạn), ánh xạ 4 mùa khí tượng (`DJF`, `MAM`, `JJA`, `SON`), tọa độ 3 cặp tỉnh trùng ô lưới (`DUPLICATE_GRID_MAP`), mốc ngoại mẫu `2024-12-31 → 2025-01-01` và dải bất định xác suất `UNCERTAINTY_BAND = (0.36, 0.56)`.
   - Định nghĩa lớp bất biến `@dataclass(frozen=True) DashboardPaths` cùng hai hàm băm trạng thái tệp `file_fingerprint(path)` và `dir_fingerprint(directory, filenames)`.
2. **`app/contracts.py` — Bộ gác cổng hợp đồng dữ liệu (`H04–H06`) & suy luận offline:**
   - Cung cấp các cấu trúc kết quả tường minh (`ContractCheckResult`, `H04Package`, `H05Package`, `H06Package`, `SingleCityInferenceResult`) với 4 trạng thái chuẩn: `READY`, `PARTIAL`, `BLOCKED`, `MOCK`.
   - Đóng gói trọn vẹn logic kiểm tra schema, phiên bản, khóa `63 city_id`, các bất biến vật lý và lời gọi API chính thức của TV4 (`load_model_bundle`, `verify_bundle_matches_metrics`, `build_single_city_inference_row`, `predict_rain`) mà không chứa bất kỳ lệnh huấn luyện hay chấm điểm Holdout nào.
3. **`app/ui_components.py` — Thành phần giao diện & truyền thông rủi ro thống nhất:**
   - Cung cấp các thành phần hiển thị chuẩn hóa dùng chung xuyên suốt 5 trang: thanh trạng thái kiểm nhận từng gói bàn giao (`READY` / `BLOCKED` kèm tên chủ gói chịu trách nhiệm), biểu ngữ cảnh báo đỏ/vàng khi bật chế độ `[MOCK]`, hộp cảnh báo khí tượng (dải bất định `[0,36, 0,56]`, suy luận ngoại mẫu `2024-12-31 → 2025-01-01`, chú thích cặp tỉnh trùng lưới ERA5), bản đồ Việt Nam đảm bảo hiển thị đầy đủ chủ quyền hai quần đảo Hoàng Sa và Trường Sa, và bảng dữ liệu gắn kèm đơn vị đo.
4. **`app/mock_fixtures.py` — Bộ sinh dữ liệu khung kiểm thử (`UI Skeleton Mock`):**
   - Sinh dữ liệu tổng hợp tất định (`seed = 42`) tuân thủ đúng schema 22 cột của `weather_daily`, 35 cột của `daily_prediction_dataset` (tôn trọng cả 3 cặp tỉnh cùng tọa độ lưới ERA5), gói phân cụm mẫu và bundle cây quyết định nhẹ (`max_depth=3`) đi qua đúng API `verify_bundle_matches_metrics` của TV4.
   - Mọi phiên bản mô hình giả lập đều đóng dấu `MOCK_DEMO_ONLY__..._DO_NOT_REPORT` để không thể nhầm lẫn với artifact thực nghiệm.
5. **`app/streamlit_app.py` — Ứng dụng điều phối luồng 5 trang nghiệp vụ:**
   - Quản lý cấu hình đường dẫn từ CLI/biến môi trường/Sidebar, gắn khóa cache theo fingerprint tệp và tổ chức 5 trang theo đúng đặc tả tại Mục 10.4 của `task.md`:

| Trang Dashboard | Gói tiêu thụ | Nội dung & Chức năng chính | Chế độ an toàn khi thiếu gói |
|---|---|---|---|
| **Trang 1: Tổng quan & Kiểm định chất lượng** | Metadata TV1 + `H04` (TV2) | Bảng tổng hợp trạng thái hợp đồng `H04–H06`; KPI toàn bộ snapshot (`63` tỉnh / `60` ô lưới, `15` năm `2010–2024`, `8.284.248` dòng giờ → `345.177` dòng ngày); tóm tắt `quality_report.json` (`0` trùng khóa, clip `1.645` giờ `RH > 100%`, lọc `34,05%` giờ mưa phùn `< 0,1 mm/h`, `0` ngoại lệ bị xóa) và bộ 5 biểu đồ kiểm định `dq01..dq05`. | Vẫn hiển thị `quality_report.json`, `location_coverage.csv` và 5 hình `dq01..dq05` có sẵn trong repo; báo `BLOCKED (H04 — TV2)` rõ ràng cho phần bảng chuỗi ngày nếu thiếu `weather_daily.parquet`. |
| **Trang 2: Khám phá dữ liệu khí tượng (EDA)** | `H04` (TV2) | Bộ lọc đa chiều theo `region` (8 vùng), `city_id` (63 tỉnh, ghi chú rõ tỉnh trùng lưới), khoảng ngày/mùa/tháng; chuỗi thời gian và phân phối nhiệt độ (`°C`), lượng mưa (`mm`), giờ mưa (`giờ`), độ ẩm (`%`), gió cực đại (`km/h`), áp suất (`hPa`), mây (`%`); thư viện 9 hình `eda01..eda09` và bản đồ HTML tương tác. | Nếu thiếu `weather_daily.parquet`, khóa khung lọc chuỗi ngày với thẻ `BLOCKED (TV2)` nhưng giữ nguyên truy cập hồ sơ khí hậu tỉnh và 9 biểu đồ `eda01..eda09`. |
| **Trang 3: Phân cụm vùng khí hậu Việt Nam** | `H05` (TV3) + Metadata TV1 | Bản đồ phân cụm 63 tỉnh (join `one_to_one` theo `city_id` với `locations.csv` và `vietnam_provinces.geojson`), bảng `cluster_profiles.csv`, 3 chỉ số `Silhouette`, `Davies–Bouldin`, `Calinski–Harabasz` từ `metrics.json`, kiểm tra nhất quán 3 cặp tỉnh trùng lưới và biểu đồ PCA/hồ sơ cụm của TV3. | Khi chưa nhận `H05`, hiển thị trạng thái **`BLOCKED (H05 — Chủ gói: TV3)`** kèm danh sách 3 tệp bắt buộc; chỉ trưng bày `eda07` như *preview EDA của TV2*, tuyệt đối không tự chạy K-Means/Agglomerative trên app. |
| **Trang 4: Dự đoán mưa ngày kế tiếp (`t + 1`)** | `H06` (TV4) + `H03` (`35` cột ngày) | Hai chế độ suy luận chỉ đọc: (1) Suy luận 1 tỉnh từ cửa sổ đúng `8` ngày lịch sử `[obs_date - 7 .. obs_date]` qua `build_single_city_inference_row` + `predict_rain`; (2) Suy luận loạt 63 tỉnh trên tệp đặc trưng tính sẵn `inference_2024_12_31_features.parquet` (`2024-12-31 → 2025-01-01`). Hiển thị `obs_date`, `target_date`, `prob_rain`, ngưỡng khóa `0,46`, bảng 8 ngày đầu vào và 3 lớp cảnh báo rủi ro. | Khi thiếu `rain_model_bundle.joblib` hoặc tệp lịch sử 35 cột, chặn nút suy luận bằng thẻ **`BLOCKED (H06 — TV4 / H03 — TV2)`**, không tự tạo mô hình thay thế. |
| **Trang 5: Hiệu năng Holdout & Giới hạn mô hình** | `H06` (TV4) | Đối sánh trung thực `Final RF (EXTENDED, 75 biến, thr=0,46)` với 3 Baseline trên `Test 2024` (`n = 22.995`), ma trận nhầm lẫn, phân rã theo 4 mùa (`target_date`), 8 vùng khí hậu, xếp hạng 63 tỉnh, đối chiếu độ nhạy `60` ô lưới ERA5, phân tích dải bất định `[0,36, 0,56]`, bộ 6 hình `reports/figures/prediction/*.png` và 6 giới hạn học thuật. | Nếu chưa có thư mục `../_work_data/models/prediction/`, báo `BLOCKED (H06 — TV4)` cho các bảng tương tác CSV/JSON và hiển thị rõ 6 biểu đồ báo cáo tĩnh đã kiểm chứng nếu có trong repo. |

---

## 3. Cơ Chế Bảo Vệ Hợp Đồng Dữ Liệu (`Contract Guardrails`)

Thực thi nghiêm ngặt Mục 5, Mục 10.4 và Mục 14 của `task.md`, tầng `app/contracts.py` và `app/config.py` áp đặt 6 chốt chặn kỹ thuật tự động:

### 3.1. Vận hành chỉ đọc 100% offline — Không huấn luyện, không chấm lại Holdout
- Ứng dụng không import bất kỳ hàm huấn luyện hay đánh giá Holdout nào từ `src.prediction.train` hay `src.prediction.evaluate` và không tạo kết nối mạng tải dữ liệu thời tiết từ API bên ngoài.
- Với bài toán dự đoán mưa (TV4), ứng dụng phân biệt rạch ròi giữa **nạp mô hình để suy luận (`load_model_bundle` + `predict_rain`)** và **khôi phục biên nhận Holdout (`recover-completed`)**. Việc kiểm nhận biên nhận gốc thuộc trách nhiệm của TV4 và TV1 tại máy niêm phong; Dashboard của TV5 tuyệt đối không can thiệp, không sửa đường dẫn `published_output_dir` hay mã băm trong `locked_selection.json` và registry receipt.

### 3.2. Kiểm định chặt phiên bản, schema, khóa `63 city_id` và bất biến vật lý
Mỗi gói bàn giao đều phải vượt qua hàm kiểm định chuyên biệt trước khi dữ liệu được phép truyền lên tầng hiển thị:
- **Danh mục gốc (`load_locations_catalog`):** Đòi hỏi đủ `8` cột bắt buộc, `0` giá trị Null, `0` khóa `city_id` trùng và đúng `63` tỉnh/thành chuẩn; tự động gắn cờ `shares_era5_grid`, `shared_grid_partner` và `shared_grid_coord`.
- **Gói `H04` (`validate_and_load_h04`):** Kiểm tra chính xác thứ tự `22` cột `DAILY_CONTRACT_COLUMNS`, đúng `345.177` dòng (`5.479 × 63`), đồng nhất `dataset_version == "era5_hourly_vietnam_63_locations_2010_2024_v1"`, khớp tập `63 city_id`, `0` trùng `(city_id, date)`, `0` Null và toàn bộ bất biến vật lý (`T_min <= T_mean <= T_max`; mưa/giờ mưa/gió `>= 0`; độ ẩm và mây trong `[0, 100]%`; hướng gió trong `[0, 360)`).
- **Gói `H05` (`validate_and_load_h05`):** Kiểm tra sự tồn tại của đủ 3 tệp `cluster_assignments.csv`, `cluster_profiles.csv`, `metrics.json`; xác thực 5 cột bắt buộc Mục 5.3, đúng `63 city_id` không trùng, khớp `dataset_version`, duy nhất 1 `model_version` xuyên suốt giữa `cluster_assignments.csv` và `metrics.json`, đủ 3 chỉ số hữu hạn (`Silhouette`, `Davies–Bouldin`, `Calinski–Harabasz`), chấp nhận `distance_to_centroid = NA` nếu thuật toán không có tâm cụm, đồng thời tự động phát cảnh báo nếu bất kỳ cặp tỉnh trùng ô lưới ERA5 nào bị gán vào hai cụm khác nhau (dấu hiệu rò rỉ biến hành chính/địa lý).
- **Gói `H06` (`validate_and_load_h06`):** Kiểm tra các tệp niêm phong bắt buộc, gọi trực tiếp `load_model_bundle(..., expected_dataset_version=...)` và `verify_bundle_matches_metrics(bundle, metrics_obj)` của TV4, đồng thời đối soát mọi bảng phân rã (`metrics_by_city.csv`, `metrics_by_season.csv`, `metrics_by_region.csv`, `metrics_60_grids.csv`) để ngăn chặn tuyệt đối việc trộn lẫn chỉ số từ hai `model_version` hoặc `dataset_version` khác nhau.
- **Luồng cắt cửa sổ 8 ngày suy luận (`run_single_city_offline_inference`):** Lọc đúng 1 `city_id` trong khoảng `[obs_date - 7 ngày .. obs_date]`, **tước bỏ hoàn toàn các cột nhãn/chia tập (`rain_tomorrow`, `rain_tomorrow_precip_mm`, `split`)** trước khi gọi `build_single_city_inference_row(..., require_full_24h=True)` và `predict_rain(..., reject_forbidden_cols=True, allow_extra_cols=False)`.

### 3.3. Cơ chế làm mới bộ nhớ đệm theo vân tay tệp (`File-Fingerprint Cache Invalidation`)
Trong Streamlit, nếu chỉ truyền đường dẫn chuỗi (`str` hoặc `Path`) vào hàm gắn `@st.cache_data` hoặc `@st.cache_resource`, ứng dụng sẽ tiếp tục trả về dữ liệu cũ trong RAM ngay cả khi thành viên khác vừa chép đè gói bàn giao phiên bản mới vào đúng đường dẫn đó. Để khắc phục triệt để theo yêu cầu Mục 10.4 (`cache phải làm mới theo phiên bản/tệp`), `app/config.py` định nghĩa:
- `file_fingerprint(path) -> (resolved_path, mtime_ns, size_bytes)`
- `dir_fingerprint(directory, filenames) -> tuple[(resolved_path, mtime_ns, size_bytes), ...]`

Mọi hàm nạp dữ liệu và model trong Dashboard đều nhận khóa vân tay này làm tham số băm của bộ nhớ đệm: ngay khi bất kỳ tệp Parquet, CSV, JSON hay `.joblib` nào thay đổi thời gian sửa đổi (`mtime_ns`) hoặc kích thước (`size_bytes`), cache tự động vô hiệu hóa và tái kiểm định hợp đồng ngay ở lượt truy cập kế tiếp; ngược lại, khi tệp không đổi, thời gian chuyển trang giữ ở mức dưới `3 giây` (thực tế chỉ vài chục mili-giây sau lần nạp đầu).

### 3.4. Chẩn đoán `BLOCKED` đúng chủ gói — Không âm thầm fallback
Khi thiếu tệp hoặc sai hợp đồng, ứng dụng **không văng ngoại lệ thô (`Traceback`) làm sập toàn bộ Dashboard** nhưng cũng **tuyệt đối không âm thầm dùng dữ liệu cũ hay tự tính thay model**:
- Chỉ những thành phần giao diện phụ thuộc trực tiếp vào gói lỗi mới chuyển sang trạng thái `BLOCKED`, đúng nguyên tắc cô lập lỗi tại Mục 13 của `task.md`.
- Thông báo `BLOCKED` luôn chỉ đích danh mã bàn giao, chủ sở hữu chịu trách nhiệm xử lý (`TV1`, `TV2`, `TV3` hoặc `TV4` theo Mục 14 `task.md`), đường dẫn tệp đã kiểm tra và danh sách sai phạm cụ thể.

### 3.5. Tách biệt tuyệt đối chế độ khung kiểm thử `[MOCK]`
- Dữ liệu mẫu trong `app/mock_fixtures.py` **không bao giờ tự động kích hoạt** khi thiếu gói bàn giao thật.
- Chế độ `[MOCK]` chỉ được bật khi người kiểm thử chủ động kích hoạt công tắc kiểm thử khung giao diện trên Sidebar (hoặc trong unit test). Khi bật, toàn bộ các trang hiển thị cố định biểu ngữ `MOCK_BANNER_TEXT`: *"[CHẾ ĐỘ KHUNG KIỂM THỬ — DỮ LIỆU MẪU MÔ PHỎNG SCHEMA (MOCK)] ... TUYỆT ĐỐI KHÔNG PHẢI kết quả thực nghiệm và KHÔNG dùng để báo cáo hay nghiệm thu"*, kèm hậu tố `DO_NOT_REPORT` trong `model_version`.

### 3.6. Cấu hình đường dẫn ngoài kho mã nguồn mà không chạm vào tệp niêm phong
Do các tệp Parquet lớn và bộ model niêm phong của TV4 mặc định đặt ngoài repo (`../_work_data/models/prediction/`) hoặc ở thư mục riêng trên máy người nhận, `DashboardPaths.from_env_and_args` hỗ trợ ánh xạ đường dẫn linh hoạt theo thứ tự ưu tiên **Cờ dòng lệnh CLI → Biến môi trường → Khung cấu hình Sidebar → Giá trị mặc định**:

| Thành phần đường dẫn | Cờ CLI (`streamlit run app/streamlit_app.py -- ...`) | Biến môi trường tương ứng | Giá trị mặc định |
|---|---|---|---|
| Danh mục 63 địa điểm | `--locations-path` | `TV5_LOCATIONS_PATH` | `<repo>/configs/locations.csv` |
| Bản đồ ranh giới GeoJSON | `--geojson-path` | `TV5_GEOJSON_PATH` | `<repo>/configs/geojson/vietnam_provinces.geojson` |
| Metadata/báo cáo có sẵn trong repo | `--repo-meta-dir` | `TV5_REPO_META_DIR` | `<repo>/data/PROCESSED` |
| Đầu ra `H04` của TV2 | `--processed-dir` | `TV5_PROCESSED_DIR` | `<repo>/data/processed` |
| Đầu ra `H05` của TV3 | `--clustering-dir` | `TV5_CLUSTERING_DIR` | `<repo>/models/clustering` |
| Đầu ra `H06` đã niêm phong của TV4 | `--prediction-dir` | `TV5_PREDICTION_DIR` | `<repo>/../_work_data/models/prediction` |
| Tệp lịch sử 35 cột cắt cửa sổ 8 ngày | `--prediction-dataset-path` | `TV5_PREDICTION_DATASET_PATH` | `<processed-dir>/tv4_prediction/daily_prediction_dataset.parquet` |
| Thư mục hình phân cụm TV3 | `--figures-clustering-dir` | `TV5_FIGURES_CLUSTERING_DIR` | `<repo>/reports/figures/clustering` |
| Thư mục hình dự đoán mưa TV4 | `--figures-prediction-dir` | `TV5_FIGURES_PREDICTION_DIR` | `<repo>/reports/figures/prediction` *(tự quét bổ sung `../_work_data/figures/prediction`)* |

Ngoài giao diện trực quan, công cụ dòng lệnh `scripts/verify_tv5_handoffs.py` cho phép kiểm nhận hàng loạt các gói `H04–H06` bằng cùng bộ validator `app/contracts.py`, tính mã băm SHA-256 cho từng tệp và xuất biên bản kiểm nhận nháp (theo mẫu Mục 6 `docs/data_artifact_delivery.md`) mà không sửa đổi bất kỳ tệp gốc nào.

---

## 4. Thiết Kế Truyền Thông Rủi Ro Và Trực Quan Hóa Khí Tượng Trên Giao Diện

Để đảm bảo tính chuẩn mực khoa học và trách nhiệm truyền thông dữ liệu, giao diện Dashboard tích hợp 5 quy tắc hiển thị chuyên biệt:

1. **Bảo đảm chủ quyền lãnh thổ trên mọi bản đồ địa lý:**
   - Toàn bộ bản đồ tỉnh/thành trên Dashboard (cũng như bộ hình `eda01`, `eda02` và `vietnam_interactive_weather_map.html`) sử dụng tệp ranh giới cục bộ `configs/geojson/vietnam_provinces.geojson`, thể hiện đầy đủ `63` tỉnh/thành phố cùng **Quần đảo Hoàng Sa (TP. Đà Nẵng)** và **Quần đảo Trường Sa (tỉnh Khánh Hòa)** mà không phụ thuộc lớp bản đồ nền trực tuyến khi chạy offline.
2. **Phân biệt tường minh ngày quan sát (`obs_date`) và ngày mục tiêu dự báo (`target_date`):**
   - Theo quy ước `valid_time` của snapshot ERA5 `v1`, lượng mưa và bức xạ tích lũy kết thúc tại `valid_time`, nghĩa là bản ghi ngày `obs_date = t` tổng hợp khung `23:00(t - 1) → 23:00(t)` và **khép sổ lúc `23:00` giờ Việt Nam ngày `t`**.
   - Trên Trang 4 (Dự đoán mưa), giao diện luôn hiển thị song hành hai mốc ngày rõ ràng: *"Ngày quan sát khép sổ 23:00 VN (`obs_date = t`)"* → *"Ngày mục tiêu dự báo mưa >= 1,0 mm (`target_date = t + 1`)"*, giúp người xem không bao giờ nhầm lẫn giữa mưa đã xảy ra trong ngày `t` (`rain_today`) với dự báo cho ngày `t + 1` (`pred_rain`).
3. **Cảnh báo bắt buộc cho suy luận ngoại mẫu (`2024-12-31 → 2025-01-01`):**
   - Khi người dùng chọn `obs_date = 2024-12-31` (hoặc xem bảng tổng hợp `inference_2024_12_31_features.parquet`, nơi mô hình dự báo `16/63` tỉnh có mưa với `12/16` tỉnh dọc miền Trung), hàm `run_single_city_offline_inference` tự động bật cờ `is_out_of_sample = True` và gắn hộp cảnh báo: ngày `2025-01-01` nằm ngoài phạm vi snapshot `2010–2024`, chưa có nhãn thực tế (`<NA>`), nên kết quả **chỉ dùng để minh họa cơ chế vận hành suy luận**, tuyệt đối không dùng để tuyên bố độ chính xác.
4. **Truyền thông xác suất liên tục & cảnh báo dải bất định cận ngưỡng `[0,36, 0,56]`:**
   - Phân tích lỗi của TV4 trên `Test 2024` chứng minh dải xác suất `[0,36, 0,56]` quanh ngưỡng quyết định `threshold = 0,46` chỉ chiếm `12,42%` tổng số mẫu (`2.857 / 22.995` ngày) nhưng chứa tới **`32,48%` tổng số lỗi** (`1.274 / 3.922` lỗi, tỷ lệ sai trong dải lên tới `44,59%`).
   - Thay vì chỉ hiển thị nhãn nhị phân `Mưa / Không mưa`, Dashboard hiển thị trực tiếp thanh xác suất `prob_rain` (`0%–100%`) đối chiếu với vạch ngưỡng `46,0%` và kích hoạt cảnh báo vàng ngay khi `0,36 <= prob_rain <= 0,56` để người dùng nhận diện vùng độ tin cậy thấp (đặc biệt trong các tháng chuyển mùa như tháng `4`, `5` và `11`).
5. **Chú thích minh bạch `63` tỉnh/thành trên `60` ô lưới ERA5 (`0,25° × 0,25°`):**
   - Khi người dùng tra cứu hoặc chạy suy luận tại bất kỳ tỉnh nào thuộc 3 cặp dùng chung tâm lưới ERA5 — **Bình Dương & Đồng Nai (`11,00°N, 106,75°E`)**, **Nam Định & Thái Bình (`20,50°N, 106,25°E`)**, **Phú Thọ & Vĩnh Phúc (`21,25°N, 105,50°E`)** — giao diện tự động hiển thị thẻ lưu ý rằng hai tỉnh chia sẻ cùng chuỗi tái phân tích khí tượng đầu vào (`max_prob_abs_diff = 0,0`), đồng thời cung cấp bảng đối chiếu độ nhạy `60` ô lưới trên Trang 5 (`PR-AUC = 0,9210`, `F1 = 0,8499`).

---

## 5. Bảng Tự Đối Chiếu Tiêu Chí Nghiệm Thu TV5 (`task.md` Mục 10.5)

| Tiêu chí nghiệm thu (`task.md` Mục 10.5) | Trạng thái hiện tại | Bằng chứng kiểm chứng & Ghi chú trách nhiệm |
|---|---|---|
| **1. Có lệnh chạy app trong README, người khác cài và chạy được** | **Đã sẵn sàng thiết kế & runbook** | Cấu trúc lệnh chạy chuẩn `streamlit run app/streamlit_app.py` kèm đầy đủ tùy chọn CLI/biến môi trường (`--processed-dir`, `--clustering-dir`, `--prediction-dir`) đã được chuẩn hóa trong `app/config.py` và hướng dẫn từng bước tại `docs/demo_runbook_and_h08_checklist.md` để đồng bộ với `README.md`. |
| **2. Đọc đủ `H04–H06`, lọc/join đúng, báo lỗi rõ khi thiếu/sai phiên bản** | **Đạt ở tầng hợp đồng; chờ nhận tệp nặng `H05` (TV3)** | `app/contracts.py` kiểm định nghiêm ngặt `dataset_version`, `model_version`, `63 city_id` (`validate="one_to_one"`), 7 bất biến daily, 3 chỉ số clustering và parity bundle/metrics TV4; báo rõ `BLOCKED` kèm tên chủ gói (`TV1–TV4`) khi thiếu tệp hoặc lệch phiên bản. |
| **3. Chạy offline sau khi có gói, không tự train/chấm lại model** | **Đạt** | `100%` luồng nạp dữ liệu và suy luận là chỉ đọc cục bộ (`read-only`); không gọi API mạng ngoài, không fit lại clustering, không gọi hàm huấn luyện hay `evaluate-test` của TV4. |
| **4. Ghi nhận thời gian tải trên máy demo; mục tiêu trang chính dưới 3 giây sau tải/cache đầu** | **Đã trang bị cơ chế & quy trình đo** | Các hàm đọc Parquet/CSV/JSON và `.joblib` (`~0,63 s` khi nạp lần đầu) được cache theo khóa vân tay `(resolved_path, mtime_ns, size_bytes)`, bảo đảm chuyển trang `< 3 giây` sau lần nạp đầu; bảng đo thực nghiệm trước giờ bảo vệ được thiết lập sẵn trong `docs/demo_runbook_and_h08_checklist.md`. |
| **5. Báo cáo/slide/dashboard thống nhất và được tác giả chuyên môn duyệt** | **Đã khớp `100%` TV2 & TV4; chờ `H07` từ TV1 & TV3** | Mọi con số đã đối chiếu từng mục tại `docs/number_reconciliation_matrix.md`; `docs/final_report.md` và `docs/slide_deck.md` đã chừa sẵn khung tích hợp chuẩn và bảng ký duyệt cho `TV1–TV5` (tuyệt đối không bịa số liệu của TV1/TV3). |
| **6. Có kịch bản, ảnh/video dự phòng và kiểm thử tích hợp cùng TV1** | **Đã hoàn thiện kịch bản & danh mục dự phòng** | Kịch bản trình diễn 5 phút qua 5 trang, danh mục `20` biểu đồ PNG tĩnh + bản đồ HTML dự phòng và checklist đóng gói `H08` cùng TV1 được quy định chi tiết tại `docs/demo_runbook_and_h08_checklist.md`. |
