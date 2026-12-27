# Báo Cáo Chuyên Môn Thành Viên 1 (TV1): Nguồn Dữ Liệu ERA5 Hourly, Giấy Phép, Manifest `H01` Và Điều Phối Tích Hợp

> **Phạm vi tài liệu:** Nội dung chuyên môn của **Thành viên 1 (TV1 — tài khoản GitHub: `congacdum`)** theo Mục 6.1–6.6, Mục 11 và Mục 15 của [`task.md`](../task.md), phục vụ tích hợp vào Chương 2 của [`docs/final_report.md`](final_report.md), Slide 3 của [`docs/slide_deck.md`](slide_deck.md) và bảng đối chiếu [`docs/number_reconciliation_matrix.md`](number_reconciliation_matrix.md).
> - **Phiên bản dữ liệu chuẩn (`dataset_version`):** `era5_hourly_vietnam_63_locations_2010_2024_v1`
> - **Vân tay đặc tả nguồn (`spec_fingerprint`):** `e06a8bff69a373e39e59238976aca05a7b85328ddd54044b6e49aa9cf8893b23`
> - **Kho lưu trữ snapshot `H01` (chỉ đọc):** [Google Drive (`DataMining_Weather`)](https://drive.google.com/drive/folders/1nfA9NsyfveGL9USiYKue1nkuztyOK5Z1) (`RAW/`, `PROCESSED/hourly/`, `METADATA/`)
> - **Notebook tái lập thu thập nguồn:** [`notebooks/00_era5_hourly_collection.ipynb`](../notebooks/00_era5_hourly_collection.ipynb)
> - **Nguyên tắc tách ranh giới:** TV1 chỉ thu thập, chuẩn hóa tầng nguồn **Hourly UTC** (`8.284.248` dòng × `82` cột trong `15` tệp Parquet theo năm) và điều phối hợp đồng/môi trường giữa 5 thành viên; **không tạo Daily Dataset** (thuộc TV2), không huấn luyện mô hình (TV3/TV4) và không chỉnh sửa artifact đầu ra của thành viên khác.

---

## 1. Mục Tiêu, Phạm Vi Và Hợp Đồng Phiên Bản (`ARCH-01`)

Trong kiến trúc 5 thành viên (`TV1 → TV2 → {TV3, TV4} → TV5`), TV1 chịu trách nhiệm chốt một nguồn dữ liệu khí tượng gốc thống nhất, có thể kiểm chứng toàn vẹn bằng mã băm **SHA-256** và có thể tái lập độc lập mà không bắt các thành viên phía sau phải tự tìm URL hay tự tải lại dữ liệu thô.

### 1.1. Các thông số hợp đồng dữ liệu nguồn đã chốt

| Thành phần | Giá trị chuẩn hóa (`H01`) | Ghi chú kiểm soát |
|---|---|---|
| `dataset_version` | `era5_hourly_vietnam_63_locations_2010_2024_v1` | Khóa xuyên suốt từ TV1 → TV2 → TV3/TV4 → TV5 |
| `spec_fingerprint` | `e06a8bff69a373e39e59238976aca05a7b85328ddd54044b6e49aa9cf8893b23` | Vân tay cấu hình `63` địa điểm × `57` trường × `2010–2024` |
| Phạm vi thời gian (RAW & Hourly) | `2010-01-01 00:00 UTC` → `2024-12-31 23:00 UTC` | `15` năm (`11` năm thường + `4` năm nhuận `2012, 2016, 2020, 2024`), `5.479` ngày, `131.496` giờ/địa điểm |
| Tổng số bản ghi Hourly UTC | **`8.284.248` dòng** (`0` trùng khóa `(location_id, timestamp_utc)`) | Khớp 100% với kiểm định đầu vào của TV2 (`quality_report.json`) |
| Phạm vi không gian | **`63` đơn vị cấp tỉnh lịch sử** Việt Nam → **`60` ô lưới ERA5 `0,25°`** | Có `3` cặp tỉnh lân cận dùng chung tâm ô lưới ERA5 (Mục 3.1) |
| Trường nguồn / Cột Parquet Hourly | **`57` trường nguồn** (`29` Single Levels + `7 × 4` Pressure Levels) → **`82` cột Parquet** | Bổ sung `25` cột định danh/thời gian/tọa độ lưới/quy đổi đơn vị tiện ích & biến dẫn xuất bề mặt theo giờ |
| Định dạng lưu trữ nguồn | `RAW`: `1.890` tệp `JSONL.GZ` (`1,726 GiB`)<br/>`PROCESSED/hourly`: `15` tệp Parquet (`784,72 MiB`) | Tổng kho `1.910` tệp trong manifest nguồn = **`2,492 GiB`** (`2.675.782.115 B`) |
| Trạng thái kiểm định nguồn (`Final QA`) | **`FULL_COMPLETE` / `PASS`** (`2026-12-03T19:41:10Z`) | `checksum_failure_files = 0`, `duplicate_keys = 0`, `below_terrain_masked = 0` |

### 1.2. Điều chỉnh thực tế so với đặc tả khung ban đầu (`task.md`)
- **Mở rộng quy mô từ `18` thành phố lên `63` tỉnh/thành phố và từ Daily sang Hourly:** Thay vì lấy chuỗi ngày rút gọn cho `18` đô thị, TV1 triển khai thu thập đầy đủ chuỗi **Hourly UTC** cho đủ `63` đơn vị cấp tỉnh lịch sử (trước sắp xếp hành chính năm 2025), giúp TV2 có đủ độ phân giải giờ để áp ngưỡng mưa WMO `>= 0,1 mm/h`, tính hướng gió vector ngày và cung cấp các biến synoptic (`dewpoint`, `cape`, `tcwv`, `msl`, `ssrd`) cho TV4.
- **Lựa chọn kênh truy xuất Earth Data Hub Zarr thay cho tải GRIB thủ công qua hàng trăm tác vụ CDS:** Hai kho Zarr chính thức của **Earth Data Hub (Destination Earth / DestinE)** dẫn xuất trực tiếp từ **Copernicus ERA5 / ECMWF** ở đúng độ phân giải gốc **`0,25° × 0,25°`, `1 hour`** (không dùng sản phẩm ARCO `6-hourly` và không nội suy giờ giả), cho phép trích xuất theo điểm hiệu quả qua `xarray` + `zarr` + `dask` mà không phải tải dữ liệu toàn cầu hay phụ thuộc thư viện hệ thống `ecCodes` trên Windows.

---

## 2. Nguồn Dữ Liệu, Giấy Phép Và Ghi Nhận Tác Quyền (Provenance & Attribution)

Dự án kết hợp **ba nguồn dữ liệu tách biệt hoàn toàn** về xuất xứ và vai trò; mọi tài liệu, báo cáo và slide của nhóm tuân thủ chặt quy tắc không gộp chung nguồn khí tượng tái phân tích với API độ cao:

1. **Chuỗi thời gian khí tượng tái phân tích ERA5 Hourly (`15` tệp Parquet `2010–2024`):**
   - **Nguồn gốc khoa học:** Bộ dữ liệu tái phân tích khí quyển toàn cầu thế hệ thứ 5 **Copernicus ERA5** do **ECMWF** sản xuất (Hersbach et al., 2020, *QJRMS*, 146(730), 1999–2049).
   - **Nhà cung cấp phân phối Zarr thực tế:** **Earth Data Hub / Destination Earth (DestinE)** theo giấy phép **`CC-BY`**:
     - *ERA5 Single Levels:* `https://data.earthdatahub.destine.eu/era5/era5-single-levels-atmosphere-v0.zarr` (DOI gốc: `10.24381/cds.adbb2d47`).
     - *ERA5 Pressure Levels:* `https://data.earthdatahub.destine.eu/era5/era5-pressure-levels-v0.zarr` (DOI gốc: `10.24381/cds.bd0915c6`).
   - **Bản chất vật lý:** Dữ liệu được trích xuất theo **điểm lưới gần nhất (*nearest ERA5 0,25° grid cell*)**, không phải trung bình diện tích toàn tỉnh và không thay thế quan trắc trạm mặt đất.
2. **Độ cao địa hình tĩnh (`elevation` trong `configs/locations.csv`):**
   - Trích xuất cho `63` tọa độ đại diện tỉnh/thành từ **Open-Meteo Elevation API** (nền mô hình số độ cao Copernicus DEM GLO-90), đơn vị mét (`m`), được TV2 bổ sung hoàn thiện vào bảng [`configs/locations.csv`](../configs/locations.csv) cùng phân vùng `8` vùng khí hậu chuẩn. **Open-Meteo không phải nguồn tải 15 tệp ERA5 hourly `82` cột.**
3. **Bản đồ ranh giới hành chính và chủ quyền biển đảo (`configs/geojson/vietnam_provinces.geojson`):**
   - Dẫn xuất từ bộ GIS mở `Provinces_included_Paracel_SpratlyIslands_combine.geojson`, lưu cục bộ offline trong kho mã nguồn, hiển thị đầy đủ `63` tỉnh/thành phố cùng **Quần đảo Hoàng Sa** và **Quần đảo Trường Sa**.

---

## 3. Danh Mục 63 Địa Điểm, Ánh Xạ 60 Ô Lưới ERA5 Và 57 Trường Nguồn (`DATA-01..02`)

### 3.1. Ánh xạ không gian `63` tọa độ đại diện → `60` ô lưới ERA5 (`0,25° × 0,25°`)
- Danh mục tọa độ nguồn `METADATA/locations.csv` (63 tỉnh lỵ/trung tâm đô thị lịch sử, `0` thiếu tọa độ, `0` trùng tọa độ đầu vào) được ánh xạ lên lưới `0,25°` của ERA5 và ghi nhận đầy đủ tại `METADATA/grid_mapping.csv`.
- Khoảng cách cầu giữa tọa độ yêu cầu và tâm ô lưới ERA5 được giải quyết: **nhỏ nhất `1,85 km`**, **trung bình `10,41 km`**, **lớn nhất `17,16 km`**.
- Có **`6` địa điểm (`3` cặp tỉnh lân cận)** rơi vào cùng tâm ô lưới ERA5, tạo nên chính xác **`60` ô lưới độc lập**:

| Mã ô lưới (`grid_id`) | Tọa độ lưới ERA5 | Cặp tỉnh dùng chung ô lưới | Độ cao đại diện (`configs/locations.csv`) |
|---|---|---|---|
| `ERA5_21.25_105.50` | `(21,25°N, 105,50°E)` | Phú Thọ (`phu_tho`) & Vĩnh Phúc (`vinh_phuc`) | `14,0 m` |
| `ERA5_20.50_106.25` | `(20,50°N, 106,25°E)` | Nam Định (`nam_dinh`) & Thái Bình (`thai_binh`) | `3,0 m` |
| `ERA5_11.00_106.75` | `(11,00°N, 106,75°E)` | Bình Dương (`binh_duong`) & Đồng Nai (`dong_nai`) | `8,0 m` |

- Trong repo Git, bảng chuẩn [`configs/locations.csv`](../configs/locations.csv) dùng trực tiếp cặp tọa độ lưới ERA5 đã giải quyết (`latitude`, `longitude`) kèm 8 cột hợp đồng (`city_id`, `display_name`, `province_name`, `latitude`, `longitude`, `elevation`, `region`, `geojson_name`), đảm bảo `city_id` khớp 1-1 với `location_id` trong 15 tệp hourly Parquet và `geojson_name` khớp 1-1 với `vietnam_provinces.geojson`.

### 3.2. Danh mục 57 trường nguồn & quy ước ngữ nghĩa thời gian (`variable_catalog.csv`)
Toàn bộ `57` trường nguồn được xác minh trực tiếp trên metadata của hai kho Zarr Earth Data Hub trước khi tải:

| Nhóm biến | Số trường | Danh sách short name (ECMWF) & đơn vị gốc | Ngữ nghĩa thời gian (`temporal_semantics`) |
|---|---:|---|---|
| **Single Levels — Nhiệt độ & Áp suất** | `5` | `t2m` (`K`), `d2m` (`K`), `skt` (`K`), `sp` (`Pa`), `msl` (`Pa`) | `instantaneous` tại `valid_time` |
| **Single Levels — Gió 10m & 100m** | `4` | `u10`, `v10`, `u100`, `v100` (`m s-1`) | `instantaneous` tại `valid_time` |
| **Single Levels — Mây & Lớp biên** | `5` | `tcc`, `lcc`, `mcc`, `hcc` (`0–1`), `blh` (`m`) | `instantaneous` (`tcc/lcc/mcc/hcc`); `hourly forecast-derived` (`blh`) |
| **Single Levels — Ẩm cột & Bất ổn định** | `6` | `cape`, `cin` (`J kg-1`), `tcwv`, `tclw`, `tciw` (`kg m-2`), `swvl1`, `swvl2` (`m3 m-3`) *(2 biến ẩm đất)* | `hourly forecast-derived` (`cape`, `cin`); `instantaneous` (các biến còn lại) |
| **Single Levels — Giáng thủy** | `4` | `tp`, `lsp`, `cp` (`m`), `ptype` (`code table 4.201`) | `hourly accumulation ending at valid_time` (`tp`, `lsp`, `cp`); `categorical hourly field` (`ptype`) |
| **Single Levels — Bức xạ & Thông lượng nhiệt** | `4` | `ssrd`, `strd`, `sshf`, `slhf` (`J m-2`) | `hourly accumulation` |
| **Pressure Levels (`850, 700, 500, 300 hPa`)** | `28` | `7` đại lượng × `4` tầng: `t` (`K`), `r` (`%`), `q` (`kg kg-1`), `u`, `v` (`m s-1`), `w` (`Pa s-1`), `z` (`m2 s-2`) | `instantaneous at valid_time` |

> **Minh bạch điều chỉnh 4 biến không có trong mirror Zarr Earth Data Hub:**
> Trong quá trình kiểm chứng biến trên kho `era5-single-levels-atmosphere-v0.zarr`, `4` trường ứng viên ban đầu (*vertically integrated moisture divergence*, *cloud base height*, *10m wind gust since previous post-processing* và biến bổ sung tương ứng) không có mặt trên mirror Zarr. TV1 không tự tạo biến RAW giả từ công thức mà ghi nhận rõ trong `variable_catalog.csv` và chọn `4` trường khí tượng bề mặt có sẵn giá trị vật lý cao cho bài toán mưa/ẩm đất: **`skt`** (*skin temperature*), **`ptype`** (*precipitation type code*), **`swvl1`** và **`swvl2`** (*volumetric soil water layer 1 & 2*), giữ đúng quy mô **`29` Single Levels + `28` Pressure Levels = `57` trường nguồn**.

### 3.3. Quy tắc tách RAW, biến tiện ích/dẫn xuất và xử lý giá trị thiếu
- **Tầng `RAW` (`JSONL.GZ`):** Lưu nguyên bản tên ngắn và đơn vị gốc ECMWF, không nội suy, không điền khuyết, không cắt ngoại lệ.
- **Tầng `PROCESSED/hourly` (`Parquet`, `82` cột):** Giữ đầy đủ `57` trường nguồn (đổi sang `canonical_name` kèm đơn vị), cộng thêm siêu dữ liệu định danh/lưới (`location_id`, `timestamp_utc`, tọa độ yêu cầu & tọa độ lưới) và các cột quy đổi đơn vị/dẫn xuất giờ tiện ích (`°C`, `hPa`, `mm`, `relative_humidity_2m_pct`, `wind_speed_10m_ms`, `wind_direction_10m_deg`, cờ `below_ground_*hpa`). Các cột dẫn xuất này **không tính vào số lượng `57` trường nguồn**.
- **Bảo toàn bản chất vật lý của `cin_j_kg`:** Trong ERA5, *Convective Inhibition* (`cin_j_kg`) nhận giá trị thiếu (`NaN`) khi không có lớp ức chế đối lưu hoặc khối khí nâng không đạt mức đối lưu tự do (khác hẳn giá trị `0 J/kg`). Do đó TV1 giữ nguyên `NaN` (`3.709.405` giờ = `44,78%` theo báo cáo kiểm định TV2), không thay bằng `0`.
- **Kiểm tra mực áp suất dưới địa hình (`below_terrain`):** Notebook kiểm tra 4 tầng `850, 700, 500, 300 hPa` so với áp suất bề mặt cục bộ `sp`; trên 63 tọa độ đại diện (độ cao lưới ERA5 thấp hơn mực `850 hPa` ~`1.500 m`), kết quả ghi nhận tại `METADATA/quality_report.json` là **`0` dòng bị mask** trên cả 4 tầng.

---

## 4. Quy Trình Thu Thập, Cơ Chế An Toàn Và Khôi Phục Snapshot (`PIPE-01`)

Toàn bộ quy trình thu thập được gói gọn và tái lập trực tiếp trong [`notebooks/00_era5_hourly_collection.ipynb`](../notebooks/00_era5_hourly_collection.ipynb) (`28` cell: `15` Markdown giải thích + `13` Code cell, đã thực thi sạch và lưu output kiểm chứng `Final QA: PASS`).

### 4.1. Cơ chế an toàn, xác thực và resume
1. **Xác thực không lưu khóa bí mật:** Dùng **Earth Data Hub API key** đọc từ biến môi trường `EDH_API_KEY` (hoặc nhập lúc chạy qua `getpass`); tuyệt đối không ghi khóa vào notebook, manifest hay kho Git.
2. **Cổng 2 giai đoạn (`PILOT → FULL`):**
   - Mặc định khóa ở chế độ `PILOT` (`3` địa điểm: Hà Nội, Đà Nẵng, TP. Hồ Chí Minh; `5` ngày bao gồm ngày nhuận `29/02/2020`), ghi `pilot_receipt.json` với `status = PASS` và ước tính dung lượng thực tế trước khi cho phép mở `FULL`.
   - Chế độ `FULL` chỉ mở khi thỏa đủ 6 điều kiện cổng (`MODE == "FULL"`, `FULL_DOWNLOAD_ENABLED is True`, đúng chuỗi xác nhận `FULL_CONFIRMATION = "I UNDERSTAND FULL ERA5 DOWNLOAD"`, có `pilot_receipt.json` cùng cấu hình, có ước tính dung lượng, ổ đích đủ dung lượng trống).
3. **Ghi nguyên tử & Resume chống hỏng dữ liệu:** Tải tuần tự từng năm (`2010..2024`), có `retry` tự động khi lỗi mạng (`read_edh`, tối đa 5 lần), ghi qua tệp staging tạm rồi mới đổi tên thành tệp chính thức sau khi kiểm tra số dòng và băm SHA-256; không ghi đè các năm đã xác minh hợp lệ trong `manifest.json`.
4. **Tự kiểm offline tích hợp (Cell 16):** Gồm 6 bài tự kiểm độc lập (`63_location_catalogue`, `57_variable_catalogue`, `hourly_point_extraction_and_coverage`, `derived_features_and_unit_conversion`, `jsonl_gzip_roundtrip_and_sha256`, `parquet_roundtrip`) đều đạt `PASS`.

### 4.2. Hướng dẫn khôi phục snapshot `H01` cho TV2 và các thành viên (không cần tải lại từ Earth Data Hub)
Để tái lập đầu vào của TV2 trên máy cục bộ (**Linux / macOS / Windows**):
1. Truy cập kho lưu trữ chỉ đọc của TV1 tại [Google Drive (`DataMining_Weather`)](https://drive.google.com/drive/folders/1nfA9NsyfveGL9USiYKue1nkuztyOK5Z1).
2. Tải `15` tệp `era5_hourly_2010.parquet` … `era5_hourly_2024.parquet` trong thư mục `PROCESSED/hourly/` và (tùy chọn) `METADATA/checksums.sha256`.
3. Đặt toàn bộ `15` tệp vào đúng thư mục `<repo>/data/PROCESSED/hourly/`.
4. Đối chiếu mã băm SHA-256 từng tệp với bảng ở Mục 5.1 bên dưới (hoặc lệnh `sha256sum -c` trên Linux/macOS / `Get-FileHash -Algorithm SHA256` trên PowerShell Windows) trước khi chạy `python scripts/run_preprocessing.py`.

> **Lưu ý phân biệt chữ hoa/thường theo hệ điều hành (`PROCESSED` vs `processed`):**
> - **Trên Linux/macOS (case-sensitive):** Thư mục chứa **15 tệp hourly đầu vào của TV1** là `data/PROCESSED/hourly/` (chữ hoa `PROCESSED`), còn thư mục mặc định chứa **đầu ra daily của TV2** là `data/processed/` (chữ thường `processed`), trong khi một số tệp CSV/JSON nhỏ đã commit sẵn trong Git nằm ở `data/PROCESSED/` (tên thực tế trong cây Git). Do đó, khi chạy TV2 trên Linux, cần giữ đúng đường dẫn `data/PROCESSED/hourly/` cho đầu vào hoặc truyền cờ tường minh `--hourly-dir` / `--output-dir`.
> - **Trên Windows (case-insensitive):** `data/PROCESSED` và `data/processed` trỏ tới cùng một thư mục trên hệ thống tệp NTFS; không commit các tệp `.parquet` lớn vào Git (đã được `.gitignore` chặn trừ các tệp khí hậu nhỏ của TV3 đã được unignore có chủ đích).

---

## 5. Manifest Nguồn Và Bảng Checksum SHA-256 Đầy Đủ Của Gói `H01` (`DATA-03..04`)

### 5.1. Bảng checksum SHA-256 của 15 tệp `era5_hourly_2010..2024.parquet`
Trích xuất nguyên văn từ `METADATA/manifest.json` (`updated_at_utc: 2026-12-04T05:50:18Z`) và đối khớp `100%` với `METADATA/checksums.sha256` trên Google Drive:

| Tệp (`PROCESSED/hourly/`) | Số dòng | Dung lượng (`B`) | Dung lượng (`MiB`) | Mã băm `SHA-256` (64 ký tự) | Thời điểm hoàn tất (`UTC`) |
|---|---:|---:|---:|---|---|
| `era5_hourly_2010.parquet` | `551.880` | `54.454.894` | `51,93` | `eb35e9e88952988ddeebc92064a266a46846ba4f62e15cb82749ffd671bd2f3d` | `2026-12-03T12:46:23Z` |
| `era5_hourly_2011.parquet` | `551.880` | `54.952.403` | `52,41` | `db6d46073ab7804fc6633922d57160356a79edb5fe506194629f705a1a0fded6` | `2026-12-03T12:58:41Z` |
| `era5_hourly_2012.parquet` *(nhuận)* | `553.392` | `55.027.243` | `52,48` | `468d4534638a29a60df1d42b15d2f5f28d114931a110dc64af82fdf973a4c9b8` | `2026-12-03T13:11:04Z` |
| `era5_hourly_2013.parquet` | `551.880` | `55.027.876` | `52,48` | `afd9d0d88e282001bb6303d7ffbf508591fcea0ad69a24e53756403f4b8e24e3` | `2026-12-03T13:24:01Z` |
| `era5_hourly_2014.parquet` | `551.880` | `54.974.932` | `52,43` | `7a83973f0285db29d2b4171b314051aeec020cd3bce5e5aa36f429f5111521d0` | `2026-12-03T13:34:49Z` |
| `era5_hourly_2015.parquet` | `551.880` | `54.936.135` | `52,39` | `c39dd24dcecfd2b9338cb3a9cd2af07fd4196ecb8d9868bfe5e5dfccc62825c9` | `2026-12-03T13:46:17Z` |
| `era5_hourly_2016.parquet` *(nhuận)* | `553.392` | `54.855.142` | `52,31` | `9760487bfeab25e67a1ff691f6d2ae0beb751ddd861e734eb17a4cc6c967fdc3` | `2026-12-03T13:57:35Z` |
| `era5_hourly_2017.parquet` | `551.880` | `54.862.735` | `52,32` | `361bf32d19a2b93cfeae824cf8f6c5a3d914f2084d78713db6eb0bcd2113b88e` | `2026-12-03T14:10:09Z` |
| `era5_hourly_2018.parquet` | `551.880` | `54.733.752` | `52,20` | `a73d19d6a9072e7efebb8fe51f22336602b2510076b55592a5e8148b154643e2` | `2026-12-03T17:17:06Z` |
| `era5_hourly_2019.parquet` | `551.880` | `54.827.309` | `52,29` | `4d3b6b2cf07898fc050cb8d6d7cf08148f1d97675e37789406bdc4284f1c9cdd` | `2026-12-03T17:33:02Z` |
| `era5_hourly_2020.parquet` *(nhuận)* | `553.392` | `54.981.374` | `52,43` | `9c467cf45a9d070b09a83a66c3aeebf39f7db91493ab705ad5a31f6231b07bea` | `2026-12-03T17:52:02Z` |
| `era5_hourly_2021.parquet` | `551.880` | `54.658.754` | `52,13` | `01210c985ca4a51fc56db6fbf6a8f9a42370c5b5d68c2245adbe9b8d5a3fa214` | `2026-12-03T18:23:29Z` |
| `era5_hourly_2022.parquet` | `551.880` | `54.875.966` | `52,33` | `5307829a0b2518e3e7f82fce3c8db0fe3df4e34b1ab28ccdd3a0af66ffa1c114` | `2026-12-03T18:40:07Z` |
| `era5_hourly_2023.parquet` | `551.880` | `54.662.824` | `52,13` | `ede000cfb2fc003074c8fc14b1bf34e5087ef7858c568cb86302a9a9e832b4ec` | `2026-12-03T18:55:26Z` |
| `era5_hourly_2024.parquet` *(nhuận)* | `553.392` | `55.004.470` | `52,46` | `0aaf98c46915c677a193f5dd8c820c21fed740be8f37849fd16913ddd512ccf2` | `2026-12-03T19:08:56Z` |
| **Tổng cộng (`15` tệp Parquet)** | **`8.284.248`** | **`822.835.809`** | **`784,72` (`0,766 GiB`)** | *15/15 khớp tuyệt đối `checksums.sha256`* | `FULL_COMPLETE` |

### 5.2. Checksum của các tệp Metadata nguồn (Google Drive) và Cấu hình nền (Git)

| Vị trí & Tệp | Dung lượng (`B`) | Mã băm `SHA-256` | Vai trò |
|---|---:|---|---|
| Drive: `METADATA/data_dictionary.md` | `18.500` | `7375fb7312f2e04efa2a44fd60051df61f9d020af4426b17f955476bd26d9fe7` | Từ điển 57 biến nguồn & quy ước xử lý |
| Drive: `METADATA/grid_mapping.csv` | `15.946` | `3f3a4597c0e4bbe78df202d5a7fddf9f86683dace4f5c4b777cc2121bb87e7f9` | Bảng ánh xạ `63` tọa độ → `60` ô lưới ERA5 |
| Drive: `METADATA/locations.csv` | `12.297` | `2865b22eadfe7b41fdd01eabde7676938002a5e2cacbadada10223a5583cd1c1` | Danh mục 63 tọa độ đại diện kèm nguồn gốc |
| Drive: `METADATA/quality_report.json` | `19.652` | `0d4c8a6c2e241610f395690ead612adfd737af9550846439d99701c3afe139f4` | Báo cáo Final QA tầng nguồn (`PASS`, `0` lỗi) |
| Drive: `METADATA/variable_catalog.csv` | `9.739` | `7d030ea042c271737e596ea3e1923315d36232af3fd19b0ff6310ab3d2b70040` | Danh mục xác minh `57` trường ERA5 |
| Git: `configs/locations.csv` | `5.335` | `b4483440caefdac23f62646684a3b077240a156f02be59bf0221b3c1775b9f56` | Danh mục `63` tỉnh hợp đồng (`8` cột, có `elevation` & `region`) |
| Git: `configs/geojson/vietnam_provinces.geojson` | `4.176.759` | `d718599e707aad11ad9234efc72f4f701069d1e2abc31f117dce9cd8a52f1d97` | Ranh giới offline `63` tỉnh + QĐ. Hoàng Sa & QĐ. Trường Sa |

*(Ngoài `15` tệp Parquet và `5` tệp Metadata trên, manifest nguồn còn theo dõi đầy đủ `1.890` tệp `RAW/single_levels/` & `RAW/pressure_levels/` định dạng `.jsonl.gz` có tổng dung lượng `1.852.870.172 B` = `1,726 GiB`, đưa tổng quy mô kho lưu trữ `H01` lên `1.910` tệp = `2,492 GiB`.)*

### 5.3. Phân biệt rõ Manifest nguồn (`TV1 — H01`) và Manifest đầu ra (`TV2 — H02..H04`)

| Đặc điểm | Manifest nguồn TV1 (`Drive: METADATA/manifest.json`) | Manifest đầu ra TV2 (`Git: data/PROCESSED/manifest.json`) |
|---|---|---|
| Thời điểm tạo | `2026-12-03T11:40Z` → cập nhật `2026-12-04T05:50Z` | `2026-12-04T06:48:12Z` |
| Phạm vi tệp băm SHA-256 | `1.910` tệp (`1.890` RAW `jsonl.gz` + `15` hourly Parquet + `5` METADATA) | `6` hiện vật đầu ra ngày (`weather_daily.parquet`, `city_climate_profiles.parquet`, `monthly_climatology.parquet`, `city_metadata.csv`, `daily_prediction_dataset.parquet`, `split_summary.csv`) |
| Múi giờ & độ phân giải | `UTC`, theo giờ (`8.284.248` dòng) | `Asia/Ho_Chi_Minh`, theo ngày (`345.177` dòng) |
| Phiên bản chung (`dataset_version`) | `era5_hourly_vietnam_63_locations_2010_2024_v1` | `era5_hourly_vietnam_63_locations_2010_2024_v1` *(khớp 100%)* |

---

## 6. Đối Chiếu Môi Trường Thư Viện Và Điều Phối Tích Hợp (`INT-01`)

### 6.1. Bảng đối chiếu phiên bản Python & thư viện xuyên thành phần (`TV1`–`TV5` & CI)

| Thành phần / Môi trường | Python | `pandas` | `numpy` | `pyarrow` | `scikit-learn` | `joblib` | Thư viện đặc thù |
|---|---|---|---|---|---|---|---|
| **TV1** *(thu thập nguồn `00_era5_hourly_collection.ipynb`)* | `3.13.7` | `3.0.5` | — | — | — | — | `xarray 2026.9.0`, `zarr 3.4.2`, `dask`, `aiohttp` |
| **TV3** *(tạo `models/clustering/*` trong `metrics.json`)* | `3.14.7` | — | — | — | `1.10.0` | — | `StandardScaler`, `KMeans` (`k=5`) |
| **TV4** *(tạo & niêm phong `rain_model_bundle.joblib`)* | **`3.13.9`** | `3.0.3` | `2.4.4` | `22.0.0` | **`1.7.2`** | `1.5.2` | `matplotlib 3.9.2` |
| **TV4** *(kiểm chứng review `pytest`)* | `3.13.18` | `3.1.2` | — | — | `1.10.0` | — | `pytest` (fixture tổng hợp) |
| **Môi trường chuẩn repo (`.venv` cài từ `requirements.txt`)** | `3.13.7` | `3.1.2` | `2.5.5` | `26.0.1` | `1.10.0` | `1.6.0` | `streamlit 1.69.0`, `plotly 7.3.0`, `xarray 2026.12.0`, `zarr 3.5.0`, `pytest 9.2.0` |
| **GitHub Actions CI (`.github/workflows/ci.yml`)** | `3.13` | `>=2.2` | `>=1.26` | `>=15.0` | `>=1.5` | `>=1.4` | Chạy `ast.parse` + `pytest` + `verify_tv5_handoffs.py --json` |

### 6.2. Khuyến nghị điều phối tương thích cho máy trình chiếu Demo (`H08`)
1. **Lệch phiên bản `scikit-learn` khi nạp `joblib` của TV4 (`1.7.2` vs `1.10.0`):**
   - Tệp nhị phân `rain_model_bundle.joblib` của TV4 được đóng gói trên **`Python 3.13.9` + `scikit-learn 1.7.2`**, trong khi `requirements.txt` dùng ràng buộc mở `scikit-learn>=1.5` (cài mới trên Python `3.13` nhận `scikit-learn 1.10.0`).
   - Trên máy demo chạy thật gói `H06`, khuyến nghị dùng **Python `3.13`** và kiểm tra trực tiếp bằng `python scripts/verify_tv5_handoffs.py --strict-exit-code` (đã tích hợp kiểm tra `load_model_bundle` + `verify_bundle_matches_metrics` + parity suy luận mẫu). Nếu `scikit-learn 1.10.0` phát sinh `InconsistentVersionWarning` hoặc sai lệch cấu trúc cây khi nạp bundle, tạo môi trường demo riêng có cài cố định `scikit-learn==1.7.2 joblib==1.5.2` thay vì huấn luyện lại model hay chỉnh sửa `locked_selection.json`.
   - Đối với gói `H05` của TV3, `app/contracts.py` chỉ đọc các tệp văn bản chuẩn (`cluster_assignments.csv`, `cluster_profiles.csv`, `metrics.json`) mà **không nạp lại `.joblib`**, nên hoàn toàn không bị ảnh hưởng bởi chênh lệch `Python 3.14.7` vs `3.13`.
2. **Đóng gói đầy đủ phụ thuộc trong `requirements.txt`:** `requirements.txt` ở gốc repo đã hợp nhất đủ 25 thư viện cho cả 5 thành viên (17 thư viện tiền xử lý/mô hình/Dashboard + 8 thư viện Zarr tái lập TV1: `xarray`, `zarr`, `dask[array]`, `fsspec`, `aiohttp`, `tqdm`, `packaging`, `tabulate`), đảm bảo chỉ cần `python -m pip install -r requirements.txt` trên Python `3.13` sạch.

---

## 7. Tổng Hợp Điều Phối Chất Lượng (`QA-01`, `REL-01`) Và Giới Hạn Tầng Nguồn

### 7.1. Tổng hợp trạng thái bàn giao & kiểm thử
- Hồ sơ theo dõi chi tiết toàn bộ luồng `H01–H08` (gồm biên bản `H01`, kết quả TV1 review dữ liệu `H02–H04`, đối chiếu provenance `H06`, và các đầu mục còn chờ phối hợp chốt cổng `G5`) được lưu tại:
  - [`reports/handoff_receipts/H01_receipt.md`](../reports/handoff_receipts/H01_receipt.md)
  - [`reports/handoff_receipts/TV1_integration_and_handoff_tracker.md`](../reports/handoff_receipts/TV1_integration_and_handoff_tracker.md)
- Toàn bộ bộ kiểm thử tự động của kho mã (`tests/test_preprocessing.py`, `tests/test_clustering.py`, `tests/test_prediction.py`, `tests/test_app_integration.py`) đạt **`84/84 PASSED`** cùng kiểm tra cú pháp Python `100%` sạch; kiểm tra bảo mật xác nhận **0 API key, 0 token truy cập và 0 tệp Parquet/model nặng lọt vào Git**.

### 7.2. Giới hạn cố hữu ở tầng thu thập dữ liệu nguồn
1. **Độ phân giải lưới `0,25° × 0,25°` (~`27 km`):** Điểm đại diện cấp tỉnh được gán theo tâm ô lưới ERA5 gần nhất (`1,85–17,16 km`), làm trùng ô lưới ở `3` cặp tỉnh lân cận (`60` ô lưới / `63` tỉnh) và không đại diện đồng nhất cho toàn bộ diện tích địa hình phức tạp của một tỉnh.
2. **Biên múi giờ `UTC` → `UTC+7`:** Vì dữ liệu nguồn cắt theo chuẩn quốc tế `2010-01-01 00:00 UTC .. 2024-12-31 23:00 UTC`, khi chuyển sang `Asia/Ho_Chi_Minh` ở chặng TV2 sẽ phát sinh ngoại lệ `17` giờ ở ngày đầu `2010-01-01` và `441` dòng tràn sang sáng `2025-01-01`.
3. **Thiên lệch mưa phùn tái phân tích và biến `cin_j_kg` khuyết tự nhiên:** Hai đặc tính vật lý vốn có của ERA5 được giữ nguyên trung thực tại tầng TV1 để TV2 và TV4 xử lý tường minh ở tầng hạ nguồn.

---

## 8. Bảng Đối Chiếu Tiêu Chí Nghiệm Thu TV1 (`task.md` Mục 6.5)

| Tiêu chí nghiệm thu (`task.md` Mục 6.5) | Trạng thái | Bằng chứng kiểm chứng |
|---|---|---|
| TV2 xác nhận đọc được 15 hourly, metadata và checksum nguồn hợp lệ | **Đã hoàn tất giao `H01` & TV2 đã xử lý thành công** *(chờ ký biên bản chính thức từ TV2)* | `data/PROCESSED/quality_report.json` (`15` tệp, `8.284.248` dòng, `0` lỗi) & `data/PROCESSED/manifest.json` của TV2 dùng đúng `dataset_version`; bảng 15 SHA-256 tại `reports/handoff_receipts/H01_receipt.md` |
| Có hướng dẫn môi trường và nguồn dữ liệu đúng thực tế | **Đạt** | `README.md`, `requirements.txt`, `notebooks/00_era5_hourly_collection.ipynb` và `docs/tv1_report_section.md` (tách rõ Earth Data Hub/ERA5 `CC-BY` với Open-Meteo Elevation) |
| Có checklist tích hợp, lỗi được gán đúng người xử lý | **Đạt** | `reports/handoff_receipts/TV1_integration_and_handoff_tracker.md`, `docs/demo_runbook_and_h08_checklist.md`, kiểm chứng `84/84 pytest` PASS & `verify_tv5_handoffs.py` |
| Bộ nộp không chứa secret, không phụ thuộc đường dẫn máy cá nhân | **Đạt** | Không lưu `EDH_API_KEY` trong mã/notebook/manifest; toàn bộ liên kết nguồn chuyển sang URL kho Google Drive chỉ đọc và đường dẫn tương đối neo theo repo |
| Giao phần báo cáo chuyên môn (`H07`) & tự xác nhận nội dung sau biên tập | **Đạt** | `docs/tv1_report_section.md`, Chương 2 `docs/final_report.md`, Slide 3 `docs/slide_deck.md` và đối chiếu tại `docs/number_reconciliation_matrix.md` |
