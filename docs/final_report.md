# BÁO CÁO TỔNG KẾT ĐỀ TÀI KHAI PHÁ DỮ LIỆU

## KHAI PHÁ ĐẶC TRƯNG VÙNG KHÍ HẬU VÀ DỰ ĐOÁN KHẢ NĂNG MƯA NGÀY KẾ TIẾP TẠI VIỆT NAM TRÊN DỮ LIỆU TÁI PHÂN TÍCH ERA5 (2010–2024)

- **Môn học:** Khai phá dữ liệu (*Data Mining*)
- **Nhóm thực hiện:** Nhóm 5 thành viên (`TV1`, `TV2`, `TV3`, `TV4`, `TV5`)
- **Biên tập & Tích hợp tổng thể:** Thành viên 5 (`TV5`) — đối chiếu số liệu tại [`docs/number_reconciliation_matrix.md`](number_reconciliation_matrix.md)
- **Phiên bản dữ liệu chuẩn (`dataset_version`):** `era5_hourly_vietnam_63_locations_2010_2024_v1`
- **Phạm vi không gian & thời gian:** `63` tỉnh/thành phố Việt Nam (tương ứng `60` ô lưới ERA5 `0,25° × 0,25°`), giai đoạn `2010-01-01` đến `2024-12-31` (`5.479` ngày/tỉnh), múi giờ `Asia/Ho_Chi_Minh` (`UTC+7`)
- **Phiên bản mô hình dự đoán mưa đã niêm phong (`model_version`):** `tv4_extended__rf__n_120__d_18__leaf_20__cw_none_v1` (`lock_id = lock-tv4-extended__rf__n_120__d_18__leaf_20__cw_none-20261207-v1`)

> **Trạng thái tích hợp hiện hành của báo cáo (tuân thủ Mục 10.3 & Mục 13 `task.md`):**
> - **Chương 1, Chương 6, Chương 7:** Hoàn thành (`TV5` biên soạn).
> - **Chương 2 (Phạm vi `TV1`):** Đã tích hợp đầy đủ `100%` nội dung nguồn dữ liệu, bảng SHA-256 `15` tệp hourly gốc, quy trình khôi phục và đối chiếu môi trường từ [`docs/tv1_report_section.md`](tv1_report_section.md) — **TV1 đã đối chiếu và ký xác nhận (`2026-12-27`)**.
> - **Chương 3 (Phạm vi `TV2`):** Đã tích hợp đầy đủ `100%` số liệu và biểu đồ từ [`docs/tv2_report_section.md`](tv2_report_section.md) — **`[CHỜ TV2 XÁC NHẬN SAU BIÊN TẬP]`**.
> - **Chương 4 (Phạm vi `TV3`):** Đã tích hợp số liệu và biểu đồ từ [`docs/tv3_report_section.md`](tv3_report_section.md) và gói `H05` — **`[CHỜ TV4 REVIEW H05 & TV3 XÁC NHẬN SAU BIÊN TẬP]`**.
> - **Chương 5 (Phạm vi `TV4`):** Đã tích hợp đầy đủ `100%` số liệu và biểu đồ từ [`docs/tv4_report_section.md`](tv4_report_section.md) — **`[CHỜ TV4 XÁC NHẬN SAU BIÊN TẬP]`**.

---

## Tóm Tắt Điều Hành (Executive Summary)

Đề tài xây dựng một quy trình khai phá dữ liệu khí tượng khép kín, có kiểm soát hợp đồng dữ liệu nghiêm ngặt trên chuỗi tái phân tích theo giờ **Copernicus ERA5 / ECMWF** (phân phối qua **Earth Data Hub / Destination Earth**, giấy phép `CC-BY`, kết hợp độ cao địa hình từ **Open-Meteo Elevation API**) phủ toàn bộ **`63` tỉnh/thành phố Việt Nam (`60` ô lưới ERA5)** trong `15` năm (`2010–2024`). Từ **`8.284.248` bản ghi giờ × `82` cột** đầu vào, hệ thống tiền xử lý kiểm định tự động toàn bộ bất biến vật lý, loại bỏ `441` dòng tràn biên năm `2025`, cắt ngưỡng `1.645` giờ độ ẩm siêu bão hòa nhẹ (`RH > 100%`), lọc `34,05%` số giờ mưa phùn nhiễu mô hình (`< 0,1 mm/h`), bảo toàn cực trị thời tiết thực tế (`0` dòng bị xóa theo IQR) và xuất bộ dữ liệu chuẩn cấp ngày **`345.177` dòng × `22` cột** cùng hai gói chuyên biệt cho phân cụm khí hậu (`H02`) và dự đoán mưa ngày kế tiếp (`H03`).

Phân tích khám phá dữ liệu (EDA) chỉ ra sự phân hóa sâu sắc giữa hai chế độ gió mùa Đông Bắc – Tây Nam, độ lệch pha đỉnh mưa từ tháng `8` ở Bắc Bộ sang tháng `10–11` ở Trung Bộ (`499,2 mm/tháng` tại Bắc Trung Bộ tháng 10; `3.132,9 mm/năm` tại Thừa Thiên Huế so với `1.179,1 mm/năm` tại Ninh Thuận), xu hướng nhiệt độ tăng `+0,51°C / thập kỷ` và tính bền vững chuỗi mưa bậc 1 rất mạnh (`P(Mưa ngày mai | Hôm nay mưa) = 81,51%` toàn kỳ; `81,31%` trên tập huấn luyện sạch). Trên bài toán dự đoán mưa ngày kế tiếp (`rain_tomorrow >= 1,0 mm`), sau khi loại bỏ triệt để rò rỉ biên năm và khóa lựa chọn trên tập `Validation (2022–2023)` từ lưới `88` cấu hình, mô hình **`Random Forest` mở rộng (`75` đặc trưng `EXTENDED`, ngưỡng `threshold = 0,46`)** được chấm **đúng một lần duy nhất** trên tập Holdout **`Test 2024` (`n = 22.995`)**, đạt **`PR-AUC = 0,9201`**, **`ROC-AUC = 0,9135`**, **`F1 = 0,8488`**, **`Accuracy = 0,8294`** và **`Brier = 0,1186`** (`ECE = 0,0291`), vượt cả 3 mô hình cơ sở trên 5 chỉ số tổng hợp. Toàn bộ kết quả và luồng suy luận offline được tích hợp lên ứng dụng **Streamlit Dashboard 5 trang** vận hành chỉ đọc với cơ chế khóa vân tay tệp (`cache fingerprinting`), cảnh báo dải bất định xác suất `[0,36, 0,56]`, cảnh báo suy luận ngoại mẫu `2024-12-31 → 2025-01-01` và bản đồ Việt Nam đầy đủ chủ quyền Hoàng Sa, Trường Sa.

---

## Chương 1. Giới Thiệu Đề Tài, Mục Tiêu Và Phạm Vi Nghiên Cứu

### 1.1. Tính cấp thiết và bối cảnh bài toán
Khí hậu Việt Nam mang tính chất nhiệt đới gió mùa ẩm nhưng có sự phân hóa không gian phức tạp bậc nhất khu vực Đông Nam Á do lãnh thổ kéo dài theo phương kinh tuyến, bờ biển dài và địa hình đồi núi chiếm ba phần tư diện tích. Việc khai phá dữ liệu khí tượng dài hạn bằng các kỹ thuật Data Mining hiện đại mang lại hai giá trị bổ trợ trực tiếp cho nhau:
- **Ở góc độ cấu trúc không gian dài hạn (Climatological Structure):** Phân cụm không giám sát dựa hoàn toàn trên dữ liệu khí tượng khách quan cho phép kiểm chứng xem các tỉnh/thành tự nhóm lại như thế nào theo chế độ nhiệt, ẩm, gió, bức xạ và độ lệch pha mùa mưa, mà không bị áp đặt bởi địa giới hành chính.
- **Ở góc độ dự báo ngắn hạn theo chuỗi thời gian (Short-term Rainfall Prediction):** Dự đoán khả năng xuất hiện ngày mưa đo được (`>= 1,0 mm`) ở ngày kế tiếp (`t + 1`) từ chuỗi quan sát khép sổ cuối ngày `t` là bài toán phân loại nhị phân có tính phụ thuộc thời gian cao, chịu thách thức đồng thời từ tính tự tương quan mạnh (khiến baseline *Persistence* trở thành đối thủ rất khó vượt qua), sự dịch chuyển phân phối giữa các năm (*covariate shift*) và độ bất định cao trong các tháng giao mùa.

### 1.2. Mục tiêu nghiên cứu
Bám sát Mục 2.1 của `task.md`, đề tài đặt ra 5 mục tiêu cụ thể:
1. **Chuẩn hóa một nguồn dữ liệu duy nhất có kiểm soát phiên bản:** Thiết lập và kiểm định snapshot `era5_hourly_vietnam_63_locations_2010_2024_v1` dùng chung thống nhất giữa cả 5 thành viên.
2. **Kiểm định chất lượng & Phân tích khám phá (EDA):** Đánh giá tính đầy đủ, phạm vi vật lý, bất thường tái phân tích và khám phá quy luật phân phối, chu kỳ mùa vụ của nhiệt độ, lượng mưa, độ ẩm, khí áp và trường gió trên `63` tỉnh/thành.
3. **Phân cụm vùng khí hậu không giám sát:** Khai phá các cụm địa điểm dựa thuần túy trên đặc trưng khí hậu dài hạn, tuyệt đối không dùng nhãn vùng hay tọa độ địa lý để ép cụm.
4. **Dự đoán mưa ngày kế tiếp chống rò rỉ thời gian:** Xây dựng đặc trưng trễ/trượt an toàn thời gian, đối sánh đa họ mô hình với 3 baseline trên tập `Validation (2022–2023)` và đánh giá niêm phong một lần duy nhất trên tập Holdout `Test (2024)`.
5. **Tích hợp sản phẩm thống nhất & minh bạch rủi ro:** Xây dựng Dashboard Streamlit 5 trang chạy hoàn toàn offline, đồng bộ `100%` số liệu và hiện vật với Báo cáo tổng kết và bộ Slide bảo vệ.

### 1.3. Phạm vi và các giới hạn chủ động (Out-of-Scope)
Theo Mục 2.2 của `task.md`, nghiên cứu xác lập rõ các ranh giới kỹ thuật và học thuật:
- **Không vận hành dự báo nghiệp vụ thời gian thực:** Ứng dụng Dashboard chỉ đọc dữ liệu đã chuẩn hóa và mô hình đã niêm phong cục bộ, không gọi API thời tiết trực tuyến khi mở trang và không thay thế bản tin dự báo chính thức của Trung tâm Dự báo Khí tượng Thủy văn Quốc gia (NCHMF).
- **Kỷ luật bất biến với Holdout `Test 2024`:** Không xáo trộn ngẫu nhiên chuỗi thời gian (*no random split*), không tinh chỉnh siêu tham số hay ngưỡng quyết định sau khi mở tập `Test 2024`, và không chạy lại lệnh chấm điểm Holdout làm bài kiểm tra khói (*smoke test*) khi bàn giao sang máy khác.
- **Không suy diễn nhân quả quá khả năng dữ liệu:** Các liên hệ với hiện tượng ENSO/El Niño hay cơ chế địa hình – hoàn lưu chỉ được trình bày đúng mức là bối cảnh vật lý hoặc giả thuyết diễn giải cho quy luật thống kê quan sát được trên lưới tái phân tích `0,25° × 0,25°`.

---

## Chương 2. Nguồn Dữ Liệu, Giấy Phép, Kiến Trúc Hệ Thống Và Quản Lý Phiên Bản

> **Tác giả chuyên môn:** Thành viên 1 (**TV1 — `congacdum`** — tích hợp đầy đủ từ [`docs/tv1_report_section.md`](tv1_report_section.md), [`reports/handoff_receipts/H01_receipt.md`](../reports/handoff_receipts/H01_receipt.md), [`notebooks/00_era5_hourly_collection.ipynb`](../notebooks/00_era5_hourly_collection.ipynb) và manifest nguồn `METADATA/manifest.json` trên [Google Drive (`DataMining_Weather`)](https://drive.google.com/drive/folders/1nfA9NsyfveGL9USiYKue1nkuztyOK5Z1)).
> **Trạng thái duyệt sau biên tập:** **TV1 đã hoàn tất bàn giao `H07` và ký xác nhận nội dung Chương 2 (`2026-12-27`)**.

### 2.1. Nguồn dữ liệu, giấy phép và ghi nhận tác quyền (Provenance & Attribution)
Dự án kết hợp ba nguồn dữ liệu và bản đồ có xuất xứ rõ ràng, tuyệt đối không gộp chung nguồn khí tượng tái phân tích với API độ cao:
1. **Chuỗi thời gian khí tượng tái phân tích theo giờ (`15` tệp Parquet `2010–2024`, `82` cột):**
   - **Nguồn gốc khoa học:** Bộ dữ liệu tái phân tích toàn cầu thế hệ thứ 5 **Copernicus ERA5** do Trung tâm Dự báo Thời tiết Hạn vừa Châu Âu (**ECMWF**) sản xuất (Hersbach et al., 2020), bao gồm cả dữ liệu mặt đất (*ERA5 hourly data on single levels*, DOI: `10.24381/cds.adbb2d47`) và mực áp suất (*ERA5 hourly data on pressure levels*, DOI: `10.24381/cds.bd0915c6`).
   - **Kênh phân phối thực tế của snapshot:** Truy xuất qua hạ tầng **Earth Data Hub / Destination Earth (DestinE)** theo giấy phép mở **`CC-BY`** (ghi nhận tại `manifest.json` nguồn).
2. **Dữ liệu độ cao địa hình tĩnh (`elevation` trong `configs/locations.csv`):**
   - Trích xuất cho `63` tọa độ đại diện tỉnh/thành từ **Open-Meteo Elevation API** (dựa trên mô hình số độ cao Copernicus DEM), đơn vị mét (`m`). *(Lưu ý quan trọng: Open-Meteo chỉ cung cấp trường độ cao tĩnh `elevation` để hoàn thiện danh mục địa điểm, không phải nguồn tải 15 tệp chuỗi thời gian hourly 82 cột của snapshot `v1`).*
3. **Bản đồ ranh giới hành chính và chủ quyền biển đảo (`configs/geojson/vietnam_provinces.geojson`):**
   - Bao gồm đầy đủ ranh giới `63` tỉnh/thành phố đất liền cùng hai quần đảo thuộc chủ quyền Việt Nam là **Quần đảo Hoàng Sa (TP. Đà Nẵng)** và **Quần đảo Trường Sa (tỉnh Khánh Hòa)** (dẫn xuất từ bộ dữ liệu GIS mở `Provinces_included_Paracel_SpratlyIslands_combine.geojson`).

### 2.2. Danh mục 63 địa điểm hành chính và cấu trúc 60 ô lưới ERA5
Tệp chuẩn `configs/locations.csv` quản lý `63` khóa định danh `city_id` duy nhất (8 cột bắt buộc: `city_id`, `display_name`, `province_name`, `latitude`, `longitude`, `elevation`, `region`, `geojson_name`), phân bố trên `8` vùng khí hậu chuẩn của Việt Nam (`Tây Bắc Bộ`, `Đông Bắc Bộ`, `Đồng bằng sông Hồng`, `Bắc Trung Bộ`, `Duyên hải Nam Trung Bộ`, `Tây Nguyên`, `Đông Nam Bộ`, `Đồng bằng sông Cửu Long`).

Do bước lưới không gian gốc của ERA5 là `0,25° × 0,25°` (~`27 km`), `63` địa điểm hành chính ánh xạ vào **`60` ô lưới ERA5 độc lập**, trong đó có **3 cặp tỉnh lân cận dùng chung cùng một tâm ô lưới**:
- **`(11,00°N, 106,75°E)`:** Bình Dương (`binh_duong`) và Đồng Nai (`dong_nai`) — cùng độ cao `8,0 m`, vùng Đông Nam Bộ.
- **`(20,50°N, 106,25°E)`:** Nam Định (`nam_dinh`) và Thái Bình (`thai_binh`) — cùng độ cao `3,0 m`, vùng Đồng bằng sông Hồng.
- **`(21,25°N, 105,50°E)`:** Phú Thọ (`phu_tho` — Đông Bắc Bộ) và Vĩnh Phúc (`vinh_phuc` — Đồng bằng sông Hồng) — cùng độ cao `14,0 m`.

### 2.3. Kiến trúc luồng dữ liệu và bàn giao nội bộ (`H01–H08`)
Thay vì xây dựng cơ sở dữ liệu trực tuyến hay yêu cầu từng thành viên tự chạy lại pipeline từ dữ liệu thô, nhóm áp dụng kiến trúc **Hợp đồng dữ liệu theo gói bàn giao có kiểm nhận (`H01` → `H08`)**:

```mermaid
flowchart LR
    TV1["TV1: Nguồn & Điều phối<br/>configs/locations.csv + GeoJSON<br/>15 tệp ERA5 Hourly (2010–2024)"]
    TV2["TV2: Tiền xử lý & EDA<br/>weather_daily.parquet (345.177 × 22)<br/>quality_report.json + 14 PNG + HTML"]
    TV3["TV3: Phân cụm khí hậu<br/>cluster_assignments.csv (63 tỉnh)<br/>cluster_profiles.csv + metrics.json"]
    TV4["TV4: Dự đoán mưa t+1<br/>rain_model_bundle.joblib (RF 75 biến)<br/>metrics.json + breakdowns + 6 PNG"]
    TV5["TV5: Tích hợp sản phẩm<br/>Streamlit Dashboard 5 trang<br/>Báo cáo tổng + Slide + Bộ Demo"]

    TV1 -- "H01" --> TV2
    TV2 -- "H02 (63 × 22 biến KH)" --> TV3
    TV2 -- "H03 (345.177 × 35 cột)" --> TV4
    TV2 -- "H04 + H07" --> TV5
    TV3 -- "H05 + H07 (qua review TV4)" --> TV5
    TV4 -- "H06 + H07 (qua review TV3)" --> TV5
    TV1 -- "H07 & Đồng đóng gói H08" --> TV5
```

- **Quản lý mã băm hiện vật đầu ra TV2 (`data/PROCESSED/manifest.json`):** Khóa chặt phiên bản `era5_hourly_vietnam_63_locations_2010_2024_v1` với mã SHA-256 cho `weather_daily.parquet` (`4ce61712...`), `city_climate_profiles.parquet` (`dcd0c988...`), `monthly_climatology.parquet` (`95659e69...`), `city_metadata.csv` (`e304bd94...`), `daily_prediction_dataset.parquet` (`b916c788...`) và `split_summary.csv` (`372e9b6c...`).

### 2.4. Manifest nguồn `H01`, quy trình khôi phục snapshot và đối chiếu môi trường (`TV1`)

1. **Manifest nguồn & bảng checksum SHA-256 của `15` tệp hourly gốc (`H01`):**
   - Toàn bộ kho lưu trữ nguồn (`spec_fingerprint = e06a8bff69a373e39e59238976aca05a7b85328ddd54044b6e49aa9cf8893b23`, `status = FULL_COMPLETE`, `Final QA = PASS`) gồm **`1.910` tệp (`2,492 GiB`)**: `1.890` tệp `RAW` định dạng `.jsonl.gz` (`1,726 GiB`), `15` tệp `PROCESSED/hourly/era5_hourly_2010..2024.parquet` (`8.284.248` dòng, `822.835.809 B` = `784,72 MiB`) và `5` tệp `METADATA/*` được băm SHA-256. Kho lưu trữ chỉ đọc đặt tại [Google Drive (`DataMining_Weather`)](https://drive.google.com/drive/folders/1nfA9NsyfveGL9USiYKue1nkuztyOK5Z1) (tách biệt hoàn toàn với manifest đầu ra ngày của TV2 tại `data/PROCESSED/manifest.json`):

| Năm | Tệp (`PROCESSED/hourly/`) | Số dòng | Dung lượng (`MiB`) | Mã băm `SHA-256` |
|---|---|---:|---:|---|
| `2010` | `era5_hourly_2010.parquet` | `551.880` | `51,93` | `eb35e9e88952988ddeebc92064a266a46846ba4f62e15cb82749ffd671bd2f3d` |
| `2011` | `era5_hourly_2011.parquet` | `551.880` | `52,41` | `db6d46073ab7804fc6633922d57160356a79edb5fe506194629f705a1a0fded6` |
| `2012` | `era5_hourly_2012.parquet` | `553.392` | `52,48` | `468d4534638a29a60df1d42b15d2f5f28d114931a110dc64af82fdf973a4c9b8` |
| `2013` | `era5_hourly_2013.parquet` | `551.880` | `52,48` | `afd9d0d88e282001bb6303d7ffbf508591fcea0ad69a24e53756403f4b8e24e3` |
| `2014` | `era5_hourly_2014.parquet` | `551.880` | `52,43` | `7a83973f0285db29d2b4171b314051aeec020cd3bce5e5aa36f429f5111521d0` |
| `2015` | `era5_hourly_2015.parquet` | `551.880` | `52,39` | `c39dd24dcecfd2b9338cb3a9cd2af07fd4196ecb8d9868bfe5e5dfccc62825c9` |
| `2016` | `era5_hourly_2016.parquet` | `553.392` | `52,31` | `9760487bfeab25e67a1ff691f6d2ae0beb751ddd861e734eb17a4cc6c967fdc3` |
| `2017` | `era5_hourly_2017.parquet` | `551.880` | `52,32` | `361bf32d19a2b93cfeae824cf8f6c5a3d914f2084d78713db6eb0bcd2113b88e` |
| `2018` | `era5_hourly_2018.parquet` | `551.880` | `52,20` | `a73d19d6a9072e7efebb8fe51f22336602b2510076b55592a5e8148b154643e2` |
| `2019` | `era5_hourly_2019.parquet` | `551.880` | `52,29` | `4d3b6b2cf07898fc050cb8d6d7cf08148f1d97675e37789406bdc4284f1c9cdd` |
| `2020` | `era5_hourly_2020.parquet` | `553.392` | `52,43` | `9c467cf45a9d070b09a83a66c3aeebf39f7db91493ab705ad5a31f6231b07bea` |
| `2021` | `era5_hourly_2021.parquet` | `551.880` | `52,13` | `01210c985ca4a51fc56db6fbf6a8f9a42370c5b5d68c2245adbe9b8d5a3fa214` |
| `2022` | `era5_hourly_2022.parquet` | `551.880` | `52,33` | `5307829a0b2518e3e7f82fce3c8db0fe3df4e34b1ab28ccdd3a0af66ffa1c114` |
| `2023` | `era5_hourly_2023.parquet` | `551.880` | `52,13` | `ede000cfb2fc003074c8fc14b1bf34e5087ef7858c568cb86302a9a9e832b4ec` |
| `2024` | `era5_hourly_2024.parquet` | `553.392` | `52,46` | `0aaf98c46915c677a193f5dd8c820c21fed740be8f37849fd16913ddd512ccf2` |

   - Biên bản bàn giao đầy đủ (kèm SHA-256 của `5` tệp `METADATA/*` và `2` tệp `configs/*`) được lưu tại [`reports/handoff_receipts/H01_receipt.md`](../reports/handoff_receipts/H01_receipt.md); TV2 đã tiêu thụ thành công gói `H01` để xuất `data/PROCESSED/manifest.json` (`8.284.248` dòng, `0` lỗi) và đang chờ ký xác nhận `ACCEPTED` chính thức trên biên bản.

2. **Quy trình trích xuất và khôi phục snapshot gốc (`PIPE-01`):**
   - Toàn bộ quá trình truy xuất `57` trường nguồn (`29` Single Levels + `7 × 4` Pressure Levels tại `850, 700, 500, 300 hPa`, trong đó `4` biến không có trên mirror Zarr được thay minh bạch bằng `skt`, `ptype`, `swvl1`, `swvl2` và xuất ra `82` cột Parquet Hourly UTC) được tái lập trong [`notebooks/00_era5_hourly_collection.ipynb`](../notebooks/00_era5_hourly_collection.ipynb) với cơ chế xác thực qua biến môi trường `EDH_API_KEY`, cổng an toàn `PILOT → FULL`, ghi nguyên tử (staging → rename), retry mạng, resume theo năm và `Final QA`. Khoảng cách tới tâm lưới ERA5 gần nhất nằm trong `1,85–17,16 km` (trung bình `10,41 km`), `0` dòng pressure-level bị mask dưới địa hình.
   - Để khôi phục trên máy cục bộ mà không tải lại từ Earth Data Hub, tải `15` tệp từ thư mục `PROCESSED/hourly/` trên Google Drive vào `<repo>/data/PROCESSED/hourly/` và kiểm tra SHA-256. Trên Linux/macOS (phân biệt hoa/thường), lưu ý giữ nguyên chữ hoa `data/PROCESSED/hourly/` cho nguồn hourly TV1, phân biệt với thư mục đầu ra mặc định `data/processed/` của TV2.

3. **Đối chiếu môi trường thư viện chuẩn & điều phối tích hợp (`INT-01`):**
   - Tệp [`requirements.txt`](../requirements.txt) ở gốc repo hợp nhất đủ `25` thư viện cho cả 5 thành viên (bao gồm nhóm `xarray`/`zarr`/`dask`/`aiohttp` của TV1 và nhóm tiền xử lý/mô hình/Streamlit của TV2–TV5), đã kiểm chứng sạch trên **Python `3.13`** (`84/84 pytest PASSED` và CI `.github/workflows/ci.yml`).
   - **Lưu ý tương thích `scikit-learn` trên máy demo `H08`:** Bundle `rain_model_bundle.joblib` của TV4 được niêm phong trên **`Python 3.13.9` + `scikit-learn 1.7.2` + `joblib 1.5.2`**, trong khi `requirements.txt` dùng ràng buộc mở `scikit-learn>=1.5` (cài mới nhận `1.10.0`; TV3 chạy `Python 3.14.7` + `scikit-learn 1.10.0` nhưng Dashboard chỉ đọc CSV/JSON của `H05`, không nạp `.joblib`). Trên máy trình chiếu nạp `H06`, kiểm chứng trực tiếp bằng `python scripts/verify_tv5_handoffs.py --strict-exit-code` và ưu tiên cố định `scikit-learn==1.7.2 joblib==1.5.2` nếu phát sinh cảnh báo lệch phiên bản khi nạp bundle. Chi tiết đầy đủ xem tại [`docs/tv1_report_section.md`](tv1_report_section.md) và [`reports/handoff_receipts/TV1_integration_and_handoff_tracker.md`](../reports/handoff_receipts/TV1_integration_and_handoff_tracker.md).

---

## Chương 3. Kiểm Định Chất Lượng Dữ Liệu, Tiền Xử Lý Và Phân Tích Khám Phá (EDA)

> **Tác giả chuyên môn:** Thành viên 2 (**TV2** — tích hợp đầy đủ từ [`docs/tv2_report_section.md`](tv2_report_section.md), [`data/PROCESSED/quality_report.json`](../data/PROCESSED/quality_report.json) và [`reports/figures/eda/README.md`](../reports/figures/eda/README.md)).
> **Trạng thái duyệt sau biên tập:** **`[CHỜ TV2 XÁC NHẬN SAU BIÊN TẬP]`**.

### 3.1. Điều chỉnh kỹ thuật thực tế so với đặc tả khung ban đầu
Khi tiếp nhận gói dữ liệu thực tế `era5_hourly_vietnam_63_locations_2010_2024_v1` ở độ phân giải theo giờ trên toàn quốc, TV2 đã chuẩn hóa kiến trúc gói `src/preprocessing/` (7 mô-đun độc lập kèm CLI `scripts/run_preprocessing.py` và bộ kiểm thử `tests/test_preprocessing.py` đạt `22/22 PASS`) theo hướng mở rộng quy mô từ `18` thành phố lên đủ **`63` tỉnh/thành phố**, áp dụng ngưỡng giờ mưa đo được theo chuẩn Tổ chức Khí tượng Thế giới (**WMO**: **`>= 0,1 mm/giờ`**) để lọc bỏ nhiễu mưa phùn của lưới tái phân tích, đồng thời xuất song song bảng chuẩn `weather_daily.parquet` (`22` cột) cùng hai gói đầu vào chuyên biệt cho TV3 (`tv3_clustering/`) và TV4 (`tv4_prediction/`).

### 3.2. Kiểm định chất lượng dữ liệu gốc theo giờ (Data Quality Audit)
Quy trình kiểm định tự động trong `src/preprocessing/validator.py` và `notebooks/01_data_quality.ipynb` (minh họa tại bộ 5 biểu đồ `reports/figures/data_quality/dq01..dq05`) ghi nhận các kết quả định lượng chính xác sau:

1. **Tính đầy đủ và tính duy nhất (`Completeness & Uniqueness` — Hình `dq01_completeness_and_missingness.png`):**
   - Tổng quy mô đầu vào gồm **`15` tệp Parquet theo năm (`2010–2024`)**, tổng cộng **`8.284.248` dòng × `82` cột** (`= 63 địa điểm × 11 năm thường × 8.760 giờ [551.880 dòng/năm] + 63 địa điểm × 4 năm nhuận [2012, 2016, 2020, 2024] × 8.784 giờ [553.392 dòng/năm]`), trải từ `2010-01-01 00:00:00+00:00` đến `2024-12-31 23:00:00+00:00`.
   - Số bản ghi trùng khóa `(location_id, timestamp_utc)`: **`0`**. Pipeline được lập trình dừng ngay trước bước tổng hợp nếu phát hiện bất kỳ khóa trùng, thiếu địa điểm hoặc `Null` ở cột bắt buộc.
   - **`81 / 82` cột** có tỷ lệ thiếu **`0,00%`**. Duy nhất biến tùy chọn `cin_j_kg` (*Convective Inhibition*) thiếu **`3.709.405` dòng (`44,78%`)** — phản ánh đúng bản chất vật lý khi khí quyển không tồn tại lớp ức chế đối lưu; biến này không thuộc `22` cột bắt buộc của `weather_daily.parquet`.
2. **Kiểm tra biên vật lý và nhiễu mưa phùn (`Physical Bounds` — Hình `dq02_rh_anomaly_and_precip_thresholds.png`):**
   - **Độ ẩm tương đối (`relative_humidity_2m_pct`):** Không có giá trị âm (`min = 12,0312%`), nhưng phát hiện **`1.645` bản ghi giờ (`0,02%`)** vượt ngưỡng `100%` với giá trị cực đại **`101,6869%`**, tập trung tại các tỉnh núi cao phía Bắc (Điện Biên `277` giờ, Lào Cai `208` giờ, Lai Châu `170` giờ, Hòa Bình `155` giờ) do sai số làm tròn `float32` khi nội suy áp suất hơi bão hòa trong điều kiện siêu bão hòa nhẹ.
   - **Không âm và miền giá trị hợp lệ:** `total_precipitation_mm`, `wind_speed_10m_ms`, `total_cloud_cover_fraction`, `wind_direction_10m_deg` đều có `0` giá trị vượt biên âm hoặc sai miền; `0` trường hợp `-0.0` bất thường còn sót.
   - **Cấu trúc cường độ mưa giờ:** Trong `8.284.248` bản ghi giờ, có **`39,61%`** giờ khô hoàn toàn (`0 mm`), **`34,05%` (`2.820.441` giờ)** rơi vào dải mưa phùn nhiễu mô hình `0 < p < 0,1 mm/h` (*ERA5 drizzle bias*), và **`26,34%` (`2.182.239` giờ)** có mưa thực sự đo được `>= 0,1 mm/h`.
3. **Chính sách bảo toàn cực trị khí tượng (`Outlier Policy` — Hình `dq04_outlier_inspection_by_region_season.png`):**
   - Không xóa ngoại lệ máy móc bằng quy tắc IQR hay Z-score. Đối chiếu phân tầng theo `8` vùng × `4` mùa xác nhận các giá trị cực đoan đều ứng với sự kiện thời tiết thực tại Việt Nam: tổng mưa ngày cực đại **`374,60 mm`** tại Quảng Nam ngày `2021-09-12` (đợt mưa bão Trung Bộ); gió cực đại ngày **`66,44 km/h`** tại Hải Phòng ngày `2012-10-28` (bão Sơn Tinh đổ bộ vịnh Bắc Bộ); nhiệt độ trải từ `1,10°C` (vùng núi cao Bắc Bộ mùa Đông) đến `41,35°C` (nắng nóng mùa Hè). Do đó, **`0` bản ghi ngoại lệ bị loại bỏ**.

### 3.3. Quy trình tiền xử lý, chuẩn hóa đơn vị và kiểm chứng hợp đồng ngày
Dữ liệu gốc tại `data/PROCESSED/hourly/` được giữ chỉ đọc tuyệt đối. Pipeline `scripts/run_preprocessing.py` thực thi tuần tự 5 bước:
1. **Gộp liên tục 15 năm & chuyển múi giờ `UTC` → `Asia/Ho_Chi_Minh`:** Nạp nối tiếp 15 tệp trước khi nhóm ngày để không cắt đôi các ngày `01/01` của giai đoạn `2011–2024` tại khung `00:00–06:00 UTC+7`. Khi lọc theo khoảng ngày địa phương `[2010-01-01, 2024-12-31]`, pipeline loại bỏ **`441` dòng** (`= 63 tỉnh × 7 giờ`) tràn sang sáng `2025-01-01`, còn lại **`8.283.807` dòng giờ hợp lệ**. Riêng ngày biên đầu tiên `2010-01-01` có **`17` giờ** (`07:00–23:00` giờ VN) trên mỗi tỉnh, còn toàn bộ `5.478` ngày kế tiếp đều đủ `24` giờ/ngày (xác nhận tại `location_coverage.csv`).
2. **Làm sạch giá trị & đồng bộ đơn vị đo:** Clip `relative_humidity_2m_pct` về đoạn `[0.0, 100.0]`; chuẩn hóa `-0.0` IEEE-754 về `+0.0`; đưa góc gió về `[0, 360)`; đổi tốc độ gió từ `m/s × 3,6 → km/h` và độ che phủ mây từ `0..1 × 100 → %`.
3. **Tổng hợp cấp ngày (`weather_daily.parquet`):** Tính `mean/min/max` nhiệt độ (`°C`), `mean` độ ẩm (`%`), `sum` lượng mưa ngày (`mm`), `count` số giờ mưa `>= 0,1 mm/h` (`precipitation_hours`), `max` tốc độ gió (`km/h`), `mean` khí áp bề mặt (`hPa`), `mean` độ che phủ mây (`%`) và các biến lịch (`month`, `quarter`, `day_of_year`). Đặc biệt, hướng gió trung bình ngày không tính bằng trung bình cộng số học góc độ mà tính từ vector thành phần gió trung bình ngày `(u_mean, v_mean)` theo công thức khí tượng $\text{wind\_direction} = \bmod(\text{degrees}(\text{atan2}(-u_{\text{mean}}, -v_{\text{mean}})), 360)$, kèm cặp biến tuần hoàn `wind_sin` và `wind_cos`.
4. **Kiểm chứng 7 bất biến Data Contract (`dq05_contract_invariants_dashboard.png`):** Bảng `weather_daily.parquet` xuất ra đạt đúng **`345.177` dòng** (`5.479` ngày × `63` tỉnh) × **`22` cột** đúng thứ tự hợp đồng, `0` trùng khóa `(city_id, date)`, `0` giá trị `Null`, thỏa mãn tuyệt đối $T_{\min} \le T_{\text{mean}} \le T_{\max}$ và mọi miền giá trị vật lý.
5. **Xuất hai gói dữ liệu chuyên biệt chống rò rỉ:**
   - **Gói `H02` cho TV3 (`data/processed/tv3_clustering/`):** `city_climate_profiles.parquet`/`.csv` gồm `63` tỉnh × **`22` đặc trưng khí hậu thuần túy** (nhiệt độ TB/min/max, biên độ nhiệt ngày/năm, độ lệch chuẩn nhiệt/mưa, tổng mưa năm, số ngày mưa `>= 1 mm`, số ngày mưa lớn `>= 20 mm`, tỷ lệ mưa 3 tháng ẩm nhất, chỉ số mùa vụ Walsh–Lawler `SI`, số tháng khô `< 60 mm`, độ ẩm, gió TB/cực đại/phân vị 95%, áp suất, mây, bức xạ mặt trời ngày, tổng cột hơi nước `TCWV`), `monthly_climatology.parquet`, và tách riêng `latitude, longitude, elevation, region` sang `city_metadata.csv`.
   - **Gói `H03` cho TV4 (`data/processed/tv4_prediction/`):** `daily_prediction_dataset.parquet` (`345.177` dòng × **`35` cột**, bổ sung `dewpoint_mean`, `dewpoint_depression`, `pressure_msl_mean`, `wind_speed_mean_kmh`, `cape_max`, `tcwv_mean`, `solar_radiation_sum_mj`, `hours_in_day`, `rain_today`, `rain_tomorrow_precip_mm`, `rain_tomorrow` ghép nghiêm ngặt khi ngày kế tiếp đúng bằng `t + 1` trong cùng `city_id`, và cột `split` tham chiếu kèm `split_summary.csv`).

### 3.4. Kết quả Phân tích khám phá dữ liệu khí hậu Việt Nam (EDA)
Bộ 9 biểu đồ tĩnh `reports/figures/eda/eda01..eda09.png` và bản đồ tương tác `vietnam_interactive_weather_map.html` làm sáng tỏ 4 nhóm quy luật cốt lõi:

1. **Cấu trúc không gian & hoàn lưu gió mùa 4 mùa (`eda01_synoptic_weather_maps_4seasons.png`, `eda04_distributions_by_region.png`, `eda05_wind_rose_by_region.png`):**
   - Nhiệt độ trung bình 15 năm toàn quốc đạt **`25,32°C`**, phân hóa mạnh theo vĩ độ và độ cao (`dq03_spatial_grid_and_elevation.png`): cao nhất tại **Tây Ninh (`28,50°C`)** và An Giang (`28,02°C`), thấp nhất tại **Lai Châu (`20,20°C`, độ cao `1.311 m`)** và Lâm Đồng (`20,53°C`, độ cao `1.568 m`). Các vùng Bắc Bộ có phân phối nhiệt độ trải rất rộng (`~10°C–33°C`), trái ngược với dải hẹp ổn định quanh `26°C–30°C` của Đông Nam Bộ và ĐBSCL.
   - Trường khí áp mực biển (`MSLP`) và hoa gió 10m khắc họa sự đảo chiều hoàn lưu đặc trưng: vào **Mùa Đông (`DJF`)**, lưỡi áp cao lục địa phía Bắc (**`~1018–1020 hPa`**, giảm dần về Nam `1010–1012 hPa`) đẩy gió Đông Bắc lạnh xuống Bắc Bộ và Trung Bộ; sang **Mùa Hè (`JJA`)**, vùng áp thấp nóng phía Bắc (**`~1001–1005 hPa`**) hút gió mùa Tây Nam ẩm từ Ấn Độ Dương – vịnh Thái Lan thổi mạnh qua Nam Bộ và Tây Nguyên.
2. **Phân hóa chế độ mưa và hiện tượng lệch pha mùa vụ (`eda02_precipitation_synoptic_map.png`, `eda03_seasonal_cycles_by_region.png`):**
   - Tổng lượng mưa trung bình năm đạt đỉnh tại dải đón gió Bắc – Trung Trung Bộ với **Thừa Thiên Huế (`3.132,9 mm/năm`)** và Quảng Nam (`2.930,4 mm/năm`), cao gấp gần `2,7 lần` vùng khuất gió cực khô tại **Ninh Thuận (`1.179,1 mm/năm`)** và Đắk Lắk (`1.254,2 mm/năm`).
   - Tần suất ngày mưa (`>= 1 mm`) không tỷ lệ thuận đơn giản với tổng lượng mưa: Thanh Hóa thấp nhất (**`147,9 ngày/năm`**), trong khi Hà Giang cao nhất (**`255,6 ngày/năm`**) và Cà Mau đạt `253,4 ngày/năm`.
   - **Độ lệch pha đỉnh mưa theo vĩ độ – địa hình:** Bắc Bộ đạt đỉnh mưa vào **tháng 8** (`362,5–371,3 mm/tháng`), Tây Nguyên & Đông Nam Bộ vào **tháng 9** (`298,4–305,5 mm/tháng`), ĐBSCL vào **tháng 10** (`323,1 mm/tháng`), trong khi **Bắc Trung Bộ vọt lên đỉnh vào tháng 10 (`499,2 mm/tháng`)** và **Duyên hải Nam Trung Bộ lùi hẳn sang tháng 11 (`377,2 mm/tháng`)** dưới tác động cộng hưởng của không khí lạnh Đông Bắc ẩm, bức chắn địa hình Trường Sơn và xoáy thuận nhiệt đới cuối năm. Tương ứng, đỉnh nhiệt độ năm ở Tây Nguyên và Nam Bộ xuất hiện sớm vào **tháng 4** (`25,3°C–29,3°C`, ngay trước mùa mưa Tây Nam), còn Bắc Bộ và Trung Bộ đạt đỉnh vào **tháng 6** (`26,8°C–30,6°C`).
3. **Khảo sát sơ bộ không gian đặc trưng khí hậu cho bài toán phân cụm (`eda07_climate_clustering_preview_pca.png`):**
   - Phép chiếu PCA khám phá của TV2 trên `22` biến khí hậu chuẩn hóa (loại bỏ hoàn toàn tọa độ, độ cao và nhãn vùng) cho thấy 2 trục chính đầu tiên giải thích **`54,78%` tổng phương sai** (`PC1 = 34,02%` gắn với nền nhiệt – biên độ nhiệt năm; `PC2 = 20,76%` gắn với cường độ mưa – bão), xác nhận gói dữ liệu `H02` chứa tín hiệu phân tách vùng khí hậu tự nhiên rất rõ nét.
4. **Cơ sở định lượng cho bài toán dự đoán mưa ngày kế tiếp (`eda06`, `eda08`, `eda09`):**
   - **Phân bố lớp mục tiêu:** Tỷ lệ ngày mưa (`>= 1,0 mm`) trên toàn bộ `345.114` ngày có nhãn giai đoạn `2010–2024` là **`56,62%`**, phân hóa từ `40,51%` (Thanh Hóa) đến `69,97%` (Hà Giang). Theo bảng chia tập thô `split_summary.csv` của TV2, tỷ lệ mưa lần lượt là `train` `56,77%` (`276.129` dòng), `validation` `56,95%` (`45.990` dòng) và `test` `54,23%` (`22.995` dòng).
   - **Các biến dẫn dắt tín hiệu mưa ngày kế tiếp (`eda06_multivariate_correlations_and_rain_drivers.png`):** Tương quan tuyến tính Pearson mạnh nhất với `rain_tomorrow` thuộc về `precipitation_hours` (**`r = +0,5241`**), `relative_humidity_mean` (**`r = +0,4545`**), `tcwv_mean` (**`r = +0,4488`**), `dewpoint_depression` (**`r = -0,4387`**), `cloud_cover_mean` (**`r = +0,4018`**), `precipitation_sum` (`r = +0,3408`) và `pressure_msl_mean` (`r = -0,2749`).
   - **Tính bền vững chuỗi mưa Markov bậc 1 (`eda09_rain_imbalance_and_persistence.png`):** Tính trên toàn tập 15 năm (`2010–2024`), xác suất chuyển trạng thái đạt **`P(Mưa ngày mai | Hôm nay mưa) = 81,51%`** so với **`P(Mưa ngày mai | Hôm nay khô) = 24,14%`** (chênh lệch **`57,37 điểm %`**, gấp `3,38 lần`), chứng minh các đặc trưng trễ `lag` và trượt `rolling` là chìa khóa bắt buộc của mô hình dự báo.
   - **Xu hướng ấm lên & dịch chuyển phân phối (`eda08_interannual_trends_and_splits.png`):** Nhiệt độ trung bình toàn quốc tăng tuyến tính **`+0,51°C / thập kỷ`** (`2010: 25,41°C` → đỉnh `2024: 25,93°C`) và năm `Test 2024` khô hơn trung bình giai đoạn huấn luyện (`54,23%` vs `56,77%`), khẳng định bắt buộc phải chia tập chặt theo thời gian thay vì chia ngẫu nhiên.

### 3.5. Năm giới hạn cố hữu của dữ liệu tái phân tích ERA5 được ghi nhận từ khâu dữ liệu
1. **Độ phân giải lưới `0,25° × 0,25°` (~`27 km`):** Làm trơn địa hình dốc và khiến 3 cặp tỉnh lân cận (Bình Dương–Đồng Nai, Nam Định–Thái Bình, Phú Thọ–Vĩnh Phúc) chia sẻ cùng một ô lưới ERA5 (`60` ô lưới trên `63` tỉnh).
2. **Thiên lệch mưa phùn mô hình (`Model Drizzle Bias`):** Phát sinh mưa rất nhỏ `0 < p < 0,1 mm/h` ở `34,05%` tổng số giờ, có xu hướng ước cao số ngày mưa nhẹ ở vùng núi (như Hà Giang `255,6 ngày/năm`) và làm dịu đỉnh mưa giông đối lưu cục bộ.
3. **Khuyết tự nhiên ở biến ức chế đối lưu `cin_j_kg`:** Thiếu `44,78%` (`3.709.405` giờ) khi không có tầng nghịch nhiệt/ức chế đối lưu.
4. **Hiệu ứng biên múi giờ ngày đầu tiên `2010-01-01`:** Chỉ có `17` giờ (`07:00–23:00` giờ VN) do nguồn gốc cắt từ `00:00 UTC`.
5. **Nhiễu siêu bão hòa nhẹ (`RH > 100%`):** Xuất hiện ở `1.645` giờ vùng núi cao trước khi được chuẩn hóa clip về `100%`.

---

## Chương 4. Khai Phá Phân Cụm Và Diễn Giải Vùng Khí Hậu Việt Nam

> **Tác giả chuyên môn:** Thành viên 3 (**TV3** — tích hợp từ [`docs/tv3_report_section.md`](tv3_report_section.md), gói `H05` tại `models/clustering/` và 4 biểu đồ tại `reports/figures/clustering/`).
> **Trạng thái duyệt:** **`[CHỜ TV4 REVIEW H05 & TV3 XÁC NHẬN SAU BIÊN TẬP]`**.

### 4.1. Cơ sở dữ liệu đầu vào và ranh giới chống ép cụm địa lý (Đã sẵn sàng từ `H02`)
- **Đầu vào chuẩn:** Bảng `city_climate_profiles` (`dataset_version = era5_hourly_vietnam_63_locations_2010_2024_v1`) gồm đúng **`63` địa điểm** và **`22` đặc trưng thống kê khí hậu 15 năm** (nhiệt độ, biên độ nhiệt ngày/năm, tổng lượng mưa, tần suất ngày mưa & mưa lớn, tỷ lệ mưa 3 tháng ẩm nhất, chỉ số mùa vụ Walsh–Lawler `SI`, số tháng khô `< 60 mm`, độ ẩm, tốc độ gió, áp suất, mây, bức xạ mặt trời và cột hơi nước `TCWV`).
- **Kỷ luật không ép cụm theo địa giới:** Các trường `city_id`, `province_name`, `region`, `latitude`, `longitude`, `elevation` trong `city_metadata.csv` bị loại trừ hoàn toàn khỏi ma trận huấn luyện phân cụm; chúng chỉ được phép join hậu kiểm (`validate="one_to_one"` theo `city_id`) sau khi mô hình đã gán nhãn cụm để vẽ bản đồ và đối chiếu địa lý.
- **Tín hiệu tiền khả thi từ EDA của TV2 (`eda07_climate_clustering_preview_pca.png`):** Như đã trình bày tại Chương 3 (Mục 3.4.3), phép chiếu PCA sơ bộ của TV2 trên toàn bộ 22 biến khí hậu chuẩn hóa ghi nhận `PC1 = 34,02%` và `PC2 = 20,76%` (**tổng `54,78%` phương sai**). *(Con số này tính trên toàn bộ 22 biến. PCA trên 17 đặc trưng cuối cùng của TV3 giải thích `55,0%`, xem Mục 4.5.)*

### 4.2. Tuyển chọn đặc trưng và chuẩn hóa

Từ `22` đặc trưng của `H02`, nhóm giữ lại **`17`** và loại `5` biến theo hai quy tắc:

| Đặc trưng bị loại | Lý do | Biến giữ lại thay thế | Tương quan |
|---|---|---|---:|
| `pressure_mean_annual` | Đại diện cho độ cao, gián tiếp đưa địa hình vào mô hình | — | `−0,93` (với độ cao) |
| `temp_min_mean` | Trùng thông tin (`abs(r) >= 0,95`) | `temp_mean_annual` | `0,976` |
| `temp_std_daily` | Trùng thông tin | `temp_annual_range` | `0,999` |
| `wind_speed_mean_annual` | Trùng thông tin | `wind_speed_max_mean` | `0,988` |
| `wind_speed_max_p95` | Trùng thông tin | `wind_speed_max_mean` | `0,972` |

Các đặc trưng còn lại được chuẩn hóa bằng `StandardScaler`. Ba cặp tỉnh dùng chung ô lưới ERA5 có dữ liệu giống hệt nhau, nên bộ chuẩn hóa và mô hình được fit trên **`60` ô lưới duy nhất** rồi mới gán nhãn cho đủ `63` tỉnh. Nhờ vậy không ô lưới nào bị tính hai lần.

### 4.3. So sánh thuật toán và lựa chọn số cụm

K-Means (`n_init = 50`, `random_state = 42`) và Agglomerative Clustering (liên kết Ward) được so sánh với `k = 2..7` trên `60` ô lưới:

| Thuật toán | `k` | Silhouette *(↑)* | Davies–Bouldin *(↓)* | Calinski–Harabasz *(↑)* | Cụm nhỏ nhất (ô lưới) |
|---|---:|---:|---:|---:|---:|
| K-Means | 2 | `0,2709` | `1,4461` | `21,17` | 24 |
| Ward | 2 | `0,2570` | `1,4845` | `19,05` | 23 |
| K-Means | 3 | `0,3262` | `1,2053` | `21,49` | 9 |
| Ward | 3 | `0,3049` | `1,2321` | `19,39` | 7 |
| K-Means | 4 | `0,3585` | `1,0374` | `23,31` | 7 |
| Ward | 4 | `0,3375` | `1,0905` | `21,27` | 7 |
| **K-Means (chọn)** | **5** | **`0,3764`** | **`1,0225`** | **`23,31`** | **6** |
| Ward | 5 | `0,3599` | `1,0269` | `21,76` | 6 |
| K-Means | 6 | `0,3666` | `1,0473` | `22,66` | 4 |
| Ward | 6 | `0,3792` | `1,0461` | `22,63` | 5 |
| K-Means | 7 | `0,3719` | `1,0420` | `20,78` | 3 |
| Ward | 7 | `0,3697` | `0,9458` | `20,87` | 2 |

*Nguồn: `models/clustering/model_comparison.csv`; hình `reports/figures/clustering/clu01_k_selection.png`.*

Nhóm chọn **K-Means với `k = 5`** (`model_version = kmeans_k5_17feat_v1`):
- Trong các mô hình K-Means, `k = 5` có Silhouette cao nhất và Davies–Bouldin thấp nhất; Calinski–Harabasz gần như bằng `k = 4`.
- Xét cả hai thuật toán, Ward `k = 6` có Silhouette nhỉnh hơn (`0,3792`) nhưng kém ở hai chỉ số còn lại. Ward `k = 7` có Davies–Bouldin thấp nhất (`0,9458`) nhưng có cụm chỉ gồm `2` ô lưới, quá nhỏ để diễn giải.
- `k = 5` ổn định (Mục 4.4) và cho các cụm giải thích được về khí hậu (Mục 4.5).

Silhouette `0,3764` cho thấy các cụm chỉ tách biệt ở mức vừa phải, phù hợp với việc khí hậu Việt Nam thay đổi dần theo không gian.

### 4.4. Độ ổn định

Độ ổn định đo bằng ARI (*Adjusted Rand Index*): bằng `1` khi hai cách chia cụm giống hệt nhau, gần `0` khi giống nhau chỉ do ngẫu nhiên.

| Phép kiểm tra (`k = 5`, `60` ô lưới) | ARI |
|---|---:|
| `30` seed khởi tạo khác nhau (thấp nhất) | `1,0000` |
| `200` lần lấy mẫu con `80%` ô lưới (trung bình) | `0,9294` |
| K-Means so với Ward | `0,9143` |
| Giai đoạn `2010–2014` so với toàn kỳ | `0,9137` |
| Giai đoạn `2015–2019` so với toàn kỳ | `0,9643` |
| Giai đoạn `2020–2024` so với toàn kỳ | `0,9637` |
| Trung bình giữa ba cặp giai đoạn (thấp nhất `0,8760`) | `0,8951` |

*Nguồn: `models/clustering/stability.csv`, `period_stability.csv`, `period_pairwise_ari.csv`.*

- Mỗi giai đoạn chỉ có `1–2` trong `63` tỉnh đổi cụm: Khánh Hòa và Ninh Thuận (`2010–2014`), Lạng Sơn (`2015–2019`), Hòa Bình (`2020–2024`).
- Mỗi giai đoạn là một phần của toàn kỳ nên ARI so với toàn kỳ có xu hướng cao; ARI giữa các cặp giai đoạn là thước đo chặt hơn.
- Ba cặp tỉnh trùng ô lưới (Bình Dương–Đồng Nai, Nam Định–Thái Bình, Phú Thọ–Vĩnh Phúc) luôn cùng cụm.

### 4.5. Hồ sơ và diễn giải 5 cụm khí hậu

Cụm được đánh số theo nhiệt độ trung bình năm tăng dần:

| Cụm | Tên | Số tỉnh | Nhiệt độ TB (°C) | Biên độ năm (°C) | Biên độ ngày (°C) | Mưa năm (mm) | Tháng khô |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | Mát ẩm, nhiều ngày mưa | 7 | `21,17` | `11,36` | `6,72` | `2.099` | `1,1` |
| 1 | Ít mưa, biên độ nhiệt ngày lớn | 6 | `23,54` | `6,13` | `8,38` | `1.698` | `4,5` |
| 2 | Biên độ nhiệt năm lớn, ít nắng | 19 | `24,50` | `13,12` | `5,71` | `1.930` | `3,7` |
| 3 | Mưa nhiều, không có tháng khô | 9 | `25,99` | `8,60` | `4,68` | `2.523` | `0,0` |
| 4 | Nóng quanh năm, nhiều nắng | 22 | `27,56` | `3,04` | `5,86` | `1.996` | `3,2` |

*Nguồn: `models/clustering/cluster_profiles.csv`; hình `clu03_map.png` (bản đồ) và `clu04_profiles.png` (hồ sơ chuẩn hóa).*

- **Cụm 0:** `6` tỉnh miền núi phía Bắc (Bắc Kạn, Cao Bằng, Hà Giang, Lai Châu, Lào Cai, Lạng Sơn) và Lâm Đồng. Mát nhất, `234` ngày mưa/năm.
- **Cụm 1:** `4` tỉnh Tây Nguyên (Gia Lai, Kon Tum, Đắk Lắk, Đắk Nông) cùng Điện Biên và Sơn La. Mưa ít nhất, mùa khô dài nhất.
- **Cụm 2:** toàn bộ Đồng bằng sông Hồng, phần còn lại của miền núi và trung du Bắc Bộ, Thanh Hóa và Nghệ An. Mùa đông lạnh rõ nhất.
- **Cụm 3:** dải ven biển từ Hà Tĩnh đến Phú Yên. Mưa nhiều nhất, không có tháng nào dưới `60 mm`.
- **Cụm 4:** toàn bộ Đông Nam Bộ và ĐBSCL (`19` tỉnh) cùng Khánh Hòa, Ninh Thuận, Bình Thuận. Nóng nhất, biên độ năm nhỏ nhất.

**So với 8 vùng hành chính**, mức trùng khớp là `ARI = 0,415`. Mô hình tìm lại được các vùng lớn như Đồng bằng sông Hồng, Đông Nam Bộ và ĐBSCL, nhưng cũng gộp Tây Nguyên với một phần Tây Bắc và tách đôi Bắc Trung Bộ, Duyên hải Nam Trung Bộ.

**Tỉnh chuyển tiếp:** Lạng Sơn (Silhouette `−0,071`) và Đắk Nông (`−0,021`) nằm giữa hai cụm. Lâm Đồng giống cụm 0 về độ mát và ẩm nhưng biên độ nhiệt năm chỉ `3,7°C`.

PCA trên `17` đặc trưng (`clu02_pca.png`) giải thích `55,0%` phương sai (`PC1 = 30,9%`, `PC2 = 24,1%`) và chỉ dùng để trực quan hóa.

### 4.6. Giới hạn của phần phân cụm

1. Các cụm chỉ tách biệt vừa phải và kết quả phụ thuộc bộ đặc trưng được chọn.
2. Các đặc trưng không cho biết mưa đạt đỉnh vào tháng nào, nên chưa tách riêng được mùa mưa Thu–Đông của miền Trung.
3. Mỗi giai đoạn kiểm tra chỉ có `5` năm, nên các đặc trưng dao động giữa các năm nhiễu hơn toàn kỳ.
4. Tên cụm do nhóm đặt theo đặc trưng nổi bật, không phải phân loại khí hậu chuẩn như Köppen.

---

## Chương 5. Mô Hình Hóa Dự Đoán Mưa Ngày Kế Tiếp Và Niêm Phong Holdout

> **Tác giả chuyên môn:** Thành viên 4 (**TV4** — tích hợp đầy đủ từ [`docs/tv4_report_section.md`](tv4_report_section.md) và bộ 6 biểu đồ tại `reports/figures/prediction/`).
> **Trạng thái duyệt sau biên tập:** **`[CHỜ TV4 XÁC NHẬN SAU BIÊN TẬP]`**.

### 5.1. Định nghĩa nhãn nghiêm ngặt, quy ước mốc giờ `valid_time` và chia tập chống rò rỉ

#### 5.1.1. Nhãn mục tiêu `rain_tomorrow` và kiểm soát liên tục lịch hai tầng
Tại mỗi tỉnh `city_id` và ngày quan sát `obs_date = t`, bài toán dự đoán biến nhị phân `rain_tomorrow` (kiểu `Int8`):
$$\text{rain\_tomorrow}(c, t) = \mathbb{I}\big[\text{precipitation\_sum}(c, t + 1\text{ ngày}) \ge 1,0\text{ mm}\big]$$
Để ngăn chặn lỗi phép dịch dòng `shift(-1)` thông thường vô tình ghép ngày `t` với `t + 2` nếu chuỗi lịch bị khuyết ngày ở giữa, TV4 triển khai hai lớp bảo vệ: (1) `validate_input_continuity(..., strict=True)` kiểm tra liên tục từng ngày cho cả `63` tỉnh và dừng ngay bằng `ValueError` nếu có khoảng cách khác `1` ngày; (2) `build_strict_next_day_label` ghép theo khóa lịch tường minh `(city_id, obs_date + 1 ngày)`, gán `<NA>` cho ngày cuối chuỗi (`2024-12-31`). Kiểm chứng trên snapshot `v1` xác nhận `63/63` tỉnh đủ `5.479` ngày (`345.177` dòng), `0` khoảng trống lịch, `0` sai lệch nhãn và đúng `63` dòng `<NA>` tại ngày `2024-12-31`.

#### 5.1.2. Quy ước mốc giờ tích lũy `23:00` giờ Việt Nam và phân tích độ nhạy `-1h`
Trên snapshot `v1`, các tệp ERA5 hourly giữ nguyên mốc `valid_time` gốc (chưa dịch `-1h`), trong đó hai biến tích lũy `total_precipitation_mm` (`tp`) và `solar_radiation_sum_mj` (`ssrd`) biểu diễn lượng tích lũy **kết thúc tại `valid_time` (`ending at valid_time`)**. Hệ quả là một ngày quan sát `t` trong dữ liệu ngày bao phủ khung **`23:00(t - 1) → 23:00(t)`** và **khép sổ hoàn toàn tại `23:00` giờ Việt Nam ngày `t`**, tách biệt tuyệt đối, không chồng lấn một phút nào với khung của ngày mục tiêu `t + 1` (`23:00(t) → 23:00(t + 1)`). Nhờ vậy, bức xạ mặt trời `ssrd` của ngày `t` đã hoàn tất lúc `23:00(t)` và hoàn toàn hợp lệ trong bộ đặc trưng `EXTENDED`. Kiểm tra độ nhạy bổ sung trên tập `train` (`276.003` ngày) cho thấy nếu dịch `-1h` về ngày lịch tròn `00:00–24:00` thì chỉ có **`2.402` ngày (`0,8703%`)** đổi nhãn; toàn bộ dự án giữ nguyên quy ước snapshot `v1` để đồng bộ tuyệt đối giữa TV2–TV5.

#### 5.1.3. Chia tập chặt theo thời gian & đối chiếu với `split_summary.csv` của TV2
Không dùng random split hay K-fold xáo trộn thời gian. Từ cột `split` thô theo năm lịch của TV2 (`split_summary.csv`: `train` `276.129`, `validation` `45.990`, `test` `22.995`), TV4 kiến tạo các tập **`model-ready`** bằng cách cắt bỏ mọi ngày biên có nhãn `t + 1` vắt sang tập kế tiếp và loại 8 ngày đầu năm 2010 để lập cửa sổ lịch sử 24 giờ đầy đủ:

| Tập dữ liệu (`TV4`) | Khoảng `obs_date` | Số dòng `model-ready` | Số ngày mưa (`= 1`) | Tỷ lệ mưa | Đối chiếu với `split_summary.csv` của TV2 & Lý do loại trừ | Cohort SHA-256 (16 hex) |
|---|---|---:|---:|---:|---|---|
| **Train (`model_ready_train`)** | `2010-01-09 .. 2021-12-30` | **`275.562`** | `156.591` | **`56,83%`** | Giảm **`567` dòng** so với `276.129` của TV2: bỏ **`504` dòng** `2010-01-01..2010-01-08` (`8 × 63`, do ngày `2010-01-01` chỉ có 17h và cần 8 ngày đủ 24h cho `lag7`/`rolling7` sau `shift(1)`) + bỏ **`63` dòng** `2021-12-31` (nhãn rơi vào `2022-01-01` của `Validation`). | `b5f6eb6355db0a92` |
| **Validation (`model_ready_val`)** | `2022-01-01 .. 2023-12-30` | **`45.927`** | `26.179` | **`57,00%`** | Giảm **`63` dòng** so với `45.990` của TV2: bỏ **`63` dòng** `2023-12-31` (nhãn rơi vào `2024-01-01` thuộc `Test Holdout`); cửa sổ lịch sử đầu năm 2022 lấy hợp lệ từ cuối 2021. | `edde97c70564fda6` |
| **Test Holdout (`model_ready_test`)** | `2024-01-01 .. 2024-12-30` | **`22.995`** | `12.470` | **`54,23%`** | Khớp đúng **`22.995` dòng** của TV2 (`365 ngày × 63 tỉnh`); nạp kèm `504` dòng lịch sử `2023-12-24..2023-12-31` chỉ để tính `lag`/`rolling`, không đưa vào mẫu đánh giá. | `92530407083d5836` |
| **Inference (Ngoại mẫu)** | `2024-12-31` | **`63`** | `<NA>` | — | Không có nhãn thực tế `2025-01-01` trong snapshot `v1`; chỉ dùng minh họa suy luận ngoại mẫu. | `N/A` |

> **Xác suất Markov tính lại sạch trên `train-only`:** Khác với thống kê mô tả toàn kỳ 2010–2024 của TV2 (`81,51%` vs `24,14%`, chênh `57,37 điểm %`), khi tính lại **chỉ trên `model_ready_train` (`275.562` dòng, cô lập hoàn toàn `2022–2024`)**, xác suất chuyển trạng thái đạt **`P(Mưa ngày mai | Hôm nay mưa) = 81,31%`** và **`P(Mưa ngày mai | Hôm nay khô) = 24,60%`** (chênh lệch **`56,71 điểm %`**).

### 5.2. Kỹ nghệ đặc trưng chống rò rỉ (`CORE` 50 biến & `EXTENDED` 75 biến)
Ma trận đặc trưng được kiểm soát bằng danh sách cho phép có thứ tự cố định (*ordered allow-list*) và ép kiểu `float64`. Mọi cột nhãn/rò rỉ (`rain_tomorrow`, `rain_tomorrow_precip_mm`), cột chia tập (`split`), định danh (`city_id`, `obs_date`, `target_date`, `dataset_version`) và nhãn vùng (`region`) đều bị cấm tuyệt đối. Mọi phép trượt tổng/trung bình `rolling` đều gọi **`shift(1)` bên trong từng tỉnh** trước khi tính cửa sổ `3` và `7` ngày:
- **Bộ `CORE` (`50` biến):** Gồm `7` biến địa lý & lịch tuần hoàn (`latitude`, `longitude`, `elevation`, `month`, `quarter`, `doy_sin`, `doy_cos`); `13` biến trạng thái ngày `t` (`temperature_mean/min/max`, `relative_humidity_mean`, `precipitation_sum`, `precipitation_hours`, `wind_speed_max`, `wind_sin`, `wind_cos`, `pressure_mean`, `cloud_cover_mean`, `rain_today`, `diurnal_temp_range`); `22` biến trễ (`lag 1, 2, 3, 7` cho mưa, giờ mưa, ẩm, nhiệt, áp suất + `lag 1` cho mây và `rain_today`); và `8` biến trượt `shift(1)` (`roll_sum_{3,7}` và `roll_mean_{3,7}` cho lượng mưa; `roll_mean_{3,7}` cho độ ẩm và nhiệt độ).
- **Bộ `EXTENDED` (`75` biến = `50 CORE` + `25 EXTENDED-only`, `feature_names_sha256 = 3fa41c4b757d8de3...`):** Bổ sung `7` biến synoptic và nhiệt động lực khí quyển ngày `t` (`dewpoint_mean`, `dewpoint_depression`, `pressure_msl_mean`, `wind_speed_mean_kmh`, `cape_max`, `tcwv_mean`, `solar_radiation_sum_mj`), `12` biến trễ `lag 1, 2, 3, 7` và `6` biến trượt `shift(1)` (`3, 7` ngày) của bộ ba tín hiệu ẩm – áp mạnh nhất (`dewpoint_depression`, `tcwv_mean`, `pressure_msl_mean`).
- **Quy tắc tiền xử lý không điền khuyết:** Không sử dụng `SimpleImputer`; mọi dòng có `NaN` hoặc `±Inf` đều bị từ chối ngay bằng `ValueError`. `Logistic Regression` dùng `StandardScaler()` fit duy nhất trên `model_ready_train`; `Decision Tree` và `Random Forest` dùng `FunctionTransformer(validate=False)` giữ nguyên `float64`.

### 5.3. Thực nghiệm 3 Baseline, lưới 88 cấu hình và khóa ngưỡng trên `Validation`
Trong Pha 1 (`--stage dev`, chặn đọc mọi dữ liệu `>= 2024-01-01` ngay từ tầng I/O), `3` mô hình cơ sở và **`88` cấu hình học máy** (`random_seed = 42`: `16` Logistic Regression, `48` Decision Tree, `24` Random Forest) được huấn luyện trên `model_ready_train` (`275.562` dòng) và đánh giá trên `model_ready_val` (`45.927` dòng):

| Nhóm / Mã ứng viên tiêu biểu | Họ mô hình & Bộ biến | Ngưỡng `Val` | `Val PR-AUC` | `Val ROC-AUC` | `Val Brier` *(↓)* | `Val F1 (0,50)` | `Val F1 (opt)` |
|---|---|---:|---:|---:|---:|---:|---:|
| `BL-1 Majority` (luôn dự đoán mưa) | Baseline lớp đa số | `0,50` | `0,5700` | `0,5000` | `0,4300` | `0,7261` | — |
| `BL-2 Prior` (`756` ô `city_id × month`) | Baseline tần suất lịch sử | `0,50` / `0,42` | `0,8486` | `0,8092` | `0,1762` | `0,7698` | `0,7801` |
| `BL-3 Persistence` (`rain_today`) | Baseline quán tính ngày `t` | `0,50` | `0,7773` | `0,7932` | `0,1609` | `0,8221` | — |
| `core__dt__d_10__leaf_100__cw_none` | Decision Tree — `CORE` (50) | `0,43` | `0,898874` | `0,879315` | `0,138483` | `0,831311` | `0,832458` |
| `extended__dt__d_10__leaf_100__cw_balanced` | Decision Tree — `EXTENDED` (75) | `0,35` | `0,898161` | `0,879748` | `0,139331` | `0,825399` | `0,835391` |
| `core__lr__c_1__cw_balanced` | Logistic Regression — `CORE` (50) | `0,39` | `0,908298` | `0,886241` | `0,135887` | `0,827431` | `0,836580` |
| `extended__lr__c_1__cw_balanced` | Logistic Regression — `EXTENDED` (75) | `0,36` | `0,911321` | `0,890277` | `0,133492` | `0,830502` | `0,839627` |
| `core__rf__n_120__d_18__leaf_20__cw_none` | Random Forest — `CORE` (50) | `0,46` | `0,914145` | `0,893632` | `0,130070` | `0,840553` | `0,841877` |
| **`extended__rf__n_120__d_18__leaf_20__cw_none`** | **Random Forest — `EXTENDED` (75)** | **`0,46`** | **`0,915923`** | **`0,896196`** | **`0,128687`** | **`0,842670`** | **`0,844413`** |

- **Quy tắc chọn mô hình tất định (`select_best_candidate`):** Sử dụng hai vòng lọc dung sai nghiêm ngặt `ap_tol = 0,002` (còn `8` ứng viên RF: `1 CORE` + `7 EXTENDED`) và `roc_tol = 0,002` (loại `core__rf` do kém `0,002564 >= 0,002` trên `Val ROC-AUC`, còn `7` ứng viên `EXTENDED` RF), sau đó phá hòa bằng `8` khóa từ điển và phân định ở khóa `-val_pr_auc` (`pool_2_tie_break:val_pr_auc`). Ứng viên thắng cuộc là **`extended__rf__n_120__d_18__leaf_20__cw_none`** (`n_estimators=120, max_depth=18, min_samples_leaf=20, max_features="sqrt", class_weight=None`, `1.017.752` nút; đóng gói nén `joblib compress=3` dung lượng **`24,992 MiB` / `26.206.189 B`**).
- **Khóa ngưỡng quyết định (`reports/figures/prediction/val_pr_and_threshold_sweep.png`):** Quét `91` ngưỡng từ `0,05` đến `0,95` (bước `0,01`) trên `Validation` xác định đỉnh `Val F1 = 0,844413` tại **`threshold = 0,46`** (`Val Recall = 0,875282`, `Val Precision = 0,815648`, `Val Accuracy = 0,816143`; ma trận nhầm lẫn `Val`: `TN = 14.569, FP = 5.179, FN = 3.265, TP = 22.914`). Lựa chọn này được khóa cứng vào `locked_selection.json` (`lock_id = lock-tv4-extended__rf__n_120__d_18__leaf_20__cw_none-20261207-v1`) trước khi mở Holdout.

### 5.4. Kết quả đánh giá Holdout `Test 2024` (Chấm 1 lần duy nhất)
Tập Holdout **`Test 2024` (`22.995` dòng, `2024-01-01..2024-12-30`, `12.470` ngày mưa = `54,23%`)** được chấm **đúng một lần duy nhất**, ghi biên nhận bất biến `test_eval_receipt__5801293fb62addc47bd597f9de4f49a3.json` (minh họa tại `test_confusion_and_baseline_comparison.png`, `test_pr_roc_curves.png`, `test_calibration_and_prob_dist.png` và `test_season_region_60grid.png`):

#### 5.4.1. Đối sánh tổng thể với 3 Baseline trên `Test 2024` (`n = 22.995`)

| Mô hình đánh giá trên `Test 2024` | Ngưỡng | `PR-AUC` | `ROC-AUC` | `F1` | `Precision` | `Recall` | `Accuracy` | `Brier` *(↓)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Final RF (EXTENDED, 75 biến)`** | **`0,46`** | **`0,9201`** *(0,920062)* | **`0,9135`** *(0,913458)* | **`0,8488`** *(0,848793)* | `0,8173` *(0,817345)* | `0,8828` *(0,882759)* | **`0,8294`** *(0,829441)* | **`0,1186`** *(0,118576)* |
| `BL-3 Persistence` (`rain_today`) | `0,50` | `0,7786` | `0,8118` | `0,8277` | **`0,8279`** | `0,8276` | `0,8132` | `0,1526` |
| `BL-2 Prior` (`city×month`, mặc định) | `0,50` | `0,8467` | `0,8334` | `0,7825` | `0,7687` | `0,7968` | `0,7598` | `0,1664` |
| `BL-2 Prior` (`city×month`, val opt) | `0,42` | `0,8467` | `0,8334` | `0,7751` | `0,6975` | `0,8721` | `0,7255` | `0,1664` |
| `BL-1 Majority` (luôn dự đoán mưa) | `0,50` | `0,5423` | `0,5000` | `0,7032` | `0,5423` | **`1,0000`** | `0,5423` | `0,4577` |

- **Đánh giá trung thực theo từng chỉ số:** `Final RF` vượt cả 3 baseline trên **5 chỉ số tổng hợp và hiệu chỉnh xác suất**: **`+0,0734 PR-AUC`** và **`+0,0801 ROC-AUC`** so với baseline xếp hạng mạnh nhất (`BL-2 Prior`); **`+0,0211 F1`**, **`+0,0163 Accuracy`** và giảm **`−0,0340 Brier`** so với baseline phân loại mạnh nhất (`BL-3 Persistence`). Đổi lại, do ngưỡng `0,46` được tối ưu hóa cho `F1` (ưu tiên giảm bỏ sót ngày mưa), **`Precision` của `Final RF` (`0,8173`) thấp hơn nhẹ so với `BL-3 Persistence` (`0,8279`, chênh `−0,0105`)** và **`Recall` (`0,8828`) thấp hơn mức tầm thường `1,0000` của `BL-1 Majority`** (vốn đánh đổi bằng `Precision` chỉ `0,5423`).
- **Ma trận nhầm lẫn & Hiệu chỉnh xác suất:** `TN = 8.065` (`76,63%` ngày khô đúng), `FP = 2.460` (`23,37%` báo động giả), `FN = 1.462` (`11,72%` bỏ sót mưa), `TP = 11.008` (`88,28%` ngày mưa đúng). Xác suất dự báo có độ hiệu chỉnh rất tốt với **`ECE (10 bins) = 0,0291`** (`0,029141`).
- **Ổn định từ `Validation` sang `Test 2024`:** Dù tỷ lệ ngày mưa năm 2024 giảm `−2,77 điểm %` (`57,00%` → `54,23%`), cả 7 chỉ số của mô hình trên `Test 2024` đều giữ vững và cao hơn nhẹ so với `Validation` (`PR-AUC +0,0041`, `ROC-AUC +0,0173`, `F1 +0,0044`, `Brier −0,0101`), xác nhận chưa xuất hiện suy giảm tổng quát hóa sang năm 2024.

#### 5.4.2. Phân rã hiệu năng theo 4 mùa (`target_date`), 8 vùng khí hậu, 63 tỉnh và độ nhạy 60 ô lưới
- **Theo 4 mùa (`metrics_by_season.csv`):** Mô hình đạt đỉnh trong mùa mưa Hè **`JJA`** (`n = 5.796`, mưa `79,55%`, **`F1 = 0,9015`**, `PR-AUC = 0,9491`) và mùa Thu **`SON`** (`n = 5.733`, mưa `64,00%`, **`F1 = 0,8741`**, `PR-AUC = 0,9418`); giảm hơn vào mùa Xuân chuyển mùa **`MAM`** (`n = 5.796`, mưa `39,01%`, `F1 = 0,7794`, `PR-AUC = 0,8429`) và mùa Đông **`DJF`** (`n = 5.670`, mưa `34,02%`, `F1 = 0,7476`, `PR-AUC = 0,8498`, `ROC-AUC = 0,9134`).
- **Theo 8 vùng khí hậu (`metrics_by_region.csv` — hậu kiểm):** Ba vùng phía Nam và cao nguyên dẫn đầu cả nước: **Đồng bằng sông Cửu Long** (`n = 4.745`, **`F1 = 0,9113`**, `PR-AUC = 0,9530`, `ROC-AUC = 0,9522`, `Brier = 0,0805`), **Đông Nam Bộ** (`F1 = 0,8861`, `Brier = 0,0940`) và **Tây Nguyên** (`F1 = 0,8844`, `Brier = 0,0892`). Tiếp theo là Đông Bắc Bộ (`F1 = 0,8467`), Tây Bắc Bộ (`F1 = 0,8371`), Duyên hải Nam Trung Bộ (`F1 = 0,8252`); thấp nhất là **Đồng bằng sông Hồng** (`F1 = 0,7861`, `Brier = 0,1439`) và **Bắc Trung Bộ** (`F1 = 0,7797`, `PR-AUC = 0,8664`, `Brier = 0,1593`) nơi giao thoa phức tạp giữa không khí lạnh, địa hình Trường Sơn và nhiễu động nhiệt đới.
- **Theo 63 tỉnh (`metrics_by_city.csv` & Hình `test_city_performance_and_importance.png`):** `F1` trải từ **`0,7352` đến `0,9339`** (trung vị `0,8392`, trung bình `0,8456`); `PR-AUC` từ **`0,8020` đến `0,9685`** (trung vị `0,9188`). Top 5 `F1` gồm Sóc Trăng (`0,9339`), Cà Mau (`0,9289`), Bạc Liêu (`0,9269`), Hà Giang (`0,9163`, đạt `PR-AUC` cao nhất cả nước `0,9685`) và Hậu Giang (`0,9144`); nhóm `F1` thấp nhất gồm Thanh Hóa (`0,7352`), Nghệ An (`0,7385`, `PR-AUC = 0,8020`), Hà Tĩnh (`0,7594`), Ninh Thuận (`0,7614`) và Ninh Bình (`0,7667`).
- **Độ nhạy `60` ô lưới ERA5 (`metrics_60_grids.csv`):** Cả hai phương án khử trùng lặp ô lưới (`sample_weight = 0,5` cho mỗi tỉnh thuộc 3 cặp trùng và `single_representative` với `eff_n = 21.900`, tỷ lệ mưa `54,47%`) đều cho kết quả trùng khít: **`PR-AUC = 0,9210`** (`+0,0009`), **`ROC-AUC = 0,9136`**, **`F1 = 0,8499`** (`+0,0011`), **`Brier = 0,1183`**, với `max_prob_abs_diff = 0,0` giữa hai tỉnh cùng ô lưới — khẳng định việc có 3 cặp tỉnh trùng lưới không làm phồng ảo hiệu năng báo cáo.

### 5.5. Phân tích lỗi chuyên sâu, độ quan trọng đặc trưng và suy luận ngoại mẫu
1. **Dải bất định cận ngưỡng `[0,36, 0,56]`:** Trong tổng số **`3.922 / 22.995` lỗi (`17,06%`)**, `FP` chiếm `62,72%` (`2.460`) và `FN` chiếm `37,28%` (`1.462`). Đặc biệt, dải xác suất **`[0,36, 0,56]`** chỉ chiếm **`12,42%`** tổng số ngày (`2.857` mẫu) nhưng tập trung tới **`32,48%` tổng số lỗi (`1.274 / 3.922` lỗi, tỷ lệ sai `44,59%`)**, trong khi ở hai biên `[0,0, 0,1)` và `[0,9, 1,0]` tỷ lệ lỗi chỉ còn `1,03%` và `3,40%`.
2. **Động học lỗi theo tháng năm 2024:** Tháng `4/2024` (cuối mùa khô, tỷ lệ mưa chỉ `16,77%` = `317/1.890` mẫu) có `F1` thấp nhất (`0,5607`, dù `ROC-AUC` vẫn đạt `0,8656`); hai tháng chuyển mùa đột ngột là tháng `5/2024` (tỷ lệ mưa nhảy từ `16,77%` lên `76,45%`, lỗi `21,40%`) và tháng `11/2024` (mưa giảm từ `67,74%` xuống `39,58%`, lỗi `22,80%`) có tỷ lệ lỗi tổng cao nhất; ngược lại tháng `7/2024` (`F1 = 0,9242`, lỗi `13,31%`) và tháng `9/2024` (`F1 = 0,9268`, lỗi `13,02%`) đạt độ chính xác cao nhất.
3. **Đóng góp của nhóm biến mở rộng (`Gini Importance`):** `50` biến `CORE` đóng góp **`76,03%`** và `25` biến `EXTENDED-only` đóng góp **`23,97%`** (`7/20` biến dẫn đầu là biến mở rộng). Top 10 đặc trưng gồm: `precipitation_sum` (`0,1616`), `rain_today` (`0,1107`), `precipitation_hours` (`0,0962`), `relative_humidity_mean` (`0,0426`), **`dewpoint_depression` (`0,0375` — mở rộng)**, `precipitation_sum_lag1` (`0,0324`), **`tcwv_mean` (`0,0317` — mở rộng)**, `precipitation_sum_roll_sum_7` (`0,0247`), `precipitation_sum_roll_mean_7` (`0,0207`) và `precipitation_hours_lag1` (`0,0204`).
4. **Minh họa suy luận ngoại mẫu `2024-12-31 → 2025-01-01`:** Áp dụng `predict_rain` trên `inference_2024_12_31_features.parquet` (`63` tỉnh, không có cột nhãn) cho kết quả **`16 / 63` tỉnh được dự báo mưa** (`prob_rain ∈ [0,0492, 0,9740]`), trong đó **`12 / 16` tỉnh tập trung dọc miền Trung** (`8/8` tỉnh Duyên hải Nam Trung Bộ và `4` tỉnh Nam Bắc Trung Bộ: Hà Tĩnh, Quảng Bình, Quảng Trị, Thừa Thiên Huế; cao nhất Phú Yên `0,9740`, Bình Định `0,9599`, Thừa Thiên Huế `0,9241`), kèm `2` tỉnh Tây Nguyên, `1` tỉnh Tây Bắc Bộ (Lào Cai) và `1` tỉnh ĐBSCL (Bến Tre); trong khi Đông Bắc Bộ và ĐB sông Hồng rất khô (Hải Phòng `0,0492`, Quảng Ninh `0,0519`, Lạng Sơn `0,0558`). Đây là minh họa vận hành suy luận ngoại mẫu, không dùng làm chỉ số độ chính xác.

---

## Chương 6. Thiết Kế Dashboard Tích Hợp Và Quy Trình Vận Hành Offline

> **Tác giả chuyên môn:** Thành viên 5 (**TV5** — tổng hợp từ báo cáo chi tiết tại [`docs/tv5_report_section.md`](tv5_report_section.md)).

### 6.1. Kiến trúc phân tầng chỉ đọc và luồng 5 trang nghiệp vụ
Ứng dụng Streamlit Dashboard được tổ chức thành 5 mô-đun tách biệt trong `app/` (`config.py`, `contracts.py`, `ui_components.py`, `mock_fixtures.py`, `streamlit_app.py`) kết hợp công cụ kiểm nhận độc lập `scripts/verify_tv5_handoffs.py`. Hệ thống trình bày xuyên suốt 5 trang:
1. **Trang 1 — Tổng quan & Kiểm định chất lượng:** Hiển thị bảng kiểm nhận hợp đồng trực tiếp của các gói `H04–H06`, KPI toàn bộ chuỗi `2010–2024` (`63` tỉnh / `60` ô lưới, `8.284.248` dòng giờ → `345.177` dòng ngày), tóm tắt `quality_report.json` và bộ 5 hình kiểm định `dq01..dq05`.
2. **Trang 2 — Khám phá dữ liệu khí tượng (EDA):** Cung cấp bộ lọc theo vùng, tỉnh/thành (gắn nhãn rõ tỉnh trùng lưới ERA5), khoảng thời gian/mùa/tháng với từ điển đơn vị chuẩn (`°C`, `mm`, `giờ`, `%`, `km/h`, `hPa`), kèm 9 biểu đồ `eda01..eda09` và bản đồ tương tác HTML toàn quốc.
3. **Trang 3 — Phân cụm vùng khí hậu Việt Nam:** Join `one_to_one` theo `city_id` giữa danh mục `63` tỉnh/GeoJSON và gói `H05` (`cluster_assignments.csv`, `cluster_profiles.csv`, `metrics.json`) mà **tuyệt đối không gọi thuật toán fit lại clustering**. Khi chưa nhận `H05`, trang hiển thị tường minh trạng thái `BLOCKED (H05 — Chủ gói: TV3)` và chỉ giới thiệu `eda07` như preview EDA của TV2.
4. **Trang 4 — Dự đoán mưa ngày kế tiếp (`t + 1`):** Tích hợp trực tiếp API chính thức của TV4 (`load_model_bundle`, `verify_bundle_matches_metrics`, `build_single_city_inference_row` trên đúng cửa sổ `8` ngày lịch sử đã tước bỏ cột nhãn, và `predict_rain`) cho cả suy luận đơn tỉnh lẫn suy luận loạt `63` tỉnh ngày `2024-12-31 → 2025-01-01`.
5. **Trang 5 — Hiệu năng Holdout & Giới hạn mô hình:** Trình bày đầy đủ bảng đối sánh `Final RF` với 3 Baseline trên `Test 2024`, phân rã 4 mùa / 8 vùng / 63 tỉnh / 60 ô lưới, phân tích dải bất định `[0,36, 0,56]`, bộ 6 hình `reports/figures/prediction/*.png` và 6 giới hạn sử dụng.

### 6.2. Chốt chặn bảo vệ hợp đồng dữ liệu và truyền thông rủi ro trên giao diện
- **Cơ chế cache nhạy phiên bản & vân tay tệp:** Mọi hàm đọc dữ liệu/mô hình được gắn khóa `file_fingerprint(path) = (resolved_path, mtime_ns, size_bytes)`, đảm bảo tự động làm mới ngay khi thành viên cập nhật tệp bàn giao mới và giữ tốc độ chuyển trang **`< 3 giây`** sau lần nạp đầu.
- **Cấu hình đường dẫn ngoài repo không sửa tệp niêm phong:** Hỗ trợ truyền đường dẫn gói nặng (`--processed-dir`, `--clustering-dir`, `--prediction-dir`, `--prediction-dataset-path` hoặc biến môi trường `TV5_*`) để nạp trực tiếp bộ artifact `../_work_data/models/prediction/` mà không bao giờ chỉnh sửa `locked_selection.json` hay biên nhận Holdout gốc của TV4.
- **Phân tách `READY` / `BLOCKED` / `[MOCK]`:** Thiếu hoặc sai phiên bản bất kỳ gói nào sẽ báo `BLOCKED` đúng chủ sở hữu gói (`TV1–TV4`), không âm thầm fallback; chế độ khung kiểm thử `[MOCK]` chỉ mở khi bật thủ công và luôn gắn biểu ngữ cảnh báo `DO_NOT_REPORT`.
- **Năm chuẩn mực truyền thông khí tượng:** (1) Mọi bản đồ thể hiện đầy đủ chủ quyền **Quần đảo Hoàng Sa và Quần đảo Trường Sa** từ GeoJSON cục bộ; (2) Phân biệt rõ `obs_date` (khép sổ `23:00` VN) với `target_date` (`t + 1`); (3) Hộp cảnh báo bắt buộc cho suy luận ngoại mẫu `2024-12-31 → 2025-01-01` không có nhãn; (4) Thanh xác suất kèm cảnh báo vàng khi `prob_rain ∈ [0,36, 0,56]` (vùng chứa `32,48%` tổng lỗi); (5) Chú thích tự động khi chọn tỉnh thuộc 3 cặp trùng ô lưới ERA5.

---

## Chương 7. Thảo Luận Tổng Hợp, Giới Hạn Nghiên Cứu, Kết Luận Và Hướng Phát Triển

### 7.1. Sự gắn kết khoa học giữa các chặng khai phá dữ liệu
Nhìn xuyên suốt từ kiểm định dữ liệu thô đến mô hình hóa và trực quan hóa, các phát hiện ở từng chặng củng cố chặt chẽ cho nhau:
1. **Từ kiểm định vật lý ERA5 đến định nghĩa đặc trưng sạch:** Quyết định áp ngưỡng giờ mưa đo được `>= 0,1 mm/giờ` của TV2 (loại bỏ `34,05%` giờ mưa phùn nhiễu mô hình) đã giúp biến `precipitation_hours` trở thành biến đơn lẻ có tương quan tuyến tính mạnh nhất với mưa ngày kế tiếp (`r = +0,5241`) và đứng thứ ba toàn mô hình về độ quan trọng Gini (`0,0962`) ở chặng TV4.
2. **Từ hoàn lưu gió mùa & lệch pha mùa vụ đến hiệu năng mô hình theo vùng/mùa:** Quy luật phân tách hai mùa mưa – khô dứt khoát dưới gió mùa Tây Nam tại Nam Bộ và Tây Nguyên (Chương 3) giải thích trực tiếp vì sao Random Forest đạt hiệu năng cao nhất trên `Test 2024` tại ĐBSCL (`F1 = 0,9113`), Đông Nam Bộ (`0,8861`) và Tây Nguyên (`0,8844`), trong khi vùng giao tranh phức tạp giữa không khí lạnh Đông Bắc, địa hình Trường Sơn và nhiễu động nhiệt đới tại Bắc Trung Bộ (`F1 = 0,7797`) và các tháng chuyển mùa (`4–5/2024` và `11/2024`) là nơi tập trung sai số cao nhất.
3. **Giá trị thực chất của các biến nhiệt động lực khí quyển mở rộng (`EXTENDED`):** Việc bổ sung `dewpoint_depression`, `tcwv_mean`, `pressure_msl_mean`, `cape_max` cùng chuỗi trễ/trượt của chúng (đóng góp `23,97%` tổng Gini importance) giúp mô hình nắm bắt trạng thái gần bão hòa của cột khí quyển, vượt qua giới hạn của baseline *Persistence* thuần túy (`+0,0211 F1`, `+0,1415 PR-AUC`, giảm `−0,0340 Brier` trên `Test 2024`).

### 7.2. Tổng hợp các giới hạn của nghiên cứu
1. **Giới hạn độ phân giải lưới tái phân tích (`0,25° × 0,25°`, `60` ô lưới / `63` tỉnh) và thiên lệch mưa phùn:** ERA5 làm trơn địa hình phức tạp, làm trùng dữ liệu của 3 cặp tỉnh lân cận, có xu hướng ước cao tần suất mưa nhẹ vùng núi và làm dịu cực trị mưa giông đối lưu quy mô nhỏ so với quan trắc trạm vũ lượng mặt đất.
2. **Suy giảm độ chính xác tại vùng giao mùa và Bắc Trung Bộ:** Tại ngưỡng cố định toàn quốc `threshold = 0,46`, mô hình nhạy với báo động giả (`FP`) vào cuối mùa khô (tháng `4/2024`, `F1 = 0,5607`) và tại vùng Bắc Trung Bộ (`F1 = 0,7797`), đồng thời `Precision` tổng thể thấp hơn nhẹ so với `BL-3 Persistence` (`0,8173` vs `0,8279`).
3. **Vùng bất định cận ngưỡng `[0,36, 0,56]`:** Chiếm `12,42%` số ngày nhưng tập trung `32,48%` tổng số lỗi phân loại nhị phân.
4. **Giới hạn diễn giải nhân quả và đánh giá một năm Holdout:** Độ quan trọng `Gini` có hiện tượng chia sẻ trọng số giữa các biến trượt tương quan cao; kết quả Holdout trên một năm `2024` xác nhận mô hình vận hành tốt trên năm kiểm tra độc lập nhưng chưa thay thế kiểm định nhiều chu kỳ ENSO khác nhau.
5. **Hạng mục đang chờ đồng bộ cuối cùng:** Báo cáo đã tích hợp nội dung của cả Chương 2 (TV1), Chương 3 (TV2), Chương 4 (TV3) và Chương 5 (TV4). Còn chờ TV4 review gói `H05` và các tác giả ký xác nhận để chốt cổng `G5 Final Submission`.

### 7.3. Kết luận và hướng phát triển
Đề tài đã thiết lập thành công một quy trình Data Mining chuẩn mực trên `15` năm dữ liệu khí tượng toàn quốc (`2010–2024`): từ kiểm định chất lượng `8,28 triệu` bản ghi giờ, chuẩn hóa hợp đồng dữ liệu ngày `345.177 × 22`, khám phá toàn diện cấu trúc hoàn lưu – mùa vụ Việt Nam, xây dựng mô hình dự đoán mưa ngày kế tiếp tuân thủ kỷ luật chống rò rỉ và niêm phong Holdout nghiêm ngặt (`PR-AUC = 0,9201`, `F1 = 0,8488`), đến triển khai Dashboard Streamlit 5 trang chạy hoàn toàn offline và minh bạch hóa rủi ro xác suất.

**Hướng phát triển tiếp theo:**
- **Kết hợp trạm quan trắc mặt đất & hạ quy mô không gian (*Downscaling*):** Hiệu chỉnh thiên lệch mưa phùn (*bias correction*) của ERA5 bằng số liệu trạm khí tượng mặt đất hoặc kết hợp ERA5-Land (`0,1° × 0,1°`, ~`9 km`) để tách biệt hoàn toàn 3 cặp tỉnh hiện đang dùng chung ô lưới `0,25°`.
- **Ngưỡng quyết định thích ứng theo mùa/vùng khí hậu khai phá:** Sử dụng chính các nhãn cụm khí hậu tự nhiên của TV3 (tính trên tập `Train`) để tối ưu ngưỡng quyết định hoặc hiệu chỉnh xác suất (*Isotonic / Platt Calibration*) riêng cho từng chế độ mưa (đặc biệt cho Bắc Trung Bộ và các tháng chuyển mùa `MAM`, `SON`) trên tập `Validation`.
- **Đặc trưng hoàn lưu synop không gian lân cận:** Bổ sung chênh lệch khí áp kinh tuyến (*meridional pressure gradient* phản ánh các đợt không khí lạnh tràn xuống) và hội tụ ẩm tầng `850 hPa` giữa các ô lưới xung quanh, kết hợp giải thích mô hình hậu nghiệm bằng **Permutation Importance / TreeSHAP**.

---

## Tài Liệu Tham Khảo Và Ghi Nhận Nguồn Dữ Liệu (Attribution)

1. **Dữ liệu khí tượng tái phân tích (CC-BY):** Hersbach, H., Bell, B., Berrisford, P., et al. (2020). *The ERA5 global reanalysis*. Quarterly Journal of the Royal Meteorological Society, 146(730), 1999–2049. Dữ liệu phân phối qua **Earth Data Hub / Destination Earth (DestinE)**, dẫn xuất từ **Copernicus Climate Change Service (C3S) / ECMWF**:
   - *ERA5 hourly data on single levels from 1940 to present*, DOI: `10.24381/cds.adbb2d47`.
   - *ERA5 hourly data on pressure levels from 1940 to present*, DOI: `10.24381/cds.bd0915c6`.
2. **Dữ liệu độ cao địa hình tĩnh (`elevation`):** **Open-Meteo Elevation API** (dựa trên mô hình độ cao số Copernicus DEM GLO-90), tích hợp tại `configs/locations.csv`.
3. **Chỉ số mùa vụ lượng mưa:** Walsh, R. P. D., & Lawler, D. M. (1981). *Rainfall seasonality: description, spatial patterns and change through time*. Weather, 36(7), 201–208.
4. **Mô hình Rừng ngẫu nhiên & Thư viện Học máy:**
   - Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5–32.
   - Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
5. **Dữ liệu bản đồ ranh giới Việt Nam (63 tỉnh/thành + Quần đảo Hoàng Sa & Trường Sa):** Bộ dữ liệu GeoJSON `Provinces_included_Paracel_SpratlyIslands_combine.geojson` (`nguyenduy1133/Free-GIS-Data`), lưu trữ offline tại `configs/geojson/vietnam_provinces.geojson`; quy chuẩn trình bày biểu đồ khoa học tham khảo `ChenLiu-1996/figures4papers`.

---

## Phụ Lục: Bảng Phê Duyệt Nội Dung Chuyên Môn Sau Biên Tập (`H07` → `H08`)

Theo Mục 10.3 (`DOC-01..03`), Mục 11 và Mục 15 của `task.md`, không thành viên nào tự phê duyệt sản phẩm của chính mình và mọi chương chuyên môn sau khi TV5 biên tập phải được chính tác giả đối chiếu với [`docs/number_reconciliation_matrix.md`](number_reconciliation_matrix.md) và ký xác nhận trước khi chốt gói nộp `H08`:

| Thành viên | Chương / Phạm vi chuyên môn sở hữu | Tài liệu gốc đối chiếu | Trạng thái tích hợp hiện tại | Xác nhận của tác giả sau biên tập (`ACCEPTED` / Ngày ký) |
|---|---|---|---|---|
| **TV1** | Chương 2 — Nguồn dữ liệu, giấy phép, manifest nguồn `H01`, môi trường & điều phối | [`docs/tv1_report_section.md`](tv1_report_section.md), [`reports/handoff_receipts/H01_receipt.md`](../reports/handoff_receipts/H01_receipt.md), `configs/locations.csv` | **Đã tích hợp đầy đủ `100%` nội dung & `15` SHA-256 nguồn** | **`ACCEPTED` — TV1 (`congacdum`) đã đối chiếu & ký xác nhận (`2026-12-27`)** |
| **TV2** | Chương 3 — Kiểm định chất lượng, tiền xử lý `weather_daily` (`22` cột) & EDA (`14` PNG + `1` HTML) | [`docs/tv2_report_section.md`](tv2_report_section.md), `quality_report.json`, `split_summary.csv` | **Đã tích hợp đầy đủ `100%` số liệu** | *[Chờ TV2 rà soát Chương 3 & ký xác nhận]* |
| **TV3** | Chương 4 — Tuyển chọn đặc trưng khí hậu, phân cụm, độ ổn định & diễn giải vùng khí hậu | [`docs/tv3_report_section.md`](tv3_report_section.md), `models/clustering/*` (`H05`) | **Đã tích hợp số liệu, chờ TV4 review `H05`** | *[Chờ TV4 review `H05` & TV3 ký xác nhận]* |
| **TV4** | Chương 5 — Đặc trưng trễ/trượt, chọn mô hình/ngưỡng Validation & Holdout `Test 2024` (`12` tệp + `6` PNG) | [`docs/tv4_report_section.md`](tv4_report_section.md), `locked_selection.json`, `metrics.json` | **Đã tích hợp đầy đủ `100%` số liệu** | *[Chờ TV4 rà soát Chương 5 & ký xác nhận]* |
| **TV5** | Chương 1, Chương 6, Chương 7 — Kiến trúc Dashboard 5 trang, bảo vệ hợp đồng offline, đối chiếu số liệu & biên tập tổng | [`docs/tv5_report_section.md`](tv5_report_section.md), [`docs/number_reconciliation_matrix.md`](number_reconciliation_matrix.md), `app/` | **Đã hoàn thành biên soạn & tự kiểm** | *TV5 đã hoàn tất biên tập; chờ TV1–TV4 nghiệm thu chung `H08`* |
