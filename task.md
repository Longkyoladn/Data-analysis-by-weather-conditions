# Phân công công việc và bàn giao nội bộ — nhóm 5 thành viên

> Tài liệu phân định trách nhiệm **giữa TV1–TV5**, không phải kế hoạch đưa dữ liệu/model lên dịch vụ công khai.
> Mỗi người chịu trách nhiệm đến khi **người nhận đọc được và xác nhận dùng được** sản phẩm.
> Tên thật chưa được cung cấp nên giữ ký hiệu TV1–TV5; không tự gán tên hoặc đổi người phụ trách.

## 1. Thông tin và căn cứ phân công

- Đề tài: **Khai phá đặc trưng vùng khí hậu và dự đoán khả năng mưa ngày kế tiếp tại Việt Nam**.
- Môn học: Data Mining; nhân sự: 5 thành viên.
- Snapshot hiện hành: `era5_hourly_vietnam_63_locations_2010_2024_v1`.
- Phạm vi: **63 tỉnh/thành theo danh mục snapshot, 60 ô lưới ERA5**, giai đoạn `2010-01-01..2024-12-31`, múi giờ `Asia/Ho_Chi_Minh`.
- Nguồn khí tượng theo báo cáo hiện có: Earth Data Hub / DestinE, dẫn xuất Copernicus ERA5 / ECMWF; độ cao từ Open-Meteo Elevation API. TV1 chịu trách nhiệm kiểm chứng nguồn, giấy phép và attribution theo manifest gốc, không mô tả nhầm toàn bộ snapshot là tải từ Open-Meteo.
- Sản phẩm cuối: code, dữ liệu và model được bàn giao nội bộ, notebook, dashboard Streamlit, báo cáo, slide và bộ demo.
- Không bắt buộc GitHub Release, hosting dữ liệu hoặc deploy online trong phân công này.

**Hiện trạng để tránh làm lại phần đã có:**

| Phần | Bằng chứng có trên `main` tại thời điểm soạn | Cách tiếp tục |
|---|---|---|
| TV1 | Locations, GeoJSON và một số báo cáo/manifest | Đối chiếu snapshot thật, bổ sung hướng dẫn nguồn và bàn giao; chưa thấy collector/tích hợp tổng trên `main` |
| TV2 | `src/preprocessing/`, CLI, 2 notebook, tests, báo cáo TV2 | Kiểm tra và bàn giao đầu ra thật, hỗ trợ người nhận; không viết lại pipeline |
| TV3 | Có dữ liệu đầu vào/README do TV2 xuất | Tiếp nhận đầu vào, xác nhận code/kết quả riêng; chưa thấy `src/clustering/` hoặc notebook clustering trên `main` |
| TV4 | `src/prediction/`, CLI, notebook, tests, báo cáo TV4 và thông tin kết quả đã niêm phong | Bàn giao model/kết quả, hướng dẫn suy luận và kiểm tra chỉ đọc; không mở lại holdout |
| TV5 | Có nội dung chuyên môn TV2/TV4 để tích hợp | Xác nhận app/tài liệu đang làm; chưa thấy `app/` hoặc slide trên `main` |

“Có code/báo cáo” **không đồng nghĩa** đã nhận được tệp dữ liệu/model. “Chưa thấy trên `main`” không kết luận thành viên chưa làm ở nơi khác. Chỉ đánh dấu hoàn tất sau kiểm nhận.

## 2. Mục tiêu và giới hạn chung

### 2.1. Mục tiêu

1. Có snapshot và dữ liệu chuẩn mà các thành viên dùng cùng phiên bản.
2. Phân tích chất lượng, phân phối và mùa vụ của nhiệt độ, mưa, độ ẩm, gió.
3. Phân cụm địa điểm bằng đặc trưng khí hậu, không ép cụm theo nhãn vùng.
4. Dự đoán mưa ngày tiếp theo bằng mô hình đã đánh giá theo thời gian.
5. Dashboard, báo cáo và slide dùng cùng artifact và cùng số liệu.

### 2.2. Ngoài phạm vi

- Không dự báo nghiệp vụ thời gian thực, không gọi nguồn ngoài khi mở dashboard.
- Không xây microservice, database hoặc dịch vụ phân phối dữ liệu chỉ để bàn giao trong nhóm.
- Không tự tải lại snapshot, huấn luyện lại hoặc chấm lại Test 2024 để chứng minh đã nhận tệp.
- Không thay đổi phạm vi tỉnh, nhãn, mốc giờ hoặc phiên bản sau khi đã niêm phong kết quả.
- Không tuyên bố quan hệ nhân quả hoặc xu hướng khí hậu ngoài khả năng của dữ liệu.

## 3. Tóm tắt phân công và luồng phối hợp

| Thành viên | Phụ trách chính | Nhận từ | Giao cho |
|---|---|---|---|
| **TV1** | Nguồn dữ liệu, cấu hình chung, phiên bản, tích hợp và điều phối kỹ thuật | Các gói kết quả, lỗi tích hợp từ cả nhóm | Snapshot/metadata cho TV2; môi trường và hướng dẫn chung cho cả nhóm |
| **TV2** | Chất lượng dữ liệu, tiền xử lý, dữ liệu đầu vào mô hình và EDA | Snapshot/metadata của TV1 | Dữ liệu khí hậu cho TV3; dữ liệu dự đoán cho TV4; daily/EDA cho TV5 |
| **TV3** | Lựa chọn đặc trưng, phân cụm, đánh giá và diễn giải cụm | Gói khí hậu của TV2 | Nhãn cụm, hồ sơ cụm, metrics, hình và phần báo cáo cho TV5 |
| **TV4** | Feature dự đoán, chia tập, mô hình mưa, artifact và suy luận | Gói dự đoán của TV2 | Model, kết quả dự đoán, metrics, hình, API suy luận và phần báo cáo cho TV5 |
| **TV5** | Dashboard, tích hợp nội dung, báo cáo cuối, slide và demo | Các gói đã kiểm nhận của TV1–TV4 | Sản phẩm tích hợp để cả nhóm nghiệm thu và nộp |

```text
TV1: snapshot + metadata + manifest nguồn
                    |
                    v
TV2: dữ liệu chuẩn + quality report + EDA
        |                    |                  |
        v                    v                  |
TV3: phân cụm          TV4: dự đoán mưa          |
        |                    |                  |
        +--------------------+------------------+
                             v
TV5: dashboard + báo cáo + slide + demo

TV1 kiểm tra phiên bản và tích hợp; người tạo gói xử lý lỗi của gói mình.
```

## 4. Quy ước làm việc và bàn giao

### 4.1. Trạng thái

`TODO` → `IN PROGRESS` → `REVIEW` → `DONE`; dùng `BLOCKED` khi thiếu đầu vào hoặc chưa qua kiểm nhận.

- Mỗi đầu việc có một người chịu trách nhiệm chính và người nhận/reviewer.
- Gửi link hoặc tệp mới chỉ là **đã gửi**, chưa phải `DONE`.
- Người nhận ghi kết quả `ACCEPTED` hoặc `REJECTED` kèm lỗi cụ thể; người tạo gói sửa và gửi phiên bản mới.
- Không tự đánh dấu công việc của người khác đã xong chỉ dựa vào báo cáo hoặc test tổng hợp.

### 4.2. Git và thay đổi hợp đồng

- Code, tài liệu và tests đi qua nhánh/PR theo quy trình nhóm; người khác review trước khi tích hợp.
- File lớn trao đổi qua kênh nội bộ **nhóm đã thống nhất**, không cần mở lại quyết định hosting.
- Không commit secret, link có token, đường dẫn cá nhân hoặc dữ liệu/model nặng.
- Sửa schema, đơn vị, `city_id`, mốc giờ hoặc định nghĩa nhãn phải có người tạo và mọi người tiêu thụ đồng ý.
- Không viết lại output của thành viên khác để “sửa nhanh” trên máy nhận.

### 4.3. Nội dung một lần bàn giao

Mỗi gói có: mã bàn giao, người gửi/nhận, mã commit, phiên bản dữ liệu/model, danh sách tệp, SHA-256, hướng dẫn đặt tệp/chạy, môi trường thư viện, số dòng/phạm vi kỳ vọng và giới hạn đã biết.

Chi tiết luồng và mẫu biên bản: [docs/data_artifact_delivery.md](docs/data_artifact_delivery.md).
Không đưa các trường mới này vào receipt/lock TV4 đã niêm phong; ghi ở **biên bản bàn giao riêng**.

### 4.4. Đường dẫn thống nhất

| Vai trò đường dẫn | Vị trí mặc định |
|---|---|
| Metadata chung | `configs/locations.csv`, `configs/geojson/vietnam_provinces.geojson` |
| Snapshot hourly TV1 → TV2 | `data/PROCESSED/hourly/era5_hourly_2010.parquet` … `era5_hourly_2024.parquet` |
| Đầu ra TV2 | `data/processed/` |
| Đầu vào TV3 | `data/processed/tv3_clustering/` |
| Đầu vào TV4 | `data/processed/tv4_prediction/daily_prediction_dataset.parquet` |
| Đầu ra clustering **cần TV3 hoàn thiện** | `models/clustering/`, `reports/figures/clustering/` |
| Đầu ra Dev TV4 | `../_work_data/models/prediction_dev/` |
| Kết quả TV4 đã niêm phong | `../_work_data/models/prediction/` |
| Registry receipt TV4 | `../_work_data/holdout_receipt_registry/` |
| Hình TV4 | `../_work_data/figures/prediction/` |
| Dashboard **cần TV5 hoàn thiện** | `app/streamlit_app.py` |

Đường dẫn trên tính từ repo; `PROCESSED` và `processed` phân biệt trên Linux.
Nếu dùng vị trí khác, người gửi ghi mapping và tùy chọn cấu hình; không buộc người nhận sửa source code.
Manifest nguồn của TV1 và manifest đầu ra TV2 phải phân biệt rõ, không dùng lẫn checksum.

## 5. Hợp đồng dữ liệu và artifact dùng chung

### 5.1. Danh mục địa điểm

TV1 quản lý `configs/locations.csv`: `city_id`, `display_name`, `province_name`, `latitude`, `longitude`, `elevation`, `region`, `geojson_name`.

- Đúng 63 `city_id` duy nhất của snapshot; không tự thay bằng danh mục hành chính mới.
- Tọa độ WGS84, độ cao mét, metadata bắt buộc đầy đủ; không để null đi vào daily contract.
- Có 3 cặp địa điểm dùng chung ô lưới, tổng 60 lưới; ghi rõ khi đánh giá/diễn giải.
- `region` và metadata địa lý không dùng để ép cụm; TV4 dùng đúng allow-list của mô hình đã khóa.

### 5.2. Dataset thời tiết đã xử lý — TV2

`data/processed/weather_daily.parquet` có **đúng 22 cột theo thứ tự** trong `src/preprocessing/config.py`:

```text
dataset_version, city_id, date, latitude, longitude, elevation, region,
temperature_mean, temperature_min, temperature_max, relative_humidity_mean,
precipitation_sum, precipitation_hours, wind_speed_max, wind_direction,
wind_sin, wind_cos, pressure_mean, cloud_cover_mean, month, quarter, day_of_year
```

- `date`: ngày địa phương; nhiệt độ °C, mưa mm, giờ mưa theo ngưỡng `>= 0.1 mm/giờ`, gió km/h, áp suất hPa, độ ẩm/mây %.
- Đủ 5.479 ngày × 63 địa điểm = **345.177 dòng**, không trùng `(city_id, date)` và không null bắt buộc.
- `temperature_min <= temperature_mean <= temperature_max`; mưa/giờ mưa/gió không âm; độ ẩm/mây trong `[0, 100]`; hướng gió trong `[0, 360)`.
- Kiểm tra liên tục **từng giờ và từng ngày mỗi địa điểm** trước xuất. Chỉ ngày `2010-01-01` được có 17 giờ `07–23`; các ngày sau đủ 24 giờ. Loại spillover sang năm 2025.
- Không tự xóa cực trị hoặc nội suy lượng mưa/nhãn. Null tùy chọn như `cin_j_kg` không bị coi là lỗi của cột bắt buộc.
- Giữ quy ước `valid_time` của snapshot v1; không tự dịch mốc tích lũy mưa/bức xạ. TV2/TV4 giải thích giới hạn mốc giờ trong báo cáo.

TV2 còn xuất hai gói chuyên biệt; **không phải** mọi mô hình đều dùng trực tiếp 22 cột daily:

| Gói | Tệp chính | Người nhận |
|---|---|---|
| Khí hậu | `city_climate_profiles.parquet`/`.csv`, `monthly_climatology.parquet`, `city_metadata.csv` | TV3 |
| Dự đoán | `daily_prediction_dataset.parquet` (35 cột), `split_summary.csv` | TV4 |

### 5.3. Artifact phân cụm — TV3

Hợp đồng đầu ra **để TV3 triển khai và TV5 kiểm nhận**, không mô tả là đã có:

- `models/clustering/cluster_assignments.csv`: `dataset_version,model_version,city_id,cluster_id,distance_to_centroid`; đúng 63 địa điểm. Nếu thuật toán không có centroid, ghi rõ giá trị không áp dụng, không bịa khoảng cách.
- `cluster_profiles.csv`: bảng đặc trưng nổi bật và diễn giải từng cụm.
- `metrics.json`: phiên bản, thuật toán/tham số, feature có thứ tự, scaler, seed, Silhouette, Davies–Bouldin, Calinski–Harabasz và kết quả độ ổn định.
- Model/preprocessor được lưu với metadata và hướng dẫn tái tạo; TV3 đặt tên tệp cụ thể trong biên bản. Không hứa hỗ trợ `predict` cho thuật toán không có API đó.
- Hình PCA, bản đồ cụm, hồ sơ cụm và `docs/tv3_report_section.md`.
- Dashboard đọc nhãn/hồ sơ có sẵn, không fit lại clustering.

### 5.4. Artifact dự đoán — TV4

Giữ nguyên schema và cơ chế niêm phong hiện có:

- `rain_model_bundle.joblib` có tối thiểu `model`, `preprocessor`, `feature_names`, `threshold`, `dataset_version`, `model_version`, `created_at` và provenance hiện hành.
- `metrics.json` có phiên bản, khoảng train/validation/test, ngưỡng, Precision/Recall/F1/PR-AUC/ROC-AUC và các breakdown liên quan.
- Giao đủ bộ 12 tệp tại [báo cáo TV4 mục 7.1](docs/tv4_report_section.md), hình và môi trường thư viện tương thích. Danh sách tệp kiểm nhận cụ thể nằm ở tài liệu bàn giao.
- API cho TV5: `load_model_bundle`, `verify_bundle_matches_metrics`, `predict_rain`; tạo input một tỉnh bằng `build_single_city_inference_row` với đúng 8 ngày liên tiếp.
- Output suy luận gồm `city_id`, `obs_date`, `target_date`, `prob_rain`, `pred_rain`, `threshold`, `dataset_version`, `model_version`.
- Nhận model để suy luận **khác** recovery holdout. Receipt gốc giữ tại nơi niêm phong; copy model sang máy khác không tự tạo quyền recovery.

## 6. TV1 — Nguồn dữ liệu, điều phối kỹ thuật và tích hợp

### 6.1. Mục tiêu

Bảo đảm mọi người dùng đúng snapshot/metadata, tái lập được môi trường và có đầu mối xử lý xung đột tích hợp. Không làm thay mô hình hoặc dashboard.

### 6.2. Phạm vi sở hữu

Locations/GeoJSON và thông tin nguồn; snapshot/manifest nguồn; dependency và hướng dẫn môi trường chung; checklist tích hợp và biên bản nghiệm thu chung.

### 6.3. Công việc cụ thể

| Mã | Công việc | Đầu ra/kiểm nhận |
|---|---|---|
| `ARCH-01` | Chốt phiên bản, đơn vị, sơ đồ luồng và mapping thư mục với TV2–TV5 | Hợp đồng ở mục 4–5 được người tiêu thụ xác nhận |
| `DATA-01` | Rà 63 địa điểm, metadata và 60 lưới với TV2 | Locations/GeoJSON cùng phiên bản, không mất/sai khóa |
| `DATA-02..04` | Kiểm tra đủ 15 hourly, nguồn/giấy phép, manifest và checksum; hướng dẫn phục hồi snapshot hiện có | Gói `H01` được TV2 nhận, không bắt TV2 tự tìm/tải lại dữ liệu |
| `PIPE-01` | Ghi cách lấy/đặt snapshot và chạy các bước có sẵn; bổ sung collector nếu thực sự cần và chưa có | README/lệnh thực tế, không giả định mọi script mục tiêu đã tồn tại |
| `INT-01` | Phối hợp đường dẫn, dependency, phiên bản giữa TV2–TV5 | Chạy kiểm tra tích hợp trên dữ liệu/artifact đã có |
| `QA-01`, `REL-01` | Tổng hợp test, lỗi, trạng thái bàn giao; đóng gói bản nộp cùng TV5 | Gói `H08` và xác nhận của cả nhóm, không bắt buộc phát hành online |

### 6.4. Bàn giao và phối hợp

- Giao `H01` cho TV2: snapshot đầy đủ, metadata, manifest/checksum nguồn, hướng dẫn đọc và provenance.
- Giao hướng dẫn cài đặt, commit chuẩn và dependency cho cả nhóm; không gửi môi trường cá nhân không thể tái tạo.
- Nhận lỗi tích hợp từ TV5, phân về chủ sở hữu dữ liệu/model; không chỉnh output để che lỗi.
- Giữ bản nguồn hợp lệ. Nếu cần thu thập lại: timeout/retry có giới hạn, file tạm rồi đổi tên, không ghi đè bản tốt khi tải lỗi.

### 6.5. Tiêu chí nghiệm thu

- [ ] TV2 xác nhận đọc được 15 hourly, metadata và checksum nguồn hợp lệ.
- [ ] Có hướng dẫn môi trường và nguồn dữ liệu đúng thực tế.
- [ ] Có checklist tích hợp, lỗi được gán đúng người xử lý.
- [ ] Bộ nộp không chứa secret, không phụ thuộc đường dẫn máy cá nhân.

### 6.6. Phần báo cáo

TV1 viết nguồn/giấy phép, phạm vi, kiến trúc, phiên bản và khả năng tái lập; giao TV5 biên tập, tự xác nhận nội dung chuyên môn.

## 7. TV2 — Chất lượng dữ liệu, tiền xử lý và EDA

### 7.1. Mục tiêu

Tạo và bàn giao **một nguồn dữ liệu chuẩn** cho TV3/TV4/TV5; không nhận trách nhiệm huấn luyện thay hai thành viên mô hình.

### 7.2. Phạm vi sở hữu

`src/preprocessing/`, `scripts/run_preprocessing.py`, `tests/test_preprocessing.py`, đầu ra `data/processed/`, `notebooks/01_data_quality.ipynb`, `notebooks/02_eda.ipynb`, hình DQ/EDA, `docs/tv2_report_section.md`.

### 7.3. Công việc cụ thể

| Mã | Công việc | Đầu ra/kiểm nhận |
|---|---|---|
| `DQ-01..03` | Nhận `H01`, audit trùng/null/phạm vi và đủ lịch từng địa điểm | Quality report; lỗi nguồn trả TV1, không xuất bộ dữ liệu thiếu |
| `DQ-04`, `FEAT-01` | Làm sạch, đổi đơn vị/múi giờ, tổng hợp ngày và tạo hai gói đầu vào | Daily 22 cột, gói TV3, gói TV4; manifest và coverage |
| `EDA-01..02` | Hoàn thiện notebook/hình, chú thích nguồn/đơn vị và insight | Tối thiểu 8 hình phục vụ câu hỏi nghiên cứu; phần báo cáo |
| `DQ-05` | Giao `H02`, `H03`, `H04`; hỗ trợ ba người nhận kiểm tra | Không đánh dấu xong chỉ vì đã chạy được trên máy TV2 |

### 7.4. Bàn giao và ranh giới trách nhiệm

- `H02` → TV3: bộ climate profiles/monthly climatology/metadata. TV2 tạo thống kê khí hậu, **TV3 chọn feature, chuẩn hóa và chọn mô hình**.
- `H03` → TV4: daily prediction 35 cột và split summary. TV2 tạo nhãn tham khảo theo ngày kế tiếp; **TV4 kiểm chứng/tạo nhãn nghiêm ngặt, lag/rolling và split model-ready**, không dùng cột nhãn làm feature.
- `H04` → TV5: daily 22 cột, quality report, location coverage, hình/notebook và phần báo cáo EDA.
- Cả ba gói phải chỉ rõ cùng `dataset_version`, checksum, schema, số dòng và cách đọc; người nhận không phải chạy lại hourly nếu chỉ cần tiêu thụ output.
- Không xóa cực trị tự nhiên chỉ theo IQR/z-score; không sửa raw; mọi biến đổi có log.

### 7.5. Tiêu chí nghiệm thu

- [ ] Kiểm tra duplicate/null bắt buộc và đủ lịch giờ/ngày trước export.
- [ ] Daily 345.177 dòng/22 cột và hai gói chuyên biệt đúng hợp đồng.
- [ ] Có quality report, coverage, manifest/checksum và test lỗi biên.
- [ ] Notebook và ít nhất 8 hình có hướng dẫn tái lập, nguồn và đơn vị.
- [ ] TV3, TV4, TV5 xác nhận đọc được gói tương ứng, không phải sửa pipeline TV2.

### 7.6. Phần báo cáo

TV2 viết chất lượng, làm sạch, EDA, biên múi giờ và giới hạn ERA5 trong `docs/tv2_report_section.md`; xác nhận số liệu trước khi TV5 biên tập.

## 8. TV3 — Phân cụm và diễn giải vùng khí hậu

### 8.1. Mục tiêu

Chịu trách nhiệm đầy đủ cho bài toán phân cụm: từ chọn biến trên gói TV2 đến kết quả TV5 đọc được. Không tính lại toàn bộ hourly hoặc làm lại EDA của TV2.

### 8.2. Phạm vi sở hữu

Các sản phẩm **cần hoàn thiện/đối chiếu với phần đã làm riêng**: `src/clustering/`, CLI clustering, `tests/test_clustering.py`, `notebooks/03_clustering.ipynb`, `models/clustering/`, hình và `docs/tv3_report_section.md`. TV3 ghi tên CLI thực tế trong hướng dẫn, không ghi lệnh giả.

### 8.3. Công việc cụ thể

| Mã | Công việc | Đầu ra/kiểm nhận |
|---|---|---|
| `CLU-01` | Nhận `H02`, kiểm tra 63 khóa và chọn feature khí hậu | Danh sách feature có lý do chọn/bỏ, không làm lại bảng tổng hợp có sẵn |
| `CLU-02` | Phân tích tương quan, chuẩn hóa, lưu preprocessor | Ma trận hữu hạn và quy trình tái lập |
| `CLU-03..04` | So sánh K-Means `k=2..7` và Agglomerative | Bảng tham số, Silhouette, Davies–Bouldin, Calinski–Harabasz |
| `CLU-05` | Kiểm tra nhiều seed/lát năm và ảnh hưởng 3 cặp trùng lưới | Báo cáo độ ổn định; nếu cần lát năm thì thống nhất đầu vào bổ sung với TV2 |
| `CLU-06..07` | Chọn kết quả, tạo nhãn/hồ sơ, PCA, bản đồ và đóng gói | `H05` cho TV5, qua review TV4 |

### 8.4. Bàn giao và ranh giới trách nhiệm

- TV2 sở hữu thống kê đầu vào; TV3 sở hữu biến đầu vào cuối, scaler, thuật toán, số cụm và cách diễn giải.
- Không đưa `city_id`, tên tỉnh, `region`, tọa độ hoặc metadata địa lý từ `city_metadata.csv` vào để ép cụm. Địa lý dùng sau mô hình để vẽ bản đồ/diễn giải.
- PCA chỉ trực quan hóa; chọn mô hình dựa cả metrics, độ ổn định và khả năng giải thích.
- `H05` → TV5: các tệp ở mục 5.3, cách join theo `city_id`, schema, ví dụ đọc, ảnh và nội dung báo cáo.
- TV4 review phương pháp và metrics; TV5 kiểm tra đọc/join/hiển thị, không phải tự chạy notebook để lấy nhãn cụm.

### 8.5. Tiêu chí nghiệm thu

- [ ] So sánh ít nhất 2 thuật toán và giải thích lựa chọn số cụm.
- [ ] Có đủ 3 metrics, kiểm tra độ ổn định và nhận xét trùng lưới.
- [ ] Đúng 63 địa điểm, không dùng nhãn vùng để ép cụm.
- [ ] Có nhãn, hồ sơ cụm, model/preprocessor, hình và hướng dẫn.
- [ ] TV4 review chuyên môn; TV5 nhận và hiển thị được mà không fit lại.

### 8.6. Phần báo cáo

TV3 viết đặc trưng, thuật toán, lựa chọn số cụm, độ ổn định, diễn giải và giới hạn trong `docs/tv3_report_section.md`.

## 9. TV4 — Mô hình dự đoán mưa và suy luận

### 9.1. Mục tiêu

Sở hữu tính đúng đắn của bài toán dự đoán, artifact và API suy luận. Với kết quả đã niêm phong, ưu tiên kiểm chứng chỉ đọc và bàn giao; **không huấn luyện/chấm lại chỉ vì viết lại phân công**.

### 9.2. Phạm vi sở hữu

`src/prediction/`, `scripts/run_prediction.py`, `tests/test_prediction.py`, `notebooks/04_rain_prediction.ipynb`, các artifact/receipt TV4, hình và `docs/tv4_report_section.md`.

### 9.3. Công việc cụ thể

| Mã | Công việc | Đầu ra/kiểm nhận |
|---|---|---|
| `PRED-01..03` | Nhận `H03`, kiểm chứng nhãn, feature và chia tập đã có | Test chống nhảy ngày, rò rỉ tương lai và rò rỉ biên tập |
| `PRED-04..06` | Đối chiếu baseline và Logistic/Decision Tree/Random Forest đã thực nghiệm | Bảng so sánh/provenance hiện có, không bắt chạy lại lưới để bàn giao |
| `PRED-07` | Kiểm tra threshold/model khớp khóa lựa chọn | Chỉ chọn bằng validation, không điều chỉnh theo test |
| `PRED-08` | Kiểm tra kết quả đã niêm phong theo tỉnh/mùa/vùng/60 lưới | Metrics và hình từ kết quả gốc, không mở lần chấm holdout mới |
| `PRED-09` | Giao `H06` và hỗ trợ TV5 nạp model, kiểm tra parity suy luận | Gói đủ tệp, môi trường, input mẫu và API; qua review TV3 |

### 9.4. Bàn giao và ranh giới trách nhiệm

- Nhãn: mưa ngày `t+1 >= 1 mm`, ghép đúng tỉnh/đúng ngày lịch; thiếu ngày kế tiếp thì không có nhãn.
- Lag 1/2/3/7 ngày; rolling 3/7 ngày có `shift(1)` trong từng tỉnh; dùng allow-list `CORE`/`EXTENDED` hiện có, không đưa target vào feature.
- Train 2010–2021, validation 2022–2023, test 2024; loại nhãn vắt sang tập sau; mọi transformer chỉ fit train. Không coi nhãn `split` TV2 là đủ thay cho split model-ready.
- Snapshot holdout phải đủ đúng tập 63 tỉnh. Không random split, không tuning sau khi xem Test 2024.
- `H06` → TV5 gồm gói model/kết quả ở mục 5.4, input mẫu và hình; TV3 review phương pháp, TV5 xác nhận load/predict.
- Chỉ giao joblib từ nguồn nội bộ tin cậy; TV4 cung cấp phiên bản thư viện của lần tạo model, không dùng môi trường test bất kỳ để cam kết reload tương thích.
- Receipt/lock gốc do TV4 giữ, TV1 đối chiếu. Recovery kiểm tra đường dẫn tuyệt đối; không sửa receipt, đổi hash, xóa khóa hoặc chấm lại để “sửa” lỗi copy sang máy mới.

### 9.5. Tiêu chí nghiệm thu

- [ ] Có baseline, 3 họ mô hình, cách chọn trên validation và test chống leakage.
- [ ] Metrics/breakdown, threshold và model cùng phiên bản/provenance.
- [ ] Giữ nguyên tính bất biến của holdout; phân biệt suy luận với recovery.
- [ ] TV5 reload và suy luận trên input mẫu bằng API, không huấn luyện lại.
- [ ] TV3 review; hướng dẫn có đủ điều kiện input và môi trường.

### 9.6. Phần báo cáo

TV4 viết nhãn, feature, split, mô hình, metrics, kết quả và giới hạn trong `docs/tv4_report_section.md`; xác nhận số liệu sau khi TV5 tích hợp.

## 10. TV5 — Dashboard, báo cáo, slide và demo

### 10.1. Mục tiêu

Biến các gói đã kiểm nhận thành sản phẩm trình bày thống nhất. TV5 **không viết thay toàn bộ nội dung chuyên môn** và không chịu trách nhiệm tạo lại dữ liệu/model thiếu.

### 10.2. Phạm vi sở hữu

`app/`, kiểm thử app/tích hợp, tài liệu chạy dashboard, báo cáo tổng, slide và kịch bản demo. Các đường dẫn chưa có trên `main` là đầu ra cần hoàn thiện, không phải phần đã nghiệm thu.

### 10.3. Công việc cụ thể

| Mã | Công việc | Đầu ra/kiểm nhận |
|---|---|---|
| `UI-01..02` | Chốt luồng 5 trang và app skeleton với input mẫu | Khung giao diện dùng đúng schema; mock phải gắn nhãn và không dùng làm kết quả thật |
| `UI-03` | Nhận `H04`, tích hợp tổng quan và EDA | Bộ lọc tỉnh/thời gian, đơn vị và quality summary |
| `UI-04` | Nhận `H05`, tích hợp cụm và hồ sơ/PCA/bản đồ | Join đúng 63 `city_id`, không fit clustering khi mở trang |
| `UI-05..06` | Nhận `H06`, tích hợp suy luận và hiệu năng | Dùng API TV4; xác suất/ngưỡng/ngày mục tiêu và cảnh báo rõ ràng |
| `DOC-01..03` | Nhận `H07` từ mỗi người, biên tập báo cáo/slide | Không bịa số liệu, giữ nguồn và yêu cầu tác giả duyệt phần chuyên môn |
| `DEMO-01` | Cùng TV1 đóng gói `H08`, chạy thử offline và bản dự phòng | README, dependency, app, báo cáo, slide và ảnh/video demo |

### 10.4. Tích hợp và vận hành

Dashboard gồm: tổng quan, khám phá, phân cụm, dự đoán, hiệu năng/giới hạn.

- Chỉ đọc processed/artifact, không gọi nguồn ngoài, không train/đánh giá holdout trong request.
- Kiểm tra phiên bản, schema và khóa join; cache phải làm mới theo phiên bản/tệp.
- Thiếu hoặc sai gói: báo rõ `BLOCKED`, trả lỗi cho người tạo; không âm thầm dùng dữ liệu cũ hay tự tính thay model.
- Suy luận mới gọi đúng API TV4; ngày `2024-12-31 → 2025-01-01` là minh họa ngoại mẫu, không có nhãn để tuyên bố độ chính xác.
- Phân biệt `obs_date`, `target_date`, số tỉnh và số ô lưới; không gộp metrics từ các phiên bản khác nhau.
- Cung cấp cấu hình đường dẫn ngoài repo, không sửa các tệp niêm phong để tiện chạy app.

### 10.5. Tiêu chí nghiệm thu

- [ ] Có lệnh chạy app trong README, người khác cài và chạy được.
- [ ] Đọc đủ `H04–H06`, lọc/join đúng, báo lỗi rõ khi thiếu/sai phiên bản.
- [ ] Chạy offline sau khi có gói, không tự train/chấm lại model.
- [ ] Ghi nhận thời gian tải trên máy demo; mục tiêu trang chính dưới 3 giây sau tải/cache đầu.
- [ ] Báo cáo/slide/dashboard thống nhất và được tác giả chuyên môn duyệt.
- [ ] Có kịch bản, ảnh/video dự phòng và kiểm thử tích hợp cùng TV1.

### 10.6. Phần báo cáo

TV5 viết giới thiệu, thiết kế dashboard, kết luận; biên tập các phần TV1–TV4, tài liệu tham khảo và hình thức. Mỗi người chuẩn bị nội dung/slide phần mình và cùng trình bày demo.

## 11. Ma trận bàn giao và review bắt buộc

| Mã | Người tạo → người nhận | Sản phẩm | Review chuyên môn / kiểm nhận |
|---|---|---|---|
| `H01` | TV1 → TV2 | Hourly, metadata, manifest/checksum nguồn | TV2 |
| `H02` | TV2 → TV3 | Climate profiles, climatology, metadata | TV1 review dữ liệu; TV3 kiểm nhận |
| `H03` | TV2 → TV4 | Daily prediction, split summary | TV1 review dữ liệu; TV4 kiểm nhận |
| `H04` | TV2 → TV5 | Daily, quality/coverage, EDA | TV1 review; TV5 kiểm nhận |
| `H05` | TV3 → TV5 | Nhãn/hồ sơ cụm, model, metrics, hình | TV4 review; TV5 kiểm nhận |
| `H06` | TV4 → TV5 | Model mưa, kết quả, metrics, input mẫu, hình | TV3 review; TV5 kiểm nhận; TV1 đối chiếu provenance |
| `H07` | TV1–TV4 → TV5 | Phần báo cáo, hình, nguồn và nội dung slide của từng người | Tác giả xác nhận bản sau biên tập |
| `H08` | TV1 + TV5 → cả nhóm | Bản tích hợp/nộp cuối và hướng dẫn chạy | TV2–TV4 kiểm tra số liệu, cả nhóm xác nhận |

Không tự phê duyệt sản phẩm của mình. Hướng dẫn vận hành và mẫu biên bản ở [tài liệu bàn giao](docs/data_artifact_delivery.md).

## 12. Kế hoạch phối hợp theo mốc

Không tự đặt lại lịch 8 tuần từ đầu hoặc yêu cầu chạy lại phần đã xong.
Nhóm điền ngày thực tế và người xác nhận vào biên bản; thứ tự dưới đây thể hiện phụ thuộc, không phải bằng chứng hoàn tất.

| Mốc | Điều cần hoàn thành | Việc có thể chạy song song |
|---|---|---|
| `M1` Chốt đầu vào | TV1/TV2 xác nhận `H01`, phiên bản và manifest | TV3/TV4 rà phần đã có; TV5 dựng skeleton theo schema |
| `M2` Nhận dữ liệu chuẩn | TV3 nhận `H02`, TV4 nhận `H03`, TV5 nhận `H04` | TV5 làm EDA; TV3 phân cụm; TV4 chuẩn bị gói model hiện có |
| `M3` Nhận mô hình | TV5 nhận `H05`, `H06` sau review chéo | Các thành viên giao `H07`; TV5 tích hợp từng trang |
| `M4` Kiểm thử tích hợp | TV1/TV5 chạy thử trên máy nhận, người tạo xử lý lỗi | TV2–TV4 xác nhận số liệu báo cáo/slide |
| `M5` Chốt bản nộp | `H08` được cả nhóm xác nhận | Tập dượt thuyết trình và kiểm tra bản dự phòng |

Nếu `H02` đã nhận thì không bắt TV3 đợi toàn bộ EDA; nếu model TV4 đã niêm phong thì bàn giao ngay, không đợi TV3 hoàn tất mới làm.

## 13. Cổng nghiệm thu

| Gate | Điều kiện qua | Người xác nhận |
|---|---|---|
| `G0 Contract Freeze` | Danh mục 63 tỉnh, phiên bản, schema, đơn vị, mốc giờ và ranh giới trách nhiệm thống nhất | TV1–TV5 |
| `G1 Data Ready` | `H01–H04` được các người nhận xác nhận, không thiếu lịch hoặc sai checksum | TV1/TV2 và người nhận |
| `G2 Analysis Ready` | EDA và lựa chọn feature được review, TV5 có nội dung sử dụng được | TV2/TV3/TV4/TV5 |
| `G3 Model Ready` | `H05–H06` dùng được trên máy nhận, phương pháp/metrics được review | TV3/TV4/TV5 |
| `G4 Integration Ready` | Dashboard đọc đúng dữ liệu/model, offline, không retrain/re-evaluate | TV1/TV5 |
| `G5 Final Submission` | Báo cáo, slide, app, demo và manifest gói nộp khớp nhau | Cả nhóm |

Mỗi gói được nghiệm thu độc lập để làm song song; chỉ gói phụ thuộc mới bị chặn khi đầu vào bị từ chối. Không tuyên bố toàn dự án đạt gate khi còn gói bắt buộc chưa nhận.

## 14. Xử lý lỗi và trách nhiệm

| Vấn đề | Người xử lý chính | Người phối hợp / hành vi |
|---|---|---|
| Thiếu hourly, hỏng checksum hoặc nguồn chưa rõ | TV1 | TV2 dừng xuất; không bắt người nhận tự săn snapshot |
| Trùng/null bắt buộc, thiếu giờ/ngày, sai đơn vị/schema daily | TV2 | Báo `REJECTED`, sửa pipeline và tạo gói đúng phiên bản |
| Feature/nhãn cụm, scaler, số cụm hoặc metrics clustering sai | TV3 | TV4 review lại; TV5 không sửa nhãn cụm bằng tay |
| Feature/threshold/model hoặc parity suy luận sai | TV4 | TV3 review, TV5 cung cấp input/lỗi; giữ nguyên khóa holdout |
| Recovery lỗi sau copy sang máy khác | TV4 + TV1 | Kiểm tra giới hạn đường dẫn; dùng luồng inference cho app, không sửa receipt/chấm lại |
| UI, cache, join/hiển thị hoặc cấu hình app sai | TV5 | Chủ gói giải thích contract, TV1 hỗ trợ tích hợp |
| Lỗi dependency/phiên bản xuyên thành phần | TV1 | Chủ model xác nhận môi trường tạo artifact |
| Báo cáo/slide khác số liệu gốc | Tác giả chuyên môn + TV5 | Tác giả xác nhận nguồn; TV5 sửa tích hợp |
| Mất processed hoặc artifact | Chủ gói + TV1 | Khôi phục bản đã bàn giao/checksum; chỉ tái tạo khi cần và có phê duyệt phù hợp |

## 15. Definition of Done

Một đầu việc chỉ `DONE` khi:

- [ ] Có đủ đầu ra đúng đường dẫn/schema đã cam kết.
- [ ] Người nhận kiểm checksum, phiên bản và **đọc/chạy được trên máy mình**.
- [ ] Có hướng dẫn, môi trường, input mẫu, test hoặc bằng chứng kiểm tra phù hợp.
- [ ] Được người khác review; có biên bản `ACCEPTED`, lỗi còn lại được nêu rõ.
- [ ] Code/tài liệu liên quan đã tích hợp theo quy trình nhóm.
- [ ] Tác giả giao phần báo cáo và xác nhận số liệu sau biên tập.
- [ ] Không làm thay đổi snapshot/receipt/lock hoặc mở lại holdout để qua nghiệm thu.

## 16. Thông tin quản lý cần điền

1. Tên thật tương ứng TV1–TV5; giữ nguyên vai trò nếu nhóm chưa yêu cầu đổi.
2. Ngày bàn giao thực tế, commit/gói đang dùng, người review và người nhận.
3. Vị trí cụ thể của gói trên **kênh nội bộ đã thống nhất**; link hạn chế quyền chỉ chia sẻ trong nhóm, không commit token.
4. Những phần TV1/TV3/TV5 đang nằm ở nhánh/máy khác để đối chiếu trước khi giao việc mới.
5. Rubric và hạn nộp thực tế để chốt mức ưu tiên; không coi hosting công khai là việc bắt buộc.
