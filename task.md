# Phân công và đặc tả công việc

## 1. Thông tin dự án

- Tên đề tài: **Khai phá đặc trưng vùng khí hậu và dự đoán khả năng mưa ngày kế tiếp tại các thành phố Việt Nam**.
- Môn học: Data Mining.
- Thời gian thực hiện dự kiến: 8 tuần.
- Nhân sự: 5 thành viên, ký hiệu `TV1` đến `TV5` cho tới khi gán tên chính thức.
- Nguồn dữ liệu chính: Open-Meteo Historical Weather API, sử dụng mô hình ERA5 cố định.
- Phạm vi thời gian: `2010-01-01` đến `2024-12-31`.
- Phạm vi địa lý: 18 thành phố đại diện các vùng của Việt Nam.
- Sản phẩm cuối: mã nguồn, dataset tái lập, notebook, mô hình phân cụm, mô hình dự đoán mưa, dashboard Streamlit, báo cáo và slide.

## 2. Mục tiêu và phạm vi

### 2.1. Mục tiêu

1. Xây dựng pipeline có thể tái lập để thu thập và xử lý dữ liệu thời tiết.
2. Phân tích sự khác biệt về nhiệt độ, lượng mưa, độ ẩm và gió giữa các thành phố.
3. Phân cụm thành phố dựa trên đặc trưng khí hậu, không sử dụng nhãn vùng địa lý làm đầu vào.
4. Dự đoán khả năng có mưa vào ngày tiếp theo từ dữ liệu lịch sử.
5. Trình bày kết quả bằng dashboard, báo cáo và slide có cùng số liệu.

### 2.2. Ngoài phạm vi

- Không dự báo thời tiết thời gian thực.
- Không xây dựng mobile app hoặc hệ thống microservice.
- Không dùng deep learning nếu chưa chứng minh các mô hình cơ bản không đáp ứng.
- Không phân tích toàn bộ tỉnh/thành của Việt Nam trong phiên bản đầu.
- Không tuyên bố quan hệ nhân quả hoặc kết luận khí hậu dài hạn ngoài phạm vi dữ liệu.

## 3. Kiến trúc và luồng dữ liệu

```text
Open-Meteo ERA5
       |
       v
Thu thập dữ liệu [TV1]
       |
       v
Raw snapshot + manifest
       |
       v
Làm sạch và kiểm định [TV2]
       |
       v
weather_daily.parquet
       |
       +----------------------+
       |                      |
       v                      v
Phân cụm [TV3]        Dự đoán mưa [TV4]
       |                      |
       +-----------+----------+
                   |
                   v
       Artifacts + metrics + figures
                   |
                   v
      Dashboard và báo cáo [TV5]
```

Thiết kế sử dụng pipeline theo lô và file Parquet/JSON/CSV. Không sử dụng database, queue hoặc dịch vụ phân tán vì quy mô dữ liệu dự kiến chỉ khoảng 100.000 bản ghi ngày.

## 4. Quy ước chung

### 4.1. Trạng thái công việc

Mỗi đầu việc trong tài liệu được cập nhật bằng một trong các trạng thái:

- `TODO`: chưa bắt đầu.
- `IN PROGRESS`: đang thực hiện.
- `BLOCKED`: bị chặn và phải ghi rõ nguyên nhân.
- `REVIEW`: đã hoàn thành, đang chờ review.
- `DONE`: đã qua review và được merge.

### 4.2. Quy trình Git

- Mỗi đầu việc phải có branch riêng theo mẫu `feature/<task-id>-<short-name>`.
- Ví dụ: `feature/DATA-02-collect-era5`.
- Không push trực tiếp vào branch chính của nhóm.
- Mỗi pull request phải ghi đầu vào, đầu ra, cách chạy và bằng chứng kiểm thử.
- Một pull request chỉ giải quyết một nhóm thay đổi có liên quan.
- Không commit API key, credential, file tạm hoặc đường dẫn tuyệt đối trên máy cá nhân.
- Notebook phải xóa output quá lớn trước khi commit.
- Thay đổi data contract phải được TV1, TV2 và thành viên tiêu thụ dữ liệu đồng ý.

### 4.3. Quy tắc phiên bản dữ liệu

- Mỗi lần tải dữ liệu đầy đủ phải có một `dataset_version` duy nhất.
- Tất cả dataset, metrics và model artifact phải ghi `dataset_version`.
- Model artifact phải có thêm `model_version` và thời gian tạo.
- Dashboard không được tải model nếu `dataset_version` của model khác dataset.
- Dữ liệu raw là bất biến; mọi làm sạch được thực hiện ở lớp interim hoặc processed.

### 4.4. Cấu trúc repository mục tiêu

```text
Data-analysis-by-weather-conditions/
|-- README.md
|-- task.md
|-- requirements.txt
|-- configs/
|   `-- locations.csv
|-- data/
|   |-- raw/
|   |-- interim/
|   `-- processed/
|-- notebooks/
|   |-- 01_data_quality.ipynb
|   |-- 02_eda.ipynb
|   |-- 03_clustering.ipynb
|   `-- 04_rain_prediction.ipynb
|-- src/
|   |-- data/
|   |-- features/
|   |-- clustering/
|   `-- prediction/
|-- app/
|   `-- streamlit_app.py
|-- models/
|-- reports/
|   `-- figures/
|-- slides/
|-- tests/
`-- docs/
```

## 5. Data contract dùng chung

### 5.1. Danh mục địa điểm

File `configs/locations.csv` do TV1 sở hữu:

| Cột | Kiểu | Quy tắc |
|---|---|---|
| `city_id` | string | Khóa duy nhất, không dấu, dùng `snake_case` |
| `display_name` | string | Tên hiển thị tiếng Việt |
| `latitude` | float | Vĩ độ WGS84 hợp lệ |
| `longitude` | float | Kinh độ WGS84 hợp lệ |
| `elevation` | float | Độ cao mét, cho phép thiếu nếu nguồn không có |
| `region` | string | Chỉ dùng để diễn giải, không dùng làm feature phân cụm |

Danh sách đề xuất gồm Điện Biên Phủ, Sơn La, Hà Giang, Lạng Sơn, Hà Nội, Hải Phòng, Vinh, Huế, Đà Nẵng, Quy Nhơn, Nha Trang, Pleiku, Buôn Ma Thuột, Đà Lạt, TP.HCM, Vũng Tàu, Cần Thơ và Cà Mau.

### 5.2. Dataset thời tiết đã xử lý

File `data/processed/weather_daily.parquet` do TV2 sở hữu:

| Cột | Kiểu | Đơn vị hoặc quy tắc |
|---|---|---|
| `dataset_version` | string | Khớp manifest |
| `city_id` | string | Tham chiếu `locations.csv` |
| `date` | date | Múi giờ `Asia/Ho_Chi_Minh` |
| `latitude`, `longitude` | float | WGS84 |
| `elevation` | float | mét |
| `region` | string | Phục vụ phân tích sau mô hình |
| `temperature_mean` | float | độ C |
| `temperature_min` | float | độ C |
| `temperature_max` | float | độ C |
| `relative_humidity_mean` | float | phần trăm |
| `precipitation_sum` | float | mm |
| `precipitation_hours` | float | giờ |
| `wind_speed_max` | float | km/h, thống nhất toàn dự án |
| `wind_direction` | float | độ từ 0 đến dưới 360 |
| `wind_sin`, `wind_cos` | float | biểu diễn tuần hoàn hướng gió |
| `pressure_mean` | float | hPa |
| `cloud_cover_mean` | float | phần trăm |
| `month`, `quarter`, `day_of_year` | integer | thuộc tính lịch |

Các bất biến bắt buộc:

- Khóa `city_id + date` là duy nhất.
- `temperature_min <= temperature_mean <= temperature_max`.
- Lượng mưa, số giờ mưa và tốc độ gió không âm.
- Độ ẩm và độ che phủ mây nằm trong khoảng 0-100.
- Không nội suy nhãn hoặc lượng mưa mà không ghi rõ trong báo cáo.

### 5.3. Artifact phân cụm

File `models/clustering/cluster_assignments.csv`:

```text
dataset_version,model_version,city_id,cluster_id,distance_to_centroid
```

File `models/clustering/metrics.json` tối thiểu có:

```text
algorithm,parameters,silhouette_score,davies_bouldin_score,
calinski_harabasz_score,feature_names,random_seed
```

### 5.4. Artifact dự đoán

Model dự đoán phải đóng gói:

```text
model,preprocessor,feature_names,threshold,dataset_version,
model_version,created_at
```

File metrics tối thiểu có:

```text
dataset_version,model_version,train_period,validation_period,
test_period,threshold,precision,recall,f1,pr_auc,roc_auc
```

## 6. TV1 - Trưởng nhóm kỹ thuật và thu thập dữ liệu

### 6.1. Mục tiêu vai trò

TV1 bảo đảm toàn bộ dự án có kiến trúc thống nhất, dữ liệu có thể tải lại, các thành phần tích hợp được và nhóm luôn có một phiên bản chạy được.

### 6.2. Phạm vi sở hữu

- `configs/locations.csv`.
- `src/data/collect.py` và code truy cập nguồn ngoài.
- Manifest, checksum và raw snapshot.
- Lệnh chạy pipeline tổng.
- Cấu hình dependency và kiểm tra tự động cơ bản.
- Quyết định tích hợp cuối cùng khi có xung đột kỹ thuật.

### 6.3. Backlog

| ID | Tuần | Công việc | Phụ thuộc | Đầu ra | Trạng thái |
|---|---:|---|---|---|---|
| `ARCH-01` | 1 | Chốt kiến trúc thư mục và data contract | Không | `docs/data_contract.md` | TODO |
| `DATA-01` | 1 | Xác minh tọa độ và tạo danh sách 18 thành phố | Không | `configs/locations.csv` | TODO |
| `DATA-02` | 2 | Viết client tải Open-Meteo ERA5 | DATA-01 | `src/data/collect.py` | TODO |
| `DATA-03` | 2 | Thêm timeout, retry và kiểm tra response | DATA-02 | Error handling và test | TODO |
| `DATA-04` | 2 | Tạo manifest và checksum cho raw snapshot | DATA-02 | `manifest.json` | TODO |
| `PIPE-01` | 3 | Tạo một lệnh chạy pipeline thu thập | DATA-03, DATA-04 | CLI hoặc task runner | TODO |
| `INT-01` | 6 | Tích hợp pipeline dữ liệu, clustering và prediction | Output TV2-TV4 | Pipeline tổng | TODO |
| `QA-01` | 7 | Thiết lập quality command và release check | INT-01 | Script kiểm tra | TODO |
| `REL-01` | 8 | Tạo release candidate cuối | Tất cả | Tag hoặc bản phát hành | TODO |

### 6.4. Đặc tả thực hiện

- Gọi API với mô hình ERA5 cố định, không dùng `Best Match` cho chuỗi nhiều năm.
- Sử dụng múi giờ `Asia/Ho_Chi_Minh`.
- Timeout mỗi request là 30 giây.
- Retry tối đa 3 lần với khoảng chờ tăng dần.
- Ghi vào file tạm rồi đổi tên sau khi response được xác thực.
- Không ghi đè snapshot hợp lệ khi request mới thất bại.
- Chạy lại cùng phiên bản không được tạo bản ghi trùng.
- Một thành phố thất bại không làm mất dữ liệu đã tải thành công của thành phố khác.
- Toàn bộ pipeline phải báo lỗi cuối cùng nếu thiếu thành phố bắt buộc.
- Manifest phải ghi nguồn, mô hình, tham số request, thời gian tải, danh sách file và checksum.

### 6.5. Tiêu chí nghiệm thu

- [ ] Thu được dữ liệu của đủ 18 thành phố trong toàn bộ giai đoạn yêu cầu.
- [ ] Chạy lại lệnh thu thập không tạo dữ liệu trùng.
- [ ] Có thể phát hiện file raw bị thay đổi bằng checksum.
- [ ] Mỗi lỗi API có thông báo chứa thành phố và khoảng ngày liên quan.
- [ ] Thành viên khác có thể tái tạo dữ liệu theo hướng dẫn mà không sửa code.
- [ ] Không có credential hoặc đường dẫn máy cá nhân trong commit.

### 6.6. Phần báo cáo

TV1 viết phần nguồn dữ liệu, kiến trúc pipeline, khả năng tái lập, giấy phép và cách trích dẫn Open-Meteo/ERA5.

## 7. TV2 - Chất lượng dữ liệu, tiền xử lý và EDA

### 7.1. Mục tiêu vai trò

TV2 cung cấp dataset chuẩn duy nhất cho TV3, TV4 và TV5; mọi quyết định làm sạch phải minh bạch và tái lập được.

### 7.2. Phạm vi sở hữu

- `src/data/preprocess.py`.
- Schema và kiểm tra chất lượng dữ liệu.
- `data/processed/weather_daily.parquet`.
- Notebook chất lượng dữ liệu và EDA.
- Hình EDA trong `reports/figures/eda/`.

### 7.3. Backlog

| ID | Tuần | Công việc | Phụ thuộc | Đầu ra | Trạng thái |
|---|---:|---|---|---|---|
| `DQ-01` | 1 | Định nghĩa schema và quy tắc chất lượng | ARCH-01 | Schema validation | TODO |
| `DQ-02` | 3 | Gộp dữ liệu raw của 18 thành phố | DATA-04 | Dataset interim | TODO |
| `DQ-03` | 3 | Kiểm tra thiếu, trùng và phạm vi giá trị | DQ-02 | Báo cáo chất lượng | TODO |
| `DQ-04` | 3 | Chuẩn hóa đơn vị, ngày và tên cột | DQ-02 | Dataset processed | TODO |
| `FEAT-01` | 4 | Tạo thuộc tính lịch và hướng gió | DQ-04 | Feature cơ bản | TODO |
| `EDA-01` | 4 | Phân tích đơn biến và đa biến | DQ-04 | Notebook EDA | TODO |
| `EDA-02` | 4 | Tạo biểu đồ dùng trong báo cáo | EDA-01 | Figure có chú thích | TODO |
| `DQ-05` | 7 | Kiểm tra lại dataset trước release | INT-01 | Báo cáo chất lượng cuối | TODO |

### 7.4. Đặc tả thực hiện

- Không chỉnh sửa trực tiếp file raw.
- Chuẩn hóa tất cả bản ghi về cùng schema và đơn vị.
- Thống kê số ngày kỳ vọng và số ngày thực tế theo từng thành phố.
- Phân biệt giá trị thiếu do nguồn dữ liệu và giá trị bị loại do kiểm tra chất lượng.
- Không tự động xóa ngoại lệ chỉ dựa trên IQR hoặc z-score; phải kiểm tra theo thành phố và mùa.
- Chuyển hướng gió sang `wind_sin` và `wind_cos`.
- Kiểm tra phân phối, tương quan và tính mùa vụ của nhiệt độ, mưa, độ ẩm, gió.
- Mỗi biểu đồ phải có tiêu đề, đơn vị, chú thích và nguồn dữ liệu.

### 7.5. Tiêu chí nghiệm thu

- [ ] Không còn bản ghi trùng theo `city_id + date`.
- [ ] Có báo cáo tỷ lệ thiếu theo thành phố và thuộc tính.
- [ ] Có kiểm tra các bất biến trong data contract.
- [ ] Dataset processed có `dataset_version` khớp manifest.
- [ ] Notebook chạy lại từ đầu với kernel sạch.
- [ ] Có tối thiểu 8 biểu đồ phục vụ trực tiếp câu hỏi nghiên cứu.
- [ ] Mọi quyết định loại hoặc biến đổi dữ liệu được ghi trong báo cáo.

### 7.6. Phần báo cáo

TV2 viết phần tiền xử lý, chất lượng dữ liệu, phân tích khám phá và giới hạn của dữ liệu tái phân tích ERA5.

## 8. TV3 - Phân cụm và phân tích vùng khí hậu

### 8.1. Mục tiêu vai trò

TV3 thực hiện nội dung Data Mining bắt buộc: phân cụm các thành phố dựa trên đặc trưng khí hậu và diễn giải ý nghĩa của từng cụm.

### 8.2. Phạm vi sở hữu

- `src/clustering/`.
- `data/processed/clustering_features.parquet`.
- Model, scaler và metrics phân cụm.
- Notebook `03_clustering.ipynb`.
- Hình PCA, bản đồ và hồ sơ cụm.

### 8.3. Backlog

| ID | Tuần | Công việc | Phụ thuộc | Đầu ra | Trạng thái |
|---|---:|---|---|---|---|
| `CLU-01` | 3-4 | Xây đặc trưng khí hậu cấp thành phố | DQ-04 | Feature table | TODO |
| `CLU-02` | 4 | Chuẩn hóa và kiểm tra tương quan feature | CLU-01 | Preprocessor | TODO |
| `CLU-03` | 5 | Huấn luyện K-Means với `k=2..7` | CLU-02 | Models và metrics | TODO |
| `CLU-04` | 5 | Huấn luyện Agglomerative Clustering | CLU-02 | Model đối chiếu | TODO |
| `CLU-05` | 6 | Đánh giá độ ổn định của cụm | CLU-03, CLU-04 | Stability report | TODO |
| `CLU-06` | 6 | Tạo PCA, bản đồ và cluster profile | CLU-05 | Figures | TODO |
| `CLU-07` | 6 | Chọn mô hình cuối và xuất artifact | CLU-05 | Model cuối | TODO |

### 8.4. Đặc tả thực hiện

Feature cấp thành phố dự kiến gồm:

- Nhiệt độ trung bình năm.
- Biên độ nhiệt và chênh lệch tháng nóng nhất/lạnh nhất.
- Tổng lượng mưa trung bình năm.
- Số ngày có mưa.
- Tỷ lệ mưa trong ba tháng mưa nhiều nhất.
- Chỉ số mùa vụ lượng mưa.
- Độ ẩm trung bình.
- Tốc độ gió trung bình hoặc cực đại.
- Số tháng khô.
- Độ biến động nhiệt độ và lượng mưa.

Quy tắc mô hình:

- Không sử dụng `region`, tên thành phố, vĩ độ hoặc kinh độ làm feature chính để ép cụm theo địa lý.
- Chuẩn hóa feature trước K-Means.
- Thử `k` từ 2 đến 7.
- So sánh K-Means và Agglomerative Clustering.
- PCA dùng để trực quan hóa, không thay thế việc đánh giá trên feature phù hợp.
- Cố định random seed và ghi seed trong metrics.
- Đánh giá độ ổn định bằng nhiều seed hoặc các lát dữ liệu theo năm.

### 8.5. Tiêu chí nghiệm thu

- [ ] Có ít nhất hai thuật toán phân cụm được so sánh.
- [ ] Số cụm được chọn bằng Silhouette, Davies-Bouldin và Calinski-Harabasz.
- [ ] Có kiểm tra độ ổn định thay vì chỉ chạy một random seed.
- [ ] Không dùng nhãn vùng làm feature.
- [ ] Có bảng giải thích đặc trưng nổi bật của từng cụm.
- [ ] Có bản đồ cụm và biểu đồ PCA rõ ràng.
- [ ] Artifact có thể được TV5 tải mà không cần chạy notebook.

### 8.6. Phần báo cáo

TV3 viết phần xây dựng đặc trưng khí hậu, thuật toán, lựa chọn số cụm, đánh giá và diễn giải kết quả.

## 9. TV4 - Mô hình dự đoán mưa

### 9.1. Mục tiêu vai trò

TV4 xây dựng bài toán phân lớp dự đoán mưa ngày tiếp theo, bảo đảm đánh giá theo thời gian và không rò rỉ dữ liệu tương lai.

### 9.2. Phạm vi sở hữu

- `src/prediction/` và feature dự đoán.
- `data/processed/prediction_features.parquet`.
- Baseline, Logistic Regression, Decision Tree/Random Forest.
- Model artifact và prediction metrics.
- Notebook `04_rain_prediction.ipynb`.

### 9.3. Backlog

| ID | Tuần | Công việc | Phụ thuộc | Đầu ra | Trạng thái |
|---|---:|---|---|---|---|
| `PRED-01` | 3-4 | Tạo nhãn `rain_tomorrow` | DQ-04 | Target hợp lệ | TODO |
| `PRED-02` | 4 | Tạo lag và rolling features | PRED-01 | Feature table | TODO |
| `PRED-03` | 4 | Tạo time-based split | PRED-02 | Split cố định | TODO |
| `PRED-04` | 5 | Huấn luyện baseline | PRED-03 | Baseline metrics | TODO |
| `PRED-05` | 5 | Huấn luyện Logistic Regression | PRED-03 | Model 1 | TODO |
| `PRED-06` | 6 | Huấn luyện Decision Tree và Random Forest | PRED-03 | Model 2 và 3 | TODO |
| `PRED-07` | 6 | Chọn threshold trên validation | PRED-04-06 | Threshold cuối | TODO |
| `PRED-08` | 6 | Đánh giá test theo thành phố và mùa | PRED-07 | Metrics cuối | TODO |
| `PRED-09` | 6 | Xuất model artifact dùng cho dashboard | PRED-08 | Model đã đóng gói | TODO |

### 9.4. Đặc tả thực hiện

- Định nghĩa nhãn: `rain_tomorrow = 1` nếu lượng mưa ngày kế tiếp lớn hơn hoặc bằng 1 mm.
- Lag feature dự kiến: 1, 2, 3 và 7 ngày.
- Rolling feature dự kiến: trung bình 3 và 7 ngày, tổng lượng mưa 3 và 7 ngày.
- Mọi rolling feature phải `shift(1)` trước khi tính để không chứa dữ liệu ngày dự đoán.
- Train: 2010-2021.
- Validation: 2022-2023.
- Test: 2024.
- Không random split dữ liệu thời gian.
- Scaler, encoder và imputer chỉ fit trên train.
- Chọn hyperparameter và threshold trên validation.
- Không điều chỉnh mô hình sau khi xem kết quả test cuối.
- Ưu tiên PR-AUC, F1 và Recall bên cạnh ROC-AUC do khả năng mất cân bằng lớp.

### 9.5. Tiêu chí nghiệm thu

- [ ] Có baseline lớp phổ biến hoặc dự đoán theo xác suất lịch sử.
- [ ] Có ít nhất ba mô hình được so sánh.
- [ ] Có test chứng minh rolling feature không dùng dữ liệu tương lai.
- [ ] Có confusion matrix, Precision, Recall, F1, PR-AUC và ROC-AUC.
- [ ] Có kết quả riêng theo thành phố hoặc cụm khí hậu.
- [ ] Threshold được chọn trên validation, không phải test.
- [ ] Model tải lại và dự đoán được mà không huấn luyện lại.
- [ ] Nếu mô hình không vượt baseline, báo cáo nêu rõ thay vì che giấu kết quả.

### 9.6. Phần báo cáo

TV4 viết phần feature engineering, chia dữ liệu theo thời gian, mô hình, metrics, kết quả và giới hạn dự đoán.

## 10. TV5 - Dashboard, tài liệu và phát hành

### 10.1. Mục tiêu vai trò

TV5 tích hợp kết quả thành sản phẩm dễ trình bày. TV5 là người biên tập báo cáo; mỗi thành viên vẫn phải viết phần chuyên môn của mình.

### 10.2. Phạm vi sở hữu

- `app/` và cấu hình Streamlit.
- Trải nghiệm người dùng và biểu đồ tương tác.
- Template báo cáo, slide và kịch bản demo.
- Kiểm tra sự thống nhất số liệu giữa dashboard, báo cáo và slide.

### 10.3. Backlog

| ID | Tuần | Công việc | Phụ thuộc | Đầu ra | Trạng thái |
|---|---:|---|---|---|---|
| `UI-01` | 1 | Thiết kế wireframe và luồng dashboard | Không | Wireframe | TODO |
| `UI-02` | 2-3 | Tạo dashboard skeleton và trang tổng quan | UI-01 | App chạy được | TODO |
| `UI-03` | 4 | Tích hợp trang EDA | EDA-02 | Trang khám phá | TODO |
| `UI-04` | 6-7 | Tích hợp trang phân cụm | CLU-07 | Trang clustering | TODO |
| `UI-05` | 6-7 | Tích hợp trang dự đoán | PRED-09 | Trang prediction | TODO |
| `UI-06` | 7 | Tạo trang hiệu năng và giới hạn | CLU-07, PRED-08 | Metrics page | TODO |
| `DOC-01` | 1 | Tạo template báo cáo và slide | Không | Template | TODO |
| `DOC-02` | 7 | Tích hợp nội dung năm thành viên | Các phần báo cáo | Draft cuối | TODO |
| `DOC-03` | 8 | Chuẩn hóa tài liệu tham khảo và hình thức | DOC-02 | Báo cáo cuối | TODO |
| `DEMO-01` | 8 | Chuẩn bị kịch bản và bản dự phòng demo | UI-06 | Demo package | TODO |

### 10.4. Đặc tả thực hiện

Dashboard gồm năm trang:

1. Tổng quan: nguồn, phạm vi, thành phố và chất lượng dữ liệu.
2. Khám phá: nhiệt độ, lượng mưa, độ ẩm và gió theo thời gian.
3. Phân cụm: bản đồ cụm, PCA và hồ sơ cụm.
4. Dự đoán: xác suất mưa và mô tả input.
5. Hiệu năng: metrics, confusion matrix, giới hạn và cảnh báo sử dụng.

Quy tắc vận hành:

- Dashboard chỉ đọc processed data và artifact đã tạo.
- Không gọi Open-Meteo khi người dùng mở trang.
- Không huấn luyện mô hình trong request của dashboard.
- Kiểm tra `dataset_version` trước khi hiển thị prediction.
- Nếu thiếu artifact, hiển thị thông báo lỗi rõ ràng và không tiếp tục với dữ liệu cũ.
- Cache dữ liệu đọc từ đĩa nhưng phải làm mới khi file thay đổi.
- Hiển thị nguồn Open-Meteo, ERA5 và giới hạn của dữ liệu.

### 10.5. Tiêu chí nghiệm thu

- [ ] Dashboard chạy bằng một lệnh được ghi trong README.
- [ ] Trang chính tải dưới 3 giây trên máy demo sau lần tải đầu.
- [ ] Dashboard hoạt động offline khi đã có artifact.
- [ ] Không lỗi khi thay đổi thành phố hoặc khoảng thời gian hợp lệ.
- [ ] Số liệu trên dashboard, báo cáo và slide thống nhất.
- [ ] Báo cáo có tài liệu tham khảo và attribution đúng giấy phép.
- [ ] Có kịch bản demo và ảnh/video dự phòng.

### 10.6. Phần báo cáo

TV5 viết phần giới thiệu bài toán, thiết kế dashboard, kết luận; đồng thời biên tập toàn bộ báo cáo và slide.

## 11. Ma trận sở hữu và review

| Artifact | Chủ sở hữu | Người review bắt buộc |
|---|---|---|
| Locations, raw data, manifest | TV1 | TV2 |
| Processed dataset và EDA | TV2 | TV1 |
| Clustering feature/model | TV3 | TV4 |
| Prediction feature/model | TV4 | TV3 |
| Dashboard | TV5 | TV1 |
| Báo cáo cuối | TV5 biên tập | Tất cả thành viên |
| Slide và kịch bản demo | TV5 biên tập | Tất cả thành viên |
| Release cuối | TV1 và TV5 | Cả nhóm |

Không thành viên nào tự review và tự phê duyệt artifact của mình.

## 12. Kế hoạch 8 tuần

| Tuần | TV1 | TV2 | TV3 | TV4 | TV5 |
|---:|---|---|---|---|---|
| 1 | Kiến trúc, contract | Quy tắc chất lượng | Thiết kế clustering | Thiết kế prediction | Wireframe, template báo cáo |
| 2 | Pipeline tải dữ liệu | Khảo sát raw | Prototype feature | Prototype target/lag | Dashboard skeleton |
| 3 | Snapshot và manifest | Dataset processed | Kiểm tra clustering input | Kiểm tra prediction input | Trang tổng quan |
| 4 | Hỗ trợ tích hợp | EDA và feature cơ bản | Feature khí hậu | Feature dự đoán | Trang EDA |
| 5 | Tích hợp pipeline | Review dữ liệu | K-Means và Hierarchical | Baseline và Logistic | Chuẩn bị nội dung mô hình |
| 6 | Tích hợp model | Review feature | Đánh giá cụm | Random Forest và đánh giá | Trang clustering/prediction |
| 7 | Release candidate | Kiểm định cuối | Viết phần clustering | Viết phần prediction | Dashboard và báo cáo tích hợp |
| 8 | Chạy pipeline cuối | Xác nhận số liệu | Xác nhận số liệu | Xác nhận số liệu | Slide, demo và phát hành |

## 13. Các cổng nghiệm thu

| Gate | Hạn | Điều kiện đạt | Người xác nhận |
|---|---|---|---|
| `G0 Contract Freeze` | Cuối tuần 1 | Chốt schema, phạm vi và định nghĩa mưa | TV1, TV2, TV3, TV4 |
| `G1 Data Ready` | Cuối tuần 3 | Đủ 18 thành phố, không trùng, có quality report | TV1, TV2 |
| `G2 Analysis Ready` | Cuối tuần 4 | EDA và feature table được xác nhận | TV2, TV3, TV4 |
| `G3 Model Ready` | Cuối tuần 6 | Clustering và prediction có metrics hợp lệ | TV3, TV4 |
| `G4 Integration Ready` | Cuối tuần 7 | Dashboard đọc đúng artifact | TV1, TV5 |
| `G5 Final Release` | Cuối tuần 8 | Pipeline, báo cáo, slide và demo thống nhất | Cả nhóm |

Không chuyển sang gate tiếp theo nếu đầu ra bắt buộc của gate trước chưa đạt, trừ khi cả nhóm ghi nhận ngoại lệ và phương án xử lý.

## 14. Xử lý lỗi và trách nhiệm

| Tình huống | Hành vi bắt buộc | Chủ sở hữu |
|---|---|---|
| Open-Meteo timeout | Retry tối đa 3 lần, giữ snapshot cũ | TV1 |
| Thiếu dữ liệu một thành phố | Đánh dấu pipeline thất bại, không công bố dataset hoàn chỉnh | TV1 |
| API thay đổi schema | Dừng xử lý, lưu response lỗi, không ghi đè raw hợp lệ | TV1 |
| Trùng hoặc sai kiểu dữ liệu | Không xuất processed dataset | TV2 |
| Dataset/model sai phiên bản | Từ chối load artifact | TV1, TV5 |
| Phân cụm không ổn định | Giảm feature, thử lại và báo cáo giới hạn | TV3 |
| Prediction kém baseline | Giữ kết quả trung thực và phân tích nguyên nhân | TV4 |
| Dashboard lỗi khi demo | Dùng bản local và ảnh/video dự phòng | TV5 |
| Mất processed data | Tái tạo từ raw snapshot và manifest | TV1, TV2 |

## 15. Definition of Done

Một đầu việc chỉ được chuyển sang `DONE` khi đáp ứng tất cả điều kiện sau:

- [ ] Có artifact hoặc tài liệu đầu ra đúng mô tả.
- [ ] Có hướng dẫn chạy hoặc cách kiểm chứng.
- [ ] Có test tự động hoặc bằng chứng kiểm tra thủ công phù hợp.
- [ ] Không vi phạm data contract.
- [ ] Không chứa secret hoặc đường dẫn riêng của máy cá nhân.
- [ ] Có người khác review.
- [ ] Pull request đã được merge và pipeline chung vẫn chạy.
- [ ] Tài liệu hoặc phần báo cáo liên quan đã được cập nhật.
- [ ] Artifact có `dataset_version` và `model_version` khi áp dụng.

## 16. Rủi ro chưa giải quyết

- Chưa ánh xạ `TV1` đến `TV5` với tên và năng lực thực tế của thành viên.
- Chưa có rubric chính thức của giảng viên để xác định trọng số giữa phân cụm, dự đoán và dashboard.
- Chưa xác nhận có bắt buộc deploy dashboard online hay chỉ chạy local.
- Chưa kiểm tra thực tế độ đầy đủ của toàn bộ biến ERA5 tại 18 thành phố.
- Ngưỡng mưa 1 mm là định nghĩa vận hành ban đầu và cần được ghi rõ trong báo cáo.

Khi có tên và thế mạnh của từng thành viên, cập nhật phần đầu tài liệu nhưng giữ nguyên ranh giới artifact để tránh làm lại kiến trúc phối hợp.
