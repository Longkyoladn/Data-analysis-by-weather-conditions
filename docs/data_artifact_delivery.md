# Quy trình bàn giao nội bộ giữa 5 thành viên

## 1. Phạm vi đã thống nhất

“Bàn giao” trong dự án là **chuyển đầu ra của một thành viên để thành viên khác
tiếp tục công việc**, không phải chọn GitHub Release, hosting công khai hay
deploy online. Các tệp lớn trao đổi theo kênh nội bộ nhóm đã thống nhất; tài liệu
này không chọn lại dịch vụ lưu trữ hoặc yêu cầu upload.

[task.md](../task.md) là phân công chính thức: mục 6–10 mô tả từng người,
mục 11 quy định người giao/nhận/review. Tài liệu này là checklist thao tác và
biên bản để thực hiện phân công đó.

**Nguyên tắc:** giao tệp chưa đủ; phải giao đúng phiên bản, có cách dùng và
người nhận xác nhận đọc/chạy được. Không yêu cầu người nhận làm lại đầu vào.

## 2. Danh sách các lần bàn giao

| Mã | Người giao → người nhận | Gói bắt buộc | Người nhận kiểm tra |
|---|---|---|---|
| `H01` | TV1 → TV2 | 15 hourly 2010–2024, locations/GeoJSON, manifest/checksum nguồn, thông tin nguồn và môi trường đọc | Đủ tệp, đúng 63 địa điểm/60 lưới, thời gian/schema, checksum |
| `H02` | TV2 → TV3 | `tv3_clustering/`: profiles Parquet/CSV, monthly climatology, city metadata; phiên bản và hướng dẫn | Đọc được, đúng 63 khóa, xác định rõ cột khí hậu và metadata không dùng để ép cụm |
| `H03` | TV2 → TV4 | `tv4_prediction/`: daily prediction 35 cột, split summary; phiên bản và hướng dẫn | Lịch từng tỉnh, nhãn đúng ngày kế tiếp, giờ/ngày biên và schema; split TV2 chỉ là đầu vào, TV4 còn tạo split model-ready |
| `H04` | TV2 → TV5 | Daily 22 cột, quality report, location coverage, hình EDA, notebook và hướng dẫn đọc | Đủ dữ liệu để dựng tổng quan/EDA, đúng đơn vị/khóa lọc, không phải chạy lại hourly |
| `H05` | TV3 → TV5 | Assignments, profiles, model/preprocessor, metrics, PCA/bản đồ và hướng dẫn join | Đủ 63 tỉnh, đúng phiên bản, TV4 đã review; app đọc kết quả mà không fit lại |
| `H06` | TV4 → TV5 | Bộ model/kết quả bên dưới, input mẫu, API, hình và môi trường tạo model | TV3 đã review; load/predict thành công, đúng phiên bản/feature/threshold và parity |
| `H07` | TV1–TV4 → TV5 | Phần báo cáo riêng, hình/bảng có nguồn, tài liệu tham khảo và nội dung slide | Đủ nội dung; tác giả chuyên môn duyệt lại sau biên tập |
| `H08` | TV1 + TV5 → cả nhóm | App, README, dependency, manifest gói nộp, báo cáo, slide, kịch bản và bản dự phòng demo | Chạy được trên máy demo, số liệu thống nhất, cả nhóm xác nhận |

TV1 hỗ trợ kiểm tra hợp đồng/phiên bản, không nhận làm thay kết quả TV2–TV5.
TV2 không huấn luyện thay TV3/TV4. TV5 không tự tái tạo model hoặc chỉnh nhãn
để chữa một gói bàn giao thiếu/sai.

### Bộ TV4 trong `H06`

Đặt mặc định ở `../_work_data/models/prediction/`, tính từ repo:

1. `rain_model_bundle.joblib`
2. `metrics.json`
3. `metrics_by_city.csv`
4. `metrics_by_season.csv`
5. `metrics_by_region.csv`
6. `metrics_60_grids.csv`
7. `test_predictions.parquet`
8. `inference_2024_12_31_features.parquet`
9. `baselines_bundle.json`
10. `validation_comparison.csv`
11. `threshold_sweep_val.csv`
12. `locked_selection.json`

Kèm hình ở `../_work_data/figures/prediction/`, hướng dẫn tại
[báo cáo TV4 mục 7–8](tv4_report_section.md), thông tin phiên bản thư viện của
lần tạo artifact và biên bản checksum. Các bảng phân tích lỗi bổ sung nếu dùng
trong báo cáo cũng phải được kê vào gói.

Registry receipt gốc do **TV4 giữ và TV1 đối chiếu** để bảo toàn kết quả.
Không phải dependency để TV5 thực hiện suy luận trên máy nhận.

## 3. Cách đặt tệp trên máy người nhận

| Gói | Vị trí mặc định |
|---|---|
| `H01` hourly | `<repo>/data/PROCESSED/hourly/` |
| `H01` metadata | `<repo>/configs/` và `<repo>/configs/geojson/` |
| `H02` | `<repo>/data/processed/tv3_clustering/` |
| `H03` | `<repo>/data/processed/tv4_prediction/` |
| `H04` daily/report | `<repo>/data/processed/` |
| `H04` hình | `<repo>/reports/figures/data_quality/`, `<repo>/reports/figures/eda/` |
| `H05` | `<repo>/models/clustering/`, `<repo>/reports/figures/clustering/` — đầu ra TV3 cần hoàn thiện |
| `H06` | `<repo>/../_work_data/models/prediction/`, hình ở thư mục tương ứng |

`PROCESSED` và `processed` khác nhau trên Linux. Các tệp báo cáo/CSV đã có
trong Git không thay thế Parquet/model chưa nhận.

Nếu không dùng mặc định, biên bản phải ghi vị trí nguồn → vị trí đích và cách
truyền cấu hình. Ví dụ TV2 xuất sang thư mục riêng thì TV4 truyền
`--dataset-path <thư-mục-riêng>/tv4_prediction/daily_prediction_dataset.parquet`.
TV5 cung cấp cấu hình đường dẫn app, không sửa source của TV2/TV4 hoặc sửa lock.

## 4. Kiểm nhận trên máy người nhận

### Người gửi chuẩn bị

- [ ] Code/tài liệu tương ứng có commit xác định.
- [ ] Đủ tệp, phiên bản dữ liệu/model, schema, phạm vi và số dòng kỳ vọng.
- [ ] Có checksum SHA-256 cho **mọi tệp trong gói** và hướng dẫn dùng.
- [ ] Có môi trường thư viện, input mẫu, output kỳ vọng và lỗi/giới hạn đã biết.
- [ ] Không có credential, link chứa token hoặc tệp ngoài phạm vi.

Biên bản kê cả hình/report nếu các tệp này không nằm trong manifest producer.
Bổ sung checksum vào **biên bản riêng**, không sửa manifest, lock, metrics hoặc
receipt gốc đã niêm phong chỉ để thống nhất hình thức bàn giao.

### Người nhận thực hiện

1. Nhận gói qua kênh nội bộ đã thống nhất, không ghi đè một bản đang dùng hợp lệ.
2. Đối chiếu danh sách tệp/checksum; thiếu hoặc khác hash thì yêu cầu gửi lại.
3. Kiểm tra commit, `dataset_version`, `model_version` khi có; không trộn phiên bản.
4. Đọc schema, khóa và phạm vi trước khi tích hợp. Gói daily phải đủ 63 tỉnh,
   5.479 ngày/tỉnh; đúng ngoại lệ 17 giờ của ngày đầu.
5. Chạy ví dụ tiêu thụ phù hợp: TV3 đọc feature; TV4 đọc prediction input;
   TV5 đọc/join daily và cụm, nạp model và suy luận input mẫu.
6. Lưu bằng chứng kiểm tra và ghi `ACCEPTED` hoặc `REJECTED` kèm lỗi cụ thể.
   Chỉ đầu việc phụ thuộc gói bị từ chối mới `BLOCKED`; phần độc lập tiếp tục.
7. Người tạo sửa gói bị từ chối, ghi phiên bản/biên bản mới và gửi kiểm nhận lại.

**Không chạy huấn luyện hoặc đánh giá holdout như một “smoke test”.**
Joblib chỉ nạp từ nguồn nội bộ tin cậy; dùng môi trường tương thích với lần
tạo model, không mặc định lấy phiên bản thư viện mới nhất.

## 5. Riêng suy luận và recovery TV4

- **TV5 cần suy luận:** nạp model bằng `load_model_bundle`, đối chiếu
  `verify_bundle_matches_metrics`, gọi `predict_rain` với input đúng feature.
  Ví dụ cuối ngày đã có ở báo cáo TV4 mục 7.2.
- **Tạo input một tỉnh:** dùng `build_single_city_inference_row` với đúng 8
  ngày liên tiếp `[obs_date − 7 .. obs_date]`, đúng một `city_id`, mặc định đủ
  24 giờ mỗi ngày. Không truyền toàn bộ lịch sử nhiều tỉnh vào helper này.
- **Kiểm tra holdout đã niêm phong:** TV4/TV1 dùng quy trình
  `recover-completed` tại nơi có bộ gốc và receipt phù hợp; không gọi
  `evaluate-test` ở chế độ chấm mới.

Receipt ghi đường dẫn tuyệt đối `published_output_dir`; copy bộ artifact sang
máy/thư mục mới **không bảo đảm recovery thành công**, dù suy luận vẫn có thể
được kiểm nhận riêng. Không đổi đường dẫn/hash trong receipt, xóa khóa hoặc
chấm lại Test 2024 để vượt giới hạn này.

Ngày `2024-12-31 → 2025-01-01` chưa có nhãn trong snapshot: kết quả chỉ minh họa
suy luận, không được trình bày như đánh giá độ chính xác ngày đó.

## 6. Mẫu biên bản bàn giao

Đây là mẫu để thành viên điền khi thực sự gửi/nhận, **không phải xác nhận
nghiệm thu đã xảy ra**. Mỗi người nhận có kết quả riêng; gói được dùng chung
không có nghĩa mọi người tự động đã nhận.

```text
Mã bàn giao / đầu việc: H__ / ...
Người gửi:
Người nhận:
Reviewer chuyên môn:
Ngày gửi / ngày kiểm nhận:
Commit code:
dataset_version:
model_version: [không áp dụng nếu gói không có model]
Kênh/vị trí trao đổi nội bộ: [không ghi token truy cập]
Mapping thư mục nguồn → đích:
Môi trường thư viện / hướng dẫn cài:
Tệp | SHA-256 | số dòng hoặc vai trò:
Schema, đơn vị, phạm vi và ngoại lệ:
Cách kiểm tra / input mẫu / output kỳ vọng:
Kết quả trên máy nhận: ACCEPTED hoặc REJECTED
Bằng chứng kiểm tra:
Lỗi/giới hạn còn lại:
Người xử lý lỗi / lần kiểm nhận tiếp theo:
```

TV1 tổng hợp trạng thái `H01–H08`. Tác giả từng gói xử lý lỗi chuyên môn;
TV5 giữ bảng đối chiếu số liệu của bản báo cáo/slide/dashboard cuối.
