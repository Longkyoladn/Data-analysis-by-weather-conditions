# Bàn giao dữ liệu và artifact — chờ quyết định

## 1. Điều đã có và điều chưa được đặc tả

`task.md` giao TV1 snapshot, manifest/checksum và hướng dẫn tái lập
(các dòng 214, 220, 250, 256–258, 555 ở bản hiện tại), nhưng **không
quy định URL tải, nơi lưu trữ, release asset hay quy trình lấy snapshot**.
Không thể tái lập từ một bản clone mã nguồn đơn thuần khi thiếu các tệp này.

Phạm vi dữ liệu thực tế là **63 tỉnh/thành, 60 ô lưới**, không phải phạm vi
18/64 địa điểm trong đặc tả cũ. Các số liệu kết quả trong báo cáo hiện có là
kết quả đã báo cáo trước đó; việc bổ sung regression tests không tạo lại chúng.

| Gói | Vị trí mặc định | Nhu cầu |
|---|---|---|
| 15 Parquet ERA5 hourly 2010–2024 (~8,28 triệu dòng), manifest/checksum nguồn | `<repo>/data/PROCESSED/hourly/` | Tái lập TV2/EDA và dữ liệu đầu vào TV3/TV4 |
| Parquet TV2 đã xử lý, manifest và quality report tương ứng | `<repo>/data/processed/` | Chạy Dev TV4 mà không tổng hợp lại hourly |
| Bộ artifact TV4 đã niêm phong, 12 tệp theo báo cáo TV4 mục 7.1 | `<repo>/../_work_data/models/prediction/` | Suy luận hoặc kiểm tra kết quả đã công bố; riêng model bundle được báo cáo ~25 MiB |
| Receipt holdout gốc | `<repo>/../_work_data/holdout_receipt_registry/` | Recovery chính thức chỉ đọc |

Chưa xác định gói nào đã được lưu trên máy người dùng hoặc có thể tải từ đâu.
Các tệp báo cáo/checksum đã có trong Git không thay thế Parquet/model bị thiếu.

## 2. Chọn mức tái lập cần thiết

- **Chỉ suy luận:** cần bundle tin cậy, metadata/phiên bản thư viện tương thích
  và dữ liệu đặc trưng đúng hợp đồng. Để chạy ví dụ ở báo cáo TV4 mục 7.2,
  còn cần `metrics.json` và `inference_2024_12_31_features.parquet` tương ứng.
  Không cần hourly và không chấm lại holdout. Chỉ nạp joblib từ nguồn tin cậy
  vì định dạng này có thể thực thi mã khi giải tuần tự.
- **Tái lập từ hourly:** cần đủ 15 snapshot gốc, metadata, manifest/checksum,
  thông tin nguồn/quyền sử dụng và môi trường thư viện. Chạy TV2 để xuất vào
  `data/processed/`; TV4 mặc định đọc chính đầu ra này. Nếu đổi `--output-dir`
  của TV2, phải truyền `--dataset-path` tương ứng cho TV4.
- **Kiểm tra kết quả holdout đã niêm phong:** dùng `recover-completed`, không
  huấn luyện hoặc chấm lại Test 2024. Phải có lock, model, baselines, các tệp
  kết quả và receipt gốc khớp checksum.

**Giới hạn portability:** receipt lưu đường dẫn tuyệt đối
`published_output_dir`; recovery từ chối một thư mục xuất khác. Sao chép cả bộ
artifact sang máy/thư mục mới **không bảo đảm recovery thành công**. Gói suy
luận có thể được đóng gói riêng nhưng không được mô tả là recovery chính thức.
Chưa triển khai cơ chế di chuyển receipt; không sửa đường dẫn/hash, xóa receipt
hoặc nới cơ chế one-shot để vượt kiểm tra này.

## 3. Các phương án phân phối

| Phương án | Phù hợp | Cần chốt |
|---|---|---|
| GitHub Release cho bundle model nhỏ + kho dữ liệu có phiên bản cho hourly/processed | Công khai kết quả, tải đúng phiên bản, tách gói lớn khỏi Git | Repo/release đích, nơi chứa dữ liệu lớn, quyền sử dụng, chi phí và người duy trì |
| Kho dùng chung riêng tư hoặc gói bàn giao nội bộ | Dữ liệu chưa được phép công khai hoặc chỉ phục vụ nhóm | Đường dẫn, quyền truy cập, thời hạn lưu và cách cấp quyền |
| Gói cục bộ có manifest/checksum | Bàn giao offline, không cần dịch vụ mới | Người cung cấp tệp, nơi lưu và quy trình đồng bộ phiên bản |

Mỗi gói nên có `dataset_version`/model version, danh sách tệp và SHA-256,
môi trường thư viện của lần tạo artifact, nguồn/quyền sử dụng và hướng dẫn đặt
tệp. Gói inference không nên bị gắn nhãn là bản tái lập đầy đủ.

## 4. Thông tin cần người dùng/nhóm xác nhận

1. Các snapshot, model và receipt hiện đang ở đâu? Đã có kho/URL hay chưa?
2. Mục tiêu là inference-only, tái lập Dev hay tái lập cả TV2/EDA từ hourly?
3. Có được công khai không, quyền sử dụng dữ liệu là gì, và chọn cách bàn giao nào?

Đây là các **phương án đề xuất**, không phải quyết định phát hành. Chưa upload,
tải snapshot/model, cấu hình hosting, huấn luyện lại hoặc chấm lại holdout.
