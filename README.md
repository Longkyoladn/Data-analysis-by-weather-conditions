# Data-analysis-by-weather-conditions

Phân tích thời tiết Việt Nam: snapshot ERA5 2010–2024, **63 tỉnh/thành, 60 ô lưới**.

## Cài đặt và kiểm thử

Từ thư mục gốc repo, với Python 3.13:

```bash
python -m venv .venv
# Linux/WSL: source .venv/bin/activate
# PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest --strict-markers -q
```

Tests sử dụng dữ liệu và artifact tổng hợp trong thư mục tạm, không cần tải
snapshot thật và không mở holdout đã niêm phong.

## Luồng dữ liệu và đường dẫn mặc định

| Thành phần | Đường dẫn (neo theo vị trí repo, không theo thư mục chạy lệnh) |
|---|---|
| TV2 đầu vào | `data/PROCESSED/hourly/era5_hourly_2010.parquet` … `era5_hourly_2024.parquet` |
| Metadata | `configs/locations.csv` |
| TV2 đầu ra | `data/processed/` |
| TV4 đầu vào | `data/processed/tv4_prediction/daily_prediction_dataset.parquet` |
| TV4 Dev đầu ra | `../_work_data/models/prediction_dev/` |
| TV4 artifact đã niêm phong | `../_work_data/models/prediction/` |
| Registry receipt dùng chung | `../_work_data/holdout_receipt_registry/` |

`PROCESSED` (nguồn hourly) và `processed` (đầu ra TV2) khác nhau trên Linux.
Repo không kèm các Parquet/model nặng; các thành viên nhận gói tương ứng theo
[phân công TV1–TV5](task.md) và
[quy trình bàn giao nội bộ](docs/data_artifact_delivery.md) trước khi chạy.
Đây không phải yêu cầu phát hành dữ liệu/model công khai.

```bash
# Chỉ chạy khi đã có đầy đủ snapshot hourly.
python scripts/run_preprocessing.py

# Pha Dev sẽ huấn luyện lại, chỉ dùng khi có nhu cầu tái lập Dev.
python scripts/run_prediction.py --stage dev
```

Nếu TV2 xuất sang thư mục riêng, phải truyền đúng tệp đó cho TV4:

```bash
python scripts/run_preprocessing.py --output-dir /path/to/processed
python scripts/run_prediction.py --stage dev --dataset-path /path/to/processed/tv4_prediction/daily_prediction_dataset.parquet
```

Pipeline dừng trước xuất dữ liệu nếu có khóa giờ trùng, null bắt buộc, thiếu
giờ/ngày/năm hoặc sai danh sách địa điểm. Chỉ ngày đầu `2010-01-01` được phép
có 17 giờ (`07–23` giờ Việt Nam); các ngày sau phải đủ 24 giờ.

**Không chấm lại Test 2024 để kiểm tra cài đặt.** Cách suy luận và recovery chỉ đọc:
[báo cáo TV4, mục 7–8](docs/tv4_report_section.md).

## Tài liệu

- [Đặc tả và phân công](task.md)
- [Báo cáo TV2](docs/tv2_report_section.md)
- [Báo cáo TV4](docs/tv4_report_section.md)
- [Quy trình và biên bản bàn giao nội bộ](docs/data_artifact_delivery.md)
