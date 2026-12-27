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
snapshot thật và không mở holdout đã niêm phong. Workflow GitHub Actions tại
[.github/workflows/ci.yml](.github/workflows/ci.yml) tự động chạy bộ kiểm thử
này và kiểm tra CLI bàn giao mỗi khi `push` hoặc mở Pull Request vào `main`.

## Luồng dữ liệu và đường dẫn mặc định

| Thành phần | Đường dẫn (neo theo vị trí repo, không theo thư mục chạy lệnh) |
|---|---|
| TV1 thu thập nguồn (`H01`) | `notebooks/00_era5_hourly_collection.ipynb` → [Google Drive (`DataMining_Weather`)](https://drive.google.com/drive/folders/1nfA9NsyfveGL9USiYKue1nkuztyOK5Z1) (tải 15 Parquet đặt vào `data/PROCESSED/hourly/`) |
| TV2 đầu vào | `data/PROCESSED/hourly/era5_hourly_2010.parquet` … `era5_hourly_2024.parquet` |
| Metadata | `configs/locations.csv` |
| TV2 đầu ra | `data/processed/` |
| TV4 đầu vào | `data/processed/tv4_prediction/daily_prediction_dataset.parquet` |
| TV4 Dev đầu ra | `../_work_data/models/prediction_dev/` |
| TV4 artifact đã niêm phong | `../_work_data/models/prediction/` |
| Registry receipt dùng chung | `../_work_data/holdout_receipt_registry/` |
| TV3 artifact phân cụm (`H05`) | `models/clustering/`, `reports/figures/clustering/` |
| TV5 Dashboard Streamlit | `app/streamlit_app.py` |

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

## Thu thập dữ liệu ERA5 Hourly (TV1)

Notebook tái lập bộ dữ liệu nguồn nằm tại `notebooks/00_era5_hourly_collection.ipynb`
(chỉ tạo **Hourly UTC**, không tạo Daily Dataset — phần tổng hợp Daily thuộc TV2).

- **Nguồn dữ liệu**: 2 kho Zarr Hourly của Earth Data Hub (DestinE), xây dựng từ ERA5/ECMWF (giấy phép `CC-BY`, độ phân giải `0,25°`, `1 hour`, không dùng sản phẩm 6-hourly):
  - Single Levels: `era5-single-levels-atmosphere` (`DOI: 10.24381/cds.adbb2d47`)
  - Pressure Levels: `era5-pressure-levels` (`DOI: 10.24381/cds.bd0915c6`)
- **Phạm vi & quy mô nghiệm thu**: 63 tọa độ đại diện cho 63 tỉnh/thành lịch sử (60 ô lưới `0,25°`), 57 trường nguồn (29 Single Levels + 7 Pressure Levels × 4 tầng `850, 700, 500, 300 hPa`), giai đoạn `2010-01-01` → `2024-12-31` (`8.284.248` dòng Hourly, 15 file Parquet năm và 1.890 file RAW `jsonl.gz`). Bốn trường không có trong mirror Zarr được thay bằng 4 trường sẵn có: `skt`, `ptype`, `swvl1`, `swvl2`.
- **Xác thực**: dùng **Earth Data Hub API key** qua biến môi trường `EDH_API_KEY` (hoặc nhập khi notebook hỏi bằng `getpass`; không phải `.cdsapirc` của CDS và không ghi key vào notebook/manifest).
- **Quy trình chạy an toàn**:
  1. Cài dependencies từ thư mục gốc repo: `python -m pip install -r requirements.txt`.
  2. Chạy thử với `MODE = "PILOT"` (3 địa điểm: Hà Nội, Đà Nẵng, TP. Hồ Chí Minh; 5 ngày gồm ngày nhuận `29/02/2020`) và xác nhận `pilot_receipt.json` có `status = PASS`.
  3. Chỉ khi Pilot đạt mới bật `MODE = "FULL"`, `FULL_DOWNLOAD_ENABLED = True`, `FULL_CONFIRMATION = "I UNDERSTAND FULL ERA5 DOWNLOAD"`. Pipeline chạy từng năm, có ghi nguyên tử, đối chiếu SHA-256, resume và `Final QA`.
- **Đầu ra & bàn giao `H01`**: toàn bộ dữ liệu đã thu thập và nghiệm thu (`RAW/`, `PROCESSED/hourly/`, `METADATA/`) được lưu trữ trực tuyến tại [Google Drive (`DataMining_Weather`)](https://drive.google.com/drive/folders/1nfA9NsyfveGL9USiYKue1nkuztyOK5Z1) để giảng viên và các thành viên khác kiểm tra trực tiếp. Khi chạy TV2 trên máy cục bộ, tải 15 tệp `era5_hourly_2010.parquet` … `era5_hourly_2024.parquet` từ thư mục `PROCESSED/hourly/` trên link này và đặt vào `data/PROCESSED/hourly/` trong repo (không commit `.parquet` lên Git).

## Phân cụm khí hậu (TV3)

Chỉ cần CSV đã có trong Git (`data/PROCESSED/tv3_clustering/`), không cần Parquet:

```bash
python scripts/run_clustering.py
python -m pytest tests/test_clustering.py -q
```

Lệnh này tạo lại `models/clustering/` (nhãn cụm, hồ sơ cụm, `metrics.json`,
model `.joblib`) và 4 hình ở `reports/figures/clustering/`, mất khoảng 45 giây.
Phương pháp và kết quả: [báo cáo TV3](docs/tv3_report_section.md).

## Chạy Web Dashboard Khí tượng Hải văn Tương tác (1 dòng lệnh)

Bản Web Dashboard nền sáng (**MapLibre GL + Apache ECharts 5 + ECharts-GL 3D WebGL**) nạp dữ liệu thực tế ERA5 (`2010–2024`) một lần duy nhất, chạy mượt 60 FPS không cần rerun Python, hỗ trợ bản đồ tương tác zoom/click 63 tỉnh thành + Quần đảo Hoàng Sa, Trường Sa & Biển Đông, dòng gió chuyển động, cảnh báo WMO CAP, biểu đồ 3D xoay 360° theo 8 vùng × 4 mùa, phân cụm 5 vùng khí hậu và đánh giá mô hình.

Chỉ cần chạy đúng **1 dòng lệnh** (tự động khởi chạy server local và mở trình duyệt tại `http://127.0.0.1:8502`):

```bash
python3 scripts/run_web_dashboard.py
```

*(Tùy chọn: thêm `--rebuild` để xuất lại gói `web_dashboard/data/weather_dashboard_bundle.json` từ `data/PROCESSED/` và `models/clustering/`, hoặc `--port 8503` để đổi cổng.)*

### Giao diện 4 trang chính của Web Dashboard

| 1. Bản đồ Khí tượng & Cảnh báo (MapLibre GL + Dòng gió động) | 2. Phân tích 3D (8 Vùng × 4 Mùa) & Xu thế 15 Năm |
| :---: | :---: |
| ![Bản đồ Khí tượng](reports/figures/dashboard/dash01_map.png) | ![Phân tích 3D & 15 Năm](reports/figures/dashboard/dash02_eda3d.png) |
| **3. Phân cụm 5 Vùng Khí hậu Tự nhiên** | **4. Hiệu năng Mô hình Dự báo & Kiểm định Dữ liệu** |
| ![Phân cụm 5 Vùng](reports/figures/dashboard/dash03_clustering.png) | ![Hiệu năng & Dữ liệu](reports/figures/dashboard/dash04_evaluation.png) |

## Chạy Dashboard Streamlit và Kiểm nhận Bàn giao (TV5)

Dashboard vận hành hoàn toàn **offline và chỉ đọc** (`H04`, `H05`, `H06`), không tự huấn luyện lại mô hình, không tự fit lại phân cụm và không chấm lại Holdout `Test 2024`.

```bash
# 1. Kiểm nhận các gói bàn giao H04 (TV2), H05 (TV3), H06 (TV4) và xuất biên bản SHA-256
python scripts/verify_tv5_handoffs.py --emit-receipts-dir reports/handoff_receipts

# 2. Mở Dashboard ở chế độ chuẩn (báo rõ BLOCKED nếu thiếu gói dữ liệu/artifact thật)
python -m streamlit run app/streamlit_app.py
```

Nếu đặt dữ liệu/artifact ở thư mục ngoài mặc định, cấu hình qua tham số dòng lệnh hoặc biến môi trường (không sửa tệp khóa hay source code):

```bash
python -m streamlit run app/streamlit_app.py -- \
  --processed-dir /path/to/processed \
  --clustering-dir /path/to/models/clustering \
  --prediction-dir /path/to/models/prediction
```

Các biến môi trường tương ứng: `TV5_PROCESSED_DIR`, `TV5_CLUSTERING_DIR`, `TV5_PREDICTION_DIR`, `TV5_PREDICTION_DATASET_PATH`. Trong giao diện cũng có công tắc riêng để bật **Chế độ khung kiểm thử với dữ liệu mẫu (`[MOCK]`)** khi chỉ muốn duyệt bố cục 5 trang.

## Tài liệu

- [Đặc tả và phân công](task.md)
- [Quy trình và biên bản bàn giao nội bộ](docs/data_artifact_delivery.md)
- [Báo cáo chuyên môn TV1 (Nguồn dữ liệu ERA5, Manifest H01 & Điều phối kỹ thuật)](docs/tv1_report_section.md)
- [Biên bản bàn giao H01 (TV1 → TV2) & Hồ sơ điều phối H01–H08](reports/handoff_receipts/TV1_integration_and_handoff_tracker.md)
- [Báo cáo chuyên môn TV2 (Chất lượng dữ liệu & EDA)](docs/tv2_report_section.md)
- [Báo cáo chuyên môn TV3 (Phân cụm khí hậu)](docs/tv3_report_section.md)
- [Báo cáo chuyên môn TV4 (Dự đoán mưa ngày kế tiếp)](docs/tv4_report_section.md)
- [Báo cáo chuyên môn TV5 (Thiết kế Dashboard & Tích hợp)](docs/tv5_report_section.md)
- [Báo cáo tổng hợp toàn dự án](docs/final_report.md)
- [Bảng đối chiếu số liệu xuyên suốt dự án](docs/number_reconciliation_matrix.md)
- [Nội dung Slide thuyết trình 5 thành viên](docs/slide_deck.md)
- [Kịch bản Demo offline & Checklist gói nộp H08](docs/demo_runbook_and_h08_checklist.md)
