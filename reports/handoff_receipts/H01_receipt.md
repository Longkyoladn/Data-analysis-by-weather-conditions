# Biên Bản Bàn Giao Nội Bộ `H01` (`TV1 → TV2`)

> Lập theo mẫu chuẩn tại [`docs/data_artifact_delivery.md`](../../docs/data_artifact_delivery.md) Mục 6 và Ma trận bàn giao Mục 11 của [`task.md`](../../task.md).

```text
Mã bàn giao / đầu việc: H01 / DATA-01..04, PIPE-01 (Snapshot ERA5 Hourly 2010–2024 + Metadata + Manifest nguồn)
Người gửi: TV1 (congacdum)
Người nhận: TV2
Reviewer chuyên môn: TV2 (kiểm nhận gói H01)
Ngày gửi / ngày kiểm nhận: Ngày hoàn tất snapshot nguồn 2026-12-03 (cập nhật manifest 2026-12-04); ngày lập biên bản chuẩn hóa 2026-12-27 / [Chờ TV2 điền ngày ký xác nhận]
Commit code: 0719628 (nhánh main — chứa notebooks/00_era5_hourly_collection.ipynb, configs/locations.csv, configs/geojson/vietnam_provinces.geojson, requirements.txt)
dataset_version: era5_hourly_vietnam_63_locations_2010_2024_v1 (spec_fingerprint: e06a8bff69a373e39e59238976aca05a7b85328ddd54044b6e49aa9cf8893b23)
model_version: [không áp dụng — gói dữ liệu nguồn không chứa mô hình]
Kênh/vị trí trao đổi nội bộ: Kho lưu trữ chỉ đọc Google Drive DataMining_Weather (https://drive.google.com/drive/folders/1nfA9NsyfveGL9USiYKue1nkuztyOK5Z1 — không chứa token/API key) và kho Git nhóm (thư mục configs/)
Mapping thư mục nguồn → đích: Drive/PROCESSED/hourly/era5_hourly_2010..2024.parquet → <repo>/data/PROCESSED/hourly/; Git configs/locations.csv & configs/geojson/vietnam_provinces.geojson → giữ nguyên tại <repo>/configs/ (Lưu ý: PROCESSED viết hoa khác processed viết thường trên Linux/macOS)
Môi trường thư viện / hướng dẫn cài: Python 3.13 + python -m pip install -r requirements.txt (xem README.md và docs/tv1_report_section.md Mục 6; không cần tải lại từ Earth Data Hub để đọc 15 tệp Parquet, chỉ cần pandas + pyarrow)
Tệp | SHA-256 | số dòng hoặc vai trò: Xem bảng đầy đủ 15 tệp Parquet + 5 tệp METADATA + 2 tệp configs/ bên dưới (tổng 1.910 tệp trong manifest nguồn = 2,492 GiB gồm 1.890 RAW jsonl.gz + 15 Parquet + 5 METADATA)
Schema, đơn vị, phạm vi và ngoại lệ: 63 location_id (60 ô lưới ERA5 0,25°; 3 cặp tỉnh dùng chung lưới: phu_tho–vinh_phuc, nam_dinh–thai_binh, binh_duong–dong_nai); 2010-01-01 00:00 UTC → 2024-12-31 23:00 UTC; 8.284.248 dòng × 82 cột (57 trường nguồn: 29 Single Levels + 7×4 Pressure Levels 850/700/500/300 hPa + 25 cột định danh/đơn vị/dẫn xuất giờ); không tạo Daily; giữ nguyên NaN tự nhiên ở cin_j_kg (44,78%); giữ nguyên valid_time ERA5 (chưa dịch -1h)
Cách kiểm tra / input mẫu / output kỳ vọng: (1) Đối chiếu SHA-256 15 tệp Parquet với bảng bên dưới hoặc METADATA/checksums.sha256; (2) Chạy python scripts/run_preprocessing.py đọc từ data/PROCESSED/hourly/; kỳ vọng đọc đủ 15 tệp, 8.284.248 dòng, 0 trùng khóa (location_id, timestamp_utc), xuất weather_daily.parquet (345.177 dòng × 22 cột) đạt 7/7 bất biến PASSED
Kết quả trên máy nhận: [CHỜ TV2 KÝ XÁC NHẬN ACCEPTED — Bằng chứng kỹ thuật: TV2 đã tiêu thụ thành công gói H01 để tạo data/PROCESSED/quality_report.json và data/PROCESSED/manifest.json ngày 2026-12-04T06:48:12Z]
Bằng chứng kiểm tra: (1) Final QA nguồn trong Drive METADATA/quality_report.json (2026-12-03T19:41:10Z): PASS, 8.284.248/8.284.248 dòng, 0 duplicate_keys, 0 checksum_failure_files, 0 below_terrain_masked; (2) Kiểm định đầu vào của TV2 tại data/PROCESSED/quality_report.json: 15 tệp × 82 cột = 8.284.248 dòng, 63 tỉnh đủ, 0 trùng khóa, daily_contract_validation = PASSED (345.177 dòng)
Lỗi/giới hạn còn lại: (1) Độ phân giải lưới 0,25° làm 3 cặp tỉnh trùng ô lưới (60 lưới / 63 tỉnh); (2) Biên múi giờ UTC → UTC+7 tạo ngoại lệ 17 giờ ở ngày đầu 2010-01-01 và 441 dòng tràn 2025-01-01 (đã xử lý tường minh ở TV2); (3) cin_j_kg thiếu tự nhiên 44,78%; (4) 1.645 giờ RH > 100% nhẹ (max 101,6869%, đã clip ở TV2) và 34,05% giờ mưa phùn < 0,1 mm/h
Người xử lý lỗi / lần kiểm nhận tiếp theo: TV1 (nếu phát sinh thiếu/hỏng tệp nguồn H01); bước tiếp theo: TV2 rà soát biên bản này và ký xác nhận ACCEPTED chính thức trước cổng G5 Final Submission
```

---

## Bảng Kê Chi Tiết Checksum SHA-256 Gói `H01`

### 1. Mười lăm tệp ERA5 Hourly Parquet (`PROCESSED/hourly/`)

| STT | Tệp | Số dòng | Dung lượng (`B`) | SHA-256 |
|---:|---|---:|---:|---|
| 1 | `PROCESSED/hourly/era5_hourly_2010.parquet` | `551.880` | `54.454.894` | `eb35e9e88952988ddeebc92064a266a46846ba4f62e15cb82749ffd671bd2f3d` |
| 2 | `PROCESSED/hourly/era5_hourly_2011.parquet` | `551.880` | `54.952.403` | `db6d46073ab7804fc6633922d57160356a79edb5fe506194629f705a1a0fded6` |
| 3 | `PROCESSED/hourly/era5_hourly_2012.parquet` | `553.392` | `55.027.243` | `468d4534638a29a60df1d42b15d2f5f28d114931a110dc64af82fdf973a4c9b8` |
| 4 | `PROCESSED/hourly/era5_hourly_2013.parquet` | `551.880` | `55.027.876` | `afd9d0d88e282001bb6303d7ffbf508591fcea0ad69a24e53756403f4b8e24e3` |
| 5 | `PROCESSED/hourly/era5_hourly_2014.parquet` | `551.880` | `54.974.932` | `7a83973f0285db29d2b4171b314051aeec020cd3bce5e5aa36f429f5111521d0` |
| 6 | `PROCESSED/hourly/era5_hourly_2015.parquet` | `551.880` | `54.936.135` | `c39dd24dcecfd2b9338cb3a9cd2af07fd4196ecb8d9868bfe5e5dfccc62825c9` |
| 7 | `PROCESSED/hourly/era5_hourly_2016.parquet` | `553.392` | `54.855.142` | `9760487bfeab25e67a1ff691f6d2ae0beb751ddd861e734eb17a4cc6c967fdc3` |
| 8 | `PROCESSED/hourly/era5_hourly_2017.parquet` | `551.880` | `54.862.735` | `361bf32d19a2b93cfeae824cf8f6c5a3d914f2084d78713db6eb0bcd2113b88e` |
| 9 | `PROCESSED/hourly/era5_hourly_2018.parquet` | `551.880` | `54.733.752` | `a73d19d6a9072e7efebb8fe51f22336602b2510076b55592a5e8148b154643e2` |
| 10 | `PROCESSED/hourly/era5_hourly_2019.parquet` | `551.880` | `54.827.309` | `4d3b6b2cf07898fc050cb8d6d7cf08148f1d97675e37789406bdc4284f1c9cdd` |
| 11 | `PROCESSED/hourly/era5_hourly_2020.parquet` | `553.392` | `54.981.374` | `9c467cf45a9d070b09a83a66c3aeebf39f7db91493ab705ad5a31f6231b07bea` |
| 12 | `PROCESSED/hourly/era5_hourly_2021.parquet` | `551.880` | `54.658.754` | `01210c985ca4a51fc56db6fbf6a8f9a42370c5b5d68c2245adbe9b8d5a3fa214` |
| 13 | `PROCESSED/hourly/era5_hourly_2022.parquet` | `551.880` | `54.875.966` | `5307829a0b2518e3e7f82fce3c8db0fe3df4e34b1ab28ccdd3a0af66ffa1c114` |
| 14 | `PROCESSED/hourly/era5_hourly_2023.parquet` | `551.880` | `54.662.824` | `ede000cfb2fc003074c8fc14b1bf34e5087ef7858c568cb86302a9a9e832b4ec` |
| 15 | `PROCESSED/hourly/era5_hourly_2024.parquet` | `553.392` | `55.004.470` | `0aaf98c46915c677a193f5dd8c820c21fed740be8f37849fd16913ddd512ccf2` |
| — | **Tổng (`15` tệp)** | **`8.284.248`** | **`822.835.809`** | *`784,72 MiB` (`0,766 GiB`) — đối khớp `METADATA/checksums.sha256`* |

### 2. Metadata nguồn (Google Drive) & Tệp cấu hình nền (Git)

| Vị trí & Tệp | Dung lượng (`B`) | SHA-256 | Vai trò |
|---|---:|---|---|
| Drive: `METADATA/data_dictionary.md` | `18.500` | `7375fb7312f2e04efa2a44fd60051df61f9d020af4426b17f955476bd26d9fe7` | Từ điển 57 biến nguồn & quy tắc xử lý |
| Drive: `METADATA/grid_mapping.csv` | `15.946` | `3f3a4597c0e4bbe78df202d5a7fddf9f86683dace4f5c4b777cc2121bb87e7f9` | Ánh xạ `63` tọa độ → `60` ô lưới ERA5 |
| Drive: `METADATA/locations.csv` | `12.297` | `2865b22eadfe7b41fdd01eabde7676938002a5e2cacbadada10223a5583cd1c1` | Danh mục `63` tọa độ gốc kèm nguồn tọa độ |
| Drive: `METADATA/quality_report.json` | `19.652` | `0d4c8a6c2e241610f395690ead612adfd737af9550846439d99701c3afe139f4` | Kết quả Final QA nguồn (`PASS`) |
| Drive: `METADATA/variable_catalog.csv` | `9.739` | `7d030ea042c271737e596ea3e1923315d36232af3fd19b0ff6310ab3d2b70040` | Danh mục xác minh `57` biến ERA5 |
| Git: `configs/locations.csv` | `5.335` | `b4483440caefdac23f62646684a3b077240a156f02be59bf0221b3c1775b9f56` | Bảng `63` tỉnh hợp đồng toàn dự án (`8` cột) |
| Git: `configs/geojson/vietnam_provinces.geojson` | `4.176.759` | `d718599e707aad11ad9234efc72f4f701069d1e2abc31f117dce9cd8a52f1d97` | Bản đồ offline `63` tỉnh + QĐ. Hoàng Sa & QĐ. Trường Sa |
