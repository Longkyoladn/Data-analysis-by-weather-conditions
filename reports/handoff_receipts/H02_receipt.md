# Biên Bản Bàn Giao Nội Bộ `H02` (`TV2 → TV3`)

> Lập theo mẫu tại [`docs/data_artifact_delivery.md`](../../docs/data_artifact_delivery.md) Mục 6. Phần kiểm tra kỹ thuật đã chạy; **chưa có chữ ký kiểm nhận của TV3**.

```text
Mã bàn giao / đầu việc: H02 / CLU-01 (Đặc trưng khí hậu 63 tỉnh cho phân cụm)
Người gửi: TV2
Người nhận: TV3
Reviewer chuyên môn: TV1 (đã ghi REVIEW PASS trong TV1_integration_and_handoff_tracker.md; bảng theo giai đoạn chưa được nêu trong review đó)
Ngày gửi / ngày kiểm nhận: 2026-12-27 / [CHỜ TV3 ĐIỀN NGÀY KÝ]
Commit code: 3553852 (thêm các tệp Parquet và bảng theo giai đoạn)
dataset_version: era5_hourly_vietnam_63_locations_2010_2024_v1
model_version: [không áp dụng]
Kênh/vị trí trao đổi nội bộ: kho Git nhóm
Mapping thư mục nguồn → đích: data/PROCESSED/tv3_clustering/ → giữ nguyên
Tệp | SHA-256 | số dòng hoặc vai trò: xem bảng bên dưới
Schema, đơn vị, phạm vi và ngoại lệ: 22 đặc trưng khí hậu + city_id, dataset_version; bảng theo giai đoạn thêm period, year_start, year_end; metadata địa lý tách riêng
Cách kiểm tra: python -m pytest tests/test_clustering.py -q
Kết quả trên máy nhận: [CHỜ TV3 KÝ ACCEPTED hoặc REJECTED]
Bằng chứng kiểm tra: xem mục "Kết quả kiểm tra"
Lỗi/giới hạn còn lại: manifest.json chưa có checksum của các tệp CSV đặc trưng và hai tệp theo giai đoạn
Người xử lý lỗi / lần kiểm nhận tiếp theo: TV2
```

## Tệp và checksum

Checksum tính trên nội dung lưu trong Git (xuống dòng LF). Trên Windows, Git có thể đổi CSV sang CRLF khi checkout, nên băm trực tiếp tệp CSV trên máy sẽ ra giá trị khác. Tệp Parquet không bị ảnh hưởng.

| Tệp | SHA-256 | So với `manifest.json` |
|---|---|---|
| `city_climate_profiles.parquet` | `dcd0c9889dc143c889a7354463d5f2fe51b0143158235f654d80aa35b8556fe9` | Khớp |
| `monthly_climatology.parquet` | `95659e69332579b1e09f4c6a5778e1c9a4bcbd312e7976951907100e5aee244c` | Khớp |
| `city_metadata.csv` | `e304bd94d18561d9a5d3ce3e2a2ef184a3ccef1a1f1f85f4a55790abc736ec84` | Khớp |
| `city_climate_profiles.csv` | `b37406acd6607eee86af6394faca7bc40c04cbae0766621c4e7924d3ff248761` | Không có trong manifest |
| `city_climate_profiles_by_period.csv` | `b2cfa710a6dc1f20f978021732183d2666e6f5b2d4178530ec64b10dbf9e18ad` | Không có trong manifest |
| `city_climate_profiles_by_period.parquet` | `ad61eeb8b71608e7873dfd05abc34c475d87c981f415b0d4ca23c41fa2fcf5ab` | Không có trong manifest |

## Kết quả kiểm tra

- Bảng toàn kỳ: đúng 63 `city_id` không trùng, khớp với metadata, đủ 22 đặc trưng, không có giá trị null hoặc vô hạn.
- Bảng theo giai đoạn: 189 dòng = 63 tỉnh × 3 giai đoạn, không trùng khóa, không có giá trị null. Bản CSV và Parquet khớp nhau trên 17 đặc trưng dùng cho mô hình.
- Trung bình 3 giai đoạn khớp với bảng toàn kỳ ở 6 đặc trưng đã thử (nhiệt độ, mưa năm, ngày mưa, ngày mưa lớn, bức xạ, hơi nước), chênh lệch tối đa 0,0002.
- Không có cột địa lý trong bảng đặc trưng.
