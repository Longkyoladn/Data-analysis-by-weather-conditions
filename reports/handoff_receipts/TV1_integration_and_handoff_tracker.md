# Hồ Sơ Điều Phối Tích Hợp, Review Chéo Và Trạng Thái Bàn Giao `H01–H08` (TV1)

> **Chủ trì điều phối:** Thành viên 1 (**TV1 — `congacdum`**) theo `task.md` Mục 6.3 (`INT-01`, `QA-01`, `REL-01`), Mục 11 và [`docs/data_artifact_delivery.md`](../../docs/data_artifact_delivery.md).
> **Ngày cập nhật:** `2026-12-27` | **Phiên bản dữ liệu chuẩn:** `era5_hourly_vietnam_63_locations_2010_2024_v1`
> **Nguyên tắc ghi nhận trung thực:** Chỉ đánh dấu hoàn thành những hạng mục đã có bằng chứng kiểm chứng thực tế trên kho mã/hiện vật; không tự phê duyệt sản phẩm của chính mình và không ký thay thành viên khác.

---

## 1. Bảng Tổng Hợp Trạng Thái Bàn Giao `H01–H08`

| Mã gói | Luồng bàn giao | Vai trò TV1 | Trạng thái hiện tại (`2026-12-27`) | Bằng chứng & Hạng mục còn chờ |
|---|---|---|---|---|
| **`H01`** | `TV1 → TV2` | Người tạo & bàn giao | **Đã bàn giao đầy đủ; TV2 đã tiêu thụ thành công — chờ TV2 ký biên bản** | `15` tệp Parquet (`784,72 MiB`) + `1.890` RAW + `METADATA/` trên Google Drive; [`H01_receipt.md`](H01_receipt.md); TV2 đã sinh `data/PROCESSED/manifest.json` & `quality_report.json` từ đúng `dataset_version`. |
| **`H02`** | `TV2 → TV3` | **TV1 review dữ liệu** | **TV1 REVIEW PASS** *(chờ TV3 ghi nhận biên bản chính thức)* | Xem Mục 2 bên dưới: `city_climate_profiles.parquet` (`dcd0c988...`), `monthly_climatology.parquet` (`95659e69...`), `city_metadata.csv` (`e304bd94...`) đã có trong Git (`data/PROCESSED/tv3_clustering/`) và khớp `63` tỉnh. |
| **`H03`** | `TV2 → TV4` | **TV1 review dữ liệu** | **TV1 REVIEW PASS** *(TV4 đã tiêu thụ tạo `H06`; chờ biên bản ký nhận)* | Xem Mục 2 bên dưới: `daily_prediction_dataset.parquet` (`b916c788...`, `345.177 × 35` cột) & `split_summary.csv` (`372e9b6c...`) khớp tuyệt đối với bảng phân chia trong `docs/tv4_report_section.md`. |
| **`H04`** | `TV2 → TV5` | **TV1 review dữ liệu** | **TV1 REVIEW PASS (tầng hợp đồng & EDA); máy local hiện thiếu `weather_daily.parquet` ngoài Git** | `quality_report.json` (`7/7` bất biến `PASSED`), `location_coverage.csv`, `14` PNG + `1` HTML đã có trong Git; trên máy demo cần đặt thêm `data/processed/weather_daily.parquet` (`4ce61712...`, `345.177 × 22` cột) để `verify_tv5_handoffs.py` trả `READY`. |
| **`H05`** | `TV3 → TV5` | Theo dõi tích hợp | **`READY` trên `verify_tv5_handoffs.py` — chờ TV4 review chuyên môn & tích hợp vào `final_report.md` / `slide_deck.md`** | `models/clustering/*` (`kmeans_k5_17feat_v1`, `k=5`, `Silhouette=0,3764`, `DB=1,0225`, `CH=23,3082`) và `4` hình PNG đã có trong Git; `docs/tv3_report_section.md` đang ghi chú *chờ TV4 review* và kiểm định ổn định theo giai đoạn. |
| **`H06`** | `TV4 → TV5` | **TV1 đối chiếu provenance** | **TV1 PROVENANCE VERIFIED** *(artifact nhị phân nặng nằm ngoài Git tại `../_work_data/models/prediction/`)* | Xem Mục 3 bên dưới: `lock_id`, `model_version`, `dataset_version`, `12` tệp + `6` hình PNG (6 PNG đã có trong `reports/figures/prediction/`) khớp 100%; cần chép bộ 12 tệp vào máy demo để TV5 kiểm nhận `ACCEPTED`. |
| **`H07`** | `TV1–TV4 → TV5` | Tác giả Chương 2 & Slide 3 | **TV1 ĐÃ HOÀN TẤT & KÝ DUYỆT** *(TV2/TV4 đã tích hợp chờ tác giả ký; TV3 đã có `tv3_report_section.md` chờ TV5 biên tập vào Chương 4)* | Đã bàn giao [`docs/tv1_report_section.md`](../../docs/tv1_report_section.md), gỡ `[BLOCKED]` Chương 2 [`docs/final_report.md`](../../docs/final_report.md) và Slide 3 [`docs/slide_deck.md`](../../docs/slide_deck.md), đối chiếu [`docs/number_reconciliation_matrix.md`](../../docs/number_reconciliation_matrix.md). |
| **`H08`** | `TV1 + TV5 → Cả nhóm` | **Đồng chủ trì cùng TV5** | **Đang chờ đủ gói nặng (`H04`, `H06`) trên máy demo & xác nhận cả 5 thành viên** | Đã sẵn sàng phần code, `84/84 pytest`, `README.md`, `requirements.txt`, báo cáo TV1; còn lại: điền tên thật Mục 16 `task.md`, chạy `verify_tv5_handoffs.py --strict-exit-code` trên máy demo có đủ `H04/H05/H06`, đo tốc độ offline `< 3,0 s`, quay `demo_backup/` và ký chốt cổng `G5`. |

---

## 2. Biên Bản Rà Soát Dữ Liệu Của TV1 Cho `H02`, `H03`, `H04` (Đầu Ra TV2)

Đối chiếu trực tiếp từ [`data/PROCESSED/manifest.json`](../../data/PROCESSED/manifest.json), [`data/PROCESSED/quality_report.json`](../../data/PROCESSED/quality_report.json) và [`docs/tv2_report_section.md`](../../docs/tv2_report_section.md):

- **Phiên bản dữ liệu (`dataset_version`):** `era5_hourly_vietnam_63_locations_2010_2024_v1` — khớp `100%` với nguồn `H01`.
- **Kiểm tra truy xuất nguồn gốc đầu vào (`source_schema`):** TV2 đọc đủ `15` tệp `era5_hourly_2010..2024.parquet`, tổng **`8.284.248` dòng × `82` cột**, đủ `63` tỉnh, `0` tỉnh thiếu/lạ, **`0` trùng khóa `(location_id, timestamp_utc)`**.
- **Kiểm tra chuyển đổi múi giờ & làm sạch (`cleaning_log`):** Chuyển `UTC → Asia/Ho_Chi_Minh`, loại đúng `441` dòng (`63 × 7h`) tràn sang `2025-01-01` → còn `8.283.807` dòng; giữ đúng ngoại lệ `17` giờ của ngày `2010-01-01`; clip `1.645` giờ `RH > 100%` về `100%`; `0` ngoại lệ bị xóa theo IQR.
- **Kiểm tra hợp đồng đầu ra (`daily_contract_validation`):** `PASSED` — `345.177` dòng (`5.479` ngày × `63` tỉnh), `0` trùng khóa `(city_id, date)`, tất cả bất biến được xác nhận (`all_invariants_verified: true`).
- **SHA-256 hiện vật trong `data/PROCESSED/manifest.json` (`2026-12-04T06:48:12Z`):**
  - `H04`: `weather_daily.parquet` (`345.177` dòng) — `4ce6171264095ac69d2ce8e06394f84f461f3bd65fec9e839152e4394c53484f`
  - `H02`: `tv3_clustering/city_climate_profiles.parquet` — `dcd0c9889dc143c889a7354463d5f2fe51b0143158235f654d80aa35b8556fe9`
  - `H02`: `tv3_clustering/monthly_climatology.parquet` — `95659e69332579b1e09f4c6a5778e1c9a4bcbd312e7976951907100e5aee244c`
  - `H02`: `tv3_clustering/city_metadata.csv` — `e304bd94d18561d9a5d3ce3e2a2ef184a3ccef1a1f1f85f4a55790abc736ec84`
  - `H03`: `tv4_prediction/daily_prediction_dataset.parquet` — `b916c7880299118bd5d28cce8e17fbfd98bb8e57571f635f3d8b27cfc4d6b4b7`
  - `H03`: `tv4_prediction/split_summary.csv` — `372e9b6ca4973ff5e05699503a79a3f5b664f860935358247afd21012fc20525`
- **Kết luận review dữ liệu của TV1 (`H02`, `H03`, `H04`):** **`PASS`** về hợp đồng phiên bản, tính toàn vẹn dòng/khóa và không gian `63` tỉnh / `60` lưới.

---

## 3. Biên Bản Đối Chiếu Provenance Của TV1 Cho `H06` (Đầu Ra TV4)

Đối chiếu tài liệu nguồn gốc tại [`docs/tv4_report_section.md`](../../docs/tv4_report_section.md) và [`docs/number_reconciliation_matrix.md`](../../docs/number_reconciliation_matrix.md) (tuyệt đối **không** mở lại Holdout `Test 2024`, không sửa `locked_selection.json` và không chạm `holdout_receipt_registry`):

- **`dataset_version`:** `era5_hourly_vietnam_63_locations_2010_2024_v1` — khớp `H01` và `H03`.
- **`model_version`:** `tv4_extended__rf__n_120__d_18__leaf_20__cw_none_v1` (`75` đặc trưng `EXTENDED`, `feature_names_sha256 = 3fa41c4b757d8de3...`, `threshold = 0,46`, `random_seed = 42`).
- **`lock_id` & Holdout Receipt:** `lock-tv4-extended__rf__n_120__d_18__leaf_20__cw_none-20261207-v1`; receipt gốc `test_eval_receipt__5801293fb62addc47bd597f9de4f49a3.json` do TV4 lưu giữ tại nơi niêm phong (`published_output_dir` tuyệt đối không sửa đổi).
- **Danh sách hiện vật `H06` (`12` tệp tại `../_work_data/models/prediction/` + `6` hình PNG):** Toàn bộ `6` hình PNG đánh giá đã có mặt trong Git (`reports/figures/prediction/`, được `verify_tv5_handoffs.py` xác minh tồn tại và băm SHA-256). Bộ `12` tệp nhị phân/kết quả nặng được trao đổi qua kênh nội bộ nhóm để TV5 nạp suy luận offline.
- **Lưu ý môi trường `INT-01`:** Bundle `rain_model_bundle.joblib` (`26.206.189 B`) được tạo bằng **`Python 3.13.9` + `scikit-learn 1.7.2` + `joblib 1.5.2`**. Khi triển khai trên máy demo `H08`, kiểm tra nạp bundle qua `verify_tv5_handoffs.py --strict-exit-code`; nếu phát sinh cảnh báo lệch phiên bản với `scikit-learn 1.10.0`, ưu tiên pin `scikit-learn==1.7.2` trong môi trường demo.

---

## 4. Rà Soát Bảo Mật, Kiểm Thử Tự Động & Các Việc Còn Chờ Cả Nhóm Cho Cổng `G5`

### 4.1. Kết quả rà soát kỹ thuật của TV1
- **Kiểm thử tự động (`pytest --strict-markers -q`):** `84/84 PASSED` (`test_preprocessing.py` + `test_clustering.py` + `test_prediction.py` + `test_app_integration.py`).
- **Kiểm tra cú pháp Python (`ast.parse`):** `100%` tệp `.py` trong `app/`, `scripts/`, `src/`, `tests/` hợp lệ.
- **Rà soát bảo mật & đường dẫn:** Không phát hiện API key (`EDH_API_KEY`), token truy cập, hay tệp nhị phân dữ liệu/model nặng commit nhầm vào Git.

### 4.2. Các đầu mục cuối cùng cần phối hợp cùng `TV2–TV5` trước cổng `G5 Final Submission`
1. **TV2:** Ký xác nhận `ACCEPTED` trên [`H01_receipt.md`](H01_receipt.md), ký xác nhận Chương 3 `docs/final_report.md`, và chuyển `weather_daily.parquet` (`H04`) lên máy demo.
2. **TV3 & TV4:** TV4 hoàn tất review chuyên môn `H05` của TV3; TV3 chốt kiểm định ổn định theo giai đoạn (nếu có) và phối hợp TV5 tích hợp Chương 4 `docs/final_report.md` + Slide 8–9 `docs/slide_deck.md`.
3. **TV4:** Chuyển bộ `12` tệp `H06` (`../_work_data/models/prediction/`) lên máy demo và ký xác nhận Chương 5 `docs/final_report.md`.
4. **TV1 + TV5 (cùng cả nhóm):** Điền họ tên thật Mục 16 `task.md`, chạy `python scripts/verify_tv5_handoffs.py --strict-exit-code` đạt mã thoát `0` trên máy demo, đo thời gian tải offline `< 3,0 s` cho 5 trang Dashboard, quay `demo_backup/` và ký nghiệm thu chung gói nộp `H08`.
