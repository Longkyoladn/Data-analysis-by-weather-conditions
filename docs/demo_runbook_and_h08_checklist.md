# Kịch Bản Trình Diễn Demo Offline, Phương Án Dự Phòng Và Checklist Đóng Gói `H08`

> **Người chủ trì:** Thành viên 5 (**TV5** — phối hợp cùng **TV1** theo `task.md` Mục 6.3 `QA-01/REL-01`, Mục 10.3 `DEMO-01`, Mục 10.5 và `docs/data_artifact_delivery.md`).
> **Mục tiêu:** Bảo đảm buổi bảo vệ và gói nộp cuối cùng **`H08`** vận hành **100% offline**, tải trang nhanh (**`< 3,0 giây`** sau lần nạp/cache đầu), số liệu khớp tuyệt đối giữa **Dashboard – Báo cáo – Slide**, và có sẵn phương án dự phòng tức thì cho mọi tình huống sự cố thiết bị.

---

## 1. Quy Trình Chuẩn Bị Kỹ Thuật Trước Giờ Demo (`T − 60 Phút`)

### Bước 1.1. Kiểm tra môi trường Python và phụ thuộc cục bộ
Chạy trên máy trình chiếu (khuyến nghị Python `3.13`, khớp môi trường tạo bundle `scikit-learn 1.7.2` của TV4):

```powershell
# Từ thư mục gốc của repo
python --version
python -m pytest --strict-markers -q
```

- **Kỳ vọng:** Toàn bộ bộ kiểm thử tự động (`tests/test_preprocessing.py`, `tests/test_prediction.py`, `tests/test_app_integration.py`) đều `PASSED`, không phát sinh lỗi thiếu thư viện.

### Bước 1.2. Kiểm nhận tự động các gói bàn giao `H04`, `H05`, `H06` và xuất biên bản SHA-256
Trước khi mở Dashboard, chạy công cụ kiểm nhận của TV5 (tuyệt đối **không** chạy lệnh huấn luyện hay `evaluate-test`):

```powershell
python scripts/verify_tv5_handoffs.py `
  --processed-dir data/processed `
  --clustering-dir models/clustering `
  --prediction-dir ../_work_data/models/prediction `
  --emit-receipts-dir reports/handoff_receipts
```

- Nếu các gói dữ liệu/model nặng được đặt ở ổ đĩa hoặc thư mục khác trên máy demo, truyền đúng đường dẫn đó vào cờ CLI (hoặc đặt biến môi trường `TV5_PROCESSED_DIR`, `TV5_CLUSTERING_DIR`, `TV5_PREDICTION_DIR`, `TV5_PREDICTION_DATASET_PATH`) — **không bao giờ sửa `locked_selection.json`, receipt hay mã nguồn**.
- Kiểm tra 3 biên bản sinh ra tại `reports/handoff_receipts/` (`H04_receipt.md`, `H05_receipt.md`, `H06_receipt.md`):
  - Cả 3 gói phải đạt `ACCEPTED` (`READY`) trước khi chốt gói nộp cuối `H08`.
  - Nếu còn gói đang chờ (ví dụ `H05` của TV3), Dashboard ở chế độ mặc định (`STRICT CONTRACT`) sẽ hiển thị rõ hộp chẩn đoán `BLOCKED (H05 — Chủ gói: TV3)` mà không làm gián đoạn 4 trang còn lại.

### Bước 1.3. Khởi động làm nóng bộ nhớ đệm (`Cache Warm-up`) và đo tốc độ `< 3,0 giây`
1. Khởi chạy Dashboard ở chế độ chuẩn chỉ đọc:
   ```powershell
   python -m streamlit run app/streamlit_app.py --server.headless true
   ```
   *(Nếu dùng thư mục ngoài mặc định, thêm `-- --processed-dir <...> --clustering-dir <...> --prediction-dir <...>` vào cuối lệnh.)*
2. Mở trình duyệt tại `http://localhost:8501`, bấm lần lượt qua cả 5 trang trên Sidebar để nạp dữ liệu Parquet và `rain_model_bundle.joblib` (`~24,99 MiB`, nạp lần đầu `~0,63 s`) vào `@st.cache_data` / `@st.cache_resource`.
3. **Ngắt kết nối Wi-Fi / Ethernet trên máy demo** để kiểm chứng vận hành **100% offline**, sau đó chuyển qua lại giữa 5 trang và điền kết quả đo thực tế (hiển thị ngay ở cuối Sidebar: `⚡ Thời gian dựng trang: 0.xxx s`) vào bảng ghi nhận dưới đây (theo yêu cầu Mục 10.5 `task.md`):

| Trang trên Dashboard | Lần mở đầu tiên (Cold Load, `s`) | Sau khi đã vào Cache (Warm Load, `s`) | Mục tiêu Mục 10.5 (`< 3,000 s`) | Kết quả |
|---|---:|---:|---:|---|
| Trang 1 — Tổng quan & Trạng thái Bàn giao | `... s` | `... s` | `< 3,000 s` | `[ ] ĐẠT` |
| Trang 2 — Khám phá Dữ liệu & Khí hậu (EDA) | `... s` | `... s` | `< 3,000 s` | `[ ] ĐẠT` |
| Trang 3 — Phân cụm Vùng Khí hậu (TV3) | `... s` | `... s` | `< 3,000 s` | `[ ] ĐẠT` |
| Trang 4 — Dự đoán Mưa Ngày Kế Tiếp (TV4) | `... s` | `... s` | `< 3,000 s` | `[ ] ĐẠT` |
| Trang 5 — Hiệu năng Mô hình & Giới hạn | `... s` | `... s` | `< 3,000 s` | `[ ] ĐẠT` |

4. **Kiểm tra an toàn cuối trước giờ lên bục:** Đảm bảo công tắc *"Chế độ khung kiểm thử với dữ liệu mẫu (Mock Schema Demo)"* trên Sidebar đang ở trạng thái **TẮT (`OFF`)**, chân trang hiển thị đúng `Chế độ: STRICT CONTRACT (CHỈ ĐỌC)`.

---

## 2. Kịch Bản Trình Diễn Trực Tiếp 5 Phút Trên Bục Bảo Vệ (`Live Demo Script`)

### Phút `0:00 – 0:45` | Trang 1: Tổng quan, Hợp đồng Dữ liệu & Bản đồ Chủ quyền
- **Thao tác:** Mở sẵn **Trang 1 (`1. Tổng quan & Trạng thái Bàn giao`)**. Chỉ vào dải thẻ kiểm nhận `H04 (TV2)`, `H05 (TV3)`, `H06 (TV4)` và bản đồ 63 tỉnh Việt Nam.
- **Lời dẫn gợi ý:**
  > *"Đây là Dashboard tích hợp chạy hoàn toàn offline trên máy cục bộ ở chế độ `STRICT CONTRACT`. Ngay khi khởi động, hệ thống đối soát tự động mã phiên bản `era5_hourly_vietnam_63_locations_2010_2024_v1`, khóa 63 tỉnh/thành trên 60 ô lưới ERA5 và các bất biến vật lý từ `quality_report.json` (8,28 triệu bản ghi giờ tổng hợp thành 345.177 bản ghi ngày, 0 trùng khóa). Bản đồ GeoJSON cục bộ hiển thị đầy đủ 63 tỉnh/thành cùng Quần đảo Hoàng Sa và Quần đảo Trường Sa mà không cần kết nối Internet."*
- **Điểm nhấn kỹ thuật:** Trỏ chuột vào bảng **3 cặp tỉnh dùng chung ô lưới ERA5 `0,25°`** (Bình Dương – Đồng Nai, Nam Định – Thái Bình, Phú Thọ – Vĩnh Phúc) để chứng minh tính minh bạch không gian.

### Phút `0:45 – 1:45` | Trang 2: Khám phá Dữ liệu & Độ lệch pha Mùa mưa (EDA)
- **Thao tác:** Chuyển sang **Trang 2 (`2. Khám phá Dữ liệu & Khí hậu (EDA)`)**.
  1. Ở Tab *Hồ sơ khí hậu 63 tỉnh*, chọn biến **`Tổng lượng mưa TB năm (mm/năm)`** → chỉ vào cực đại miền Trung (**Thừa Thiên Huế `3.132,9 mm/năm`**) đối lập với **Ninh Thuận (`1.179,1 mm/năm`)**.
  2. Chuyển nhanh sang Tab *Chuỗi thời gian ngày* (khi đã nạp `weather_daily.parquet`), lọc so sánh 1 tỉnh Bắc Bộ (Hà Nội), 1 tỉnh Bắc Trung Bộ (Thừa Thiên Huế) và 1 tỉnh Nam Bộ (TP. Hồ Chí Minh) để thấy đỉnh mưa lệch pha từ tháng 8 sang tháng 10–11 cùng đơn vị chuẩn (`°C`, `mm`, `giờ >= 0,1 mm/h`, `km/h`).

### Phút `1:45 – 2:30` | Trang 3: Phân cụm Vùng Khí hậu Không Giám sát
- **Thao tác:** Chuyển sang **Trang 3 (`3. Phân cụm Vùng Khí hậu (TV3)`)**.
  - *Trường hợp đã nhận gói `H05` thật từ TV3:* Chỉ vào 3 thẻ chỉ số (`Silhouette`, `Davies–Bouldin`, `Calinski–Harabasz`), bản đồ phân cụm 63 tỉnh join 1-1 theo `city_id` và biểu đồ hồ sơ cụm — nhấn mạnh ứng dụng chỉ đọc nhãn cụm đã khóa, không fit lại thuật toán khi mở trang.
  - *Trường hợp TV3 chưa kịp bàn giao `H05`:* Chỉ trực tiếp vào bảng chẩn đoán `BLOCKED (H05 — Chủ gói: TV3)` để minh họa quy tắc kỷ luật kỹ thuật của hệ thống: không tự động chạy phân cụm tạm hay lấy dữ liệu giả thế vào kết quả thật.

### Phút `2:30 – 4:00` | Trang 4: Suy luận Dự đoán Mưa Ngày Kế Tiếp & 3 Lớp Cảnh báo Rủi ro *(Trọng tâm Demo)*
- **Thao tác:** Chuyển sang **Trang 4 (`4. Dự đoán Mưa Ngày Kế Tiếp (TV4)`)**.
  1. **Minh họa Suy luận 1 tỉnh từ cửa sổ 8 ngày lịch sử:**
     - Chọn một tỉnh thuộc cặp trùng ô lưới, ví dụ **`Bình Dương (binh_duong)`**, chọn ngày quan sát trong năm 2024.
     - Chỉ vào kết quả: hệ thống cắt đúng **8 ngày liên tiếp `[obs_date - 7 .. obs_date]`** đủ 24 giờ, loại bỏ mọi cột nhãn và gọi trực tiếp API `build_single_city_inference_row` → `predict_rain` của TV4.
     - Chỉ rõ sự phân biệt giữa **Ngày quan sát `obs_date = t` (khép sổ `23:00` giờ VN)** và **Ngày mục tiêu dự báo `target_date = t + 1`**, thanh xác suất `prob_rain` so với ngưỡng khóa **`0,46`**, dải bóng mờ bất định **`[0,36, 0,56]`**, biểu đồ lịch sử 8 ngày đầu vào và hộp ghi chú trùng lưới ERA5 với Đồng Nai.
  2. **Minh họa Suy luận toàn quốc ngoại mẫu (`2024-12-31 → 2025-01-01`):**
     - Bấm sang Tab *Dự báo 63 tỉnh từ bảng đặc trưng có sẵn (`inference_2024_12_31_features.parquet`)*.
     - Chỉ vào hộp **Cảnh báo ngoại mẫu (Out-of-sample)** tự động bật sáng: `16/63` tỉnh được dự báo mưa (`12/16` tỉnh dọc miền Trung, cao nhất Phú Yên `97,4%`, Bình Định `96,0%`, Huế `92,4%`), nhưng do ngày `2025-01-01` không có nhãn trong snapshot `v1` nên giao diện ghi rõ chỉ dùng minh họa suy luận, không tuyên bố độ chính xác.

### Phút `4:00 – 5:00` | Trang 5: Hiệu năng Holdout Niêm phong & Giới hạn Học thuật
- **Thao tác:** Chuyển sang **Trang 5 (`5. Hiệu năng Mô hình & Giới hạn`)**.
- **Lời dẫn gợi ý:**
  > *"Cuối cùng, Trang 5 đọc trực tiếp kết quả Holdout `Test 2024` đã chấm đúng 1 lần duy nhất (`PR-AUC = 0,9201`, `F1 = 0,8488`, `ECE = 0,0291`), đối sánh trung thực cả điểm mạnh lẫn điểm đánh đổi `Precision` so với `Persistence`, phân rã theo 4 mùa, 8 vùng, đối chiếu độ nhạy 60 ô lưới (`F1 = 0,8499`) và niêm yết đầy đủ 6 giới hạn của lưới tái phân tích ERA5."*
- **Kết thúc Demo:** Chỉ xuống chân trang xác nhận thời gian dựng trang `< 3,0 s` ở chế độ offline chỉ đọc.

---

## 3. Câu Hỏi Hội Đồng Thường Gặp Và Gợi Ý Trả Lời Ngắn Gọn

1. **Hỏi:** *Tại sao nhóm có 63 tỉnh/thành phố nhưng lại nhấn mạnh con số 60 ô lưới ERA5? Ba cặp tỉnh trùng nhau có làm kết quả Test 2024 bị thổi phồng không?*
   - **Trả lời:** Lưới ERA5 có bước góc `0,25°` (~`27 km`) nên 3 cặp tỉnh lân cận (Bình Dương–Đồng Nai, Nam Định–Thái Bình, Phú Thọ–Vĩnh Phúc) có tâm hành chính rơi vào cùng một nút lưới. Nhóm đã kiểm định riêng trên `60` ô lưới độc lập (`metrics_60_grids.csv`, trọng số `0,5` hoặc giữ 1 đại diện trên `21.900` mẫu): `PR-AUC` đạt `0,9210` và `F1` đạt `0,8499` (thậm chí cao hơn nhẹ `+0,0009` và `+0,0011` so với 63 tỉnh), chứng minh hiện tượng trùng lưới hoàn toàn không làm thổi phồng hiệu năng mô hình.
2. **Hỏi:** *Làm sao nhóm chắc chắn các đặc trưng trượt 3 ngày, 7 ngày và bộ tiền xử lý không bị rò rỉ thông tin từ tương lai hay từ tập Test 2024?*
   - **Trả lời:** Có 4 tầng bảo vệ được kiểm chứng bằng unit test: (1) Mọi cửa sổ trượt đều gọi `shift(1)` bên trong từng tỉnh và kiểm tra liên tục lịch trước khi tính; (2) Các ngày biên cuối năm (`2021-12-31`, `2023-12-31`) có nhãn `rain_tomorrow` rơi sang tập kế tiếp đều bị loại bỏ; (3) Pha `--stage dev` chặn đọc mọi dòng `>= 2024-01-01` ngay ở tầng I/O; (4) Khi suy luận trên Dashboard, `run_single_city_offline_inference` tước bỏ toàn bộ cột nhãn trước khi truyền đúng 8 ngày lịch sử vào `build_single_city_inference_row`.
3. **Hỏi:** *Tại sao mô hình Random Forest đạt F1 và PR-AUC cao hơn hẳn Persistence nhưng Precision (`0,8173`) lại thấp hơn nhẹ so với Persistence (`0,8279`)?*
   - **Trả lời:** Ngưỡng quyết định `0,46` được khóa trên tập Validation để tối ưu chỉ số cân bằng `F1` (chứ không chọn ngưỡng cao `> 0,50` để tối đa hóa riêng `Precision`). Tại ngưỡng `0,46`, mô hình chấp nhận giảm `1,05 điểm %` Precision để đổi lấy mức tăng mạnh `+5,52 điểm %` Recall (`0,8828` so với `0,8276` của Persistence), giúp giảm đáng kể tỷ lệ bỏ sót ngày mưa thực tế (`FN = 11,72%`) trong khi vẫn vượt xa Persistence ở khả năng xếp hạng xác suất (`PR-AUC +0,1415`, `Brier −0,0340`).

---

## 4. Phương Án Dự Phòng Khẩn Cấp Khi Sự Cố Thiết Bị (`Offline Fallback Plan`)

Trong trường hợp máy chiếu phòng bảo vệ không chạy được cổng `localhost:8501` hoặc phải chuyển gấp sang máy tính dự phòng chưa kịp chép gói `.joblib` / `.parquet` ngoài repo:

1. **Tầng dự phòng 1 — Bản đồ Thời tiết Tương tác HTML độc lập (Không cần Python server):**
   - Mở trực tiếp tệp tự chứa [`reports/figures/eda/vietnam_interactive_weather_map.html`](../reports/figures/eda/vietnam_interactive_weather_map.html) trên trình duyệt (đã nhúng sẵn GeoJSON 63 tỉnh + Hoàng Sa & Trường Sa cùng 17 lớp thời gian).
2. **Tầng dự phòng 2 — Bộ 20+ Biểu đồ PNG độ phân giải cao lưu sẵn trong Git:**
   - Kiểm định chất lượng (`5` hình): `reports/figures/data_quality/dq01..dq05.png`
   - Khám phá khí hậu EDA (`9` hình): `reports/figures/eda/eda01..eda09.png`
   - Phân cụm khí hậu TV3: `reports/figures/clustering/*.png` *(bổ sung ngay khi nhận `H05`)*
   - Dự đoán mưa & Holdout Test 2024 (`6` hình): `reports/figures/prediction/*.png`
3. **Tầng dự phòng 3 — Ảnh chụp & Video quay màn hình (`Screen Recording`):**
   - Trước ngày nộp `H08`, TV5 cùng TV1 quay một video MP4 ngắn (`2–3 phút`, `1080p`, không âm thanh nền gây nhiễu) và chụp `5` ảnh màn hình của 5 trang Dashboard ở chế độ `STRICT CONTRACT` với đầy đủ dữ liệu thật, lưu vào thư mục gói nộp nội bộ `demo_backup/` kèm trong gói `H08`.

---

## 5. Checklist Nghiệm Thu Và Đóng Gói Bản Nộp Cuối `H08` (`TV1 + TV5`)

Chỉ đánh dấu hoàn tất cổng **`G5 Final Submission`** khi toàn bộ các mục dưới đây đạt trạng thái `[x]`:

### 5.1. Bảng tổng hợp trạng thái Ma trận bàn giao `H01` – `H08`
| Mã gói | Luồng bàn giao | Reviewer chuyên môn | Biên bản SHA-256 | Trạng thái hiện tại |
|---|---|---|---|---|
| `H01` | `TV1 → TV2` (15 hourly + metadata + manifest nguồn) | TV2 kiểm nhận | [`reports/handoff_receipts/H01_receipt.md`](../reports/handoff_receipts/H01_receipt.md) | `[ ] ACCEPTED` *(TV1 đã lập biên bản đủ 15 SHA-256; chờ TV2 ký xác nhận)* |
| `H02` | `TV2 → TV3` (`tv3_clustering/` climate profiles) | TV1 review; TV3 kiểm nhận | `reports/handoff_receipts/H02_receipt.md` | `[ ] ACCEPTED` |
| `H03` | `TV2 → TV4` (`tv4_prediction/` 35 cột + split summary) | TV1 review; TV4 kiểm nhận | `reports/handoff_receipts/H03_receipt.md` | `[ ] ACCEPTED` |
| `H04` | `TV2 → TV5` (`weather_daily` 22 cột + quality + EDA) | TV1 review; TV5 kiểm nhận | `reports/handoff_receipts/H04_receipt.md` | `[ ] ACCEPTED` |
| `H05` | `TV3 → TV5` (Nhãn/hồ sơ cụm, model, metrics, hình) | TV4 review; TV5 kiểm nhận | `reports/handoff_receipts/H05_receipt.md` | `[ ] ACCEPTED` |
| `H06` | `TV4 → TV5` (Bộ 12 tệp model mưa + hình + API) | TV3 review; TV5 kiểm nhận; TV1 đối chiếu | `reports/handoff_receipts/H06_receipt.md` | `[ ] ACCEPTED` |
| `H07` | `TV1–TV4 → TV5` (Báo cáo chuyên môn & nội dung slide) | Tác giả ký duyệt sau biên tập | Phụ lục [`docs/final_report.md`](final_report.md) | `[ ] ACCEPTED` |
| `H08` | `TV1 + TV5 → Cả nhóm` (Bản tích hợp nộp cuối & demo) | TV2–TV4 đối soát số liệu; cả nhóm xác nhận | Manifest gói nộp `H08` | `[ ] ACCEPTED` |

### 5.2. Checklist rà soát kỹ thuật & an toàn thông tin trước khi đóng gói `H08`
- [ ] Đã điền đầy đủ **Mục 16 `task.md`** (họ tên thật tương ứng `TV1–TV5`, commit chốt bản nộp, ngày kiểm nhận thực tế).
- [ ] Chạy `python scripts/verify_tv5_handoffs.py --strict-exit-code` trên máy demo trả về mã thoát **`0`** (`H04`, `H05`, `H06` đều `READY`).
- [ ] Chạy `python -m pytest --strict-markers -q` đạt **`100% PASSED`**.
- [x] **Phần TV1 trong `H07` đã hoàn tất:** [`docs/tv1_report_section.md`](tv1_report_section.md), Chương 2 [`docs/final_report.md`](final_report.md), Slide 3 [`docs/slide_deck.md`](slide_deck.md), đối chiếu [`docs/number_reconciliation_matrix.md`](number_reconciliation_matrix.md), biên bản [`H01_receipt.md`](../reports/handoff_receipts/H01_receipt.md) và hồ sơ điều phối [`TV1_integration_and_handoff_tracker.md`](../reports/handoff_receipts/TV1_integration_and_handoff_tracker.md).
- [ ] Toàn bộ ô `[BLOCKED / CHỜ BÀN GIAO]` còn lại của TV3 (Chương 4, Slide 8–9, Mục 2.3 `docs/number_reconciliation_matrix.md`) đã được tích hợp sau khi TV4 review `H05` và có chữ ký xác nhận của chính tác giả (`TV2`, `TV3`, `TV4`).
- [ ] Không sửa đổi `locked_selection.json`, không sửa đường dẫn tuyệt đối trong holdout receipt gốc của TV4 và không chấm lại `Test 2024`.
- [ ] Đã kiểm tra bảo mật toàn bộ kho mã và tài liệu nộp: **không chứa token, mật khẩu, khóa API, đường dẫn nhạy cảm hay dữ liệu/model nhị phân nặng bị commit nhầm vào Git**.
- [ ] Đã xuất bản PDF của Báo cáo tổng kết, bản PDF/PPTX của bộ 16 Slide và lưu kèm thư mục ảnh/video dự phòng `demo_backup/`.
