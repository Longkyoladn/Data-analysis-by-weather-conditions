# Báo Cáo Chuyên Môn Thành Viên 3 (TV3): Phân Cụm Và Diễn Giải Vùng Khí Hậu

> **Phạm vi tài liệu:** nội dung chuyên môn của **TV3** theo Mục 5.3, 8.5 và 8.6 của `task.md`, để **TV5** biên tập vào Chương 4 của báo cáo tổng kết và slide 8–9.
> - **Phiên bản dữ liệu (`dataset_version`):** `era5_hourly_vietnam_63_locations_2010_2024_v1`
> - **Phiên bản mô hình (`model_version`):** `kmeans_k5_17feat_v1` (K-Means, `k = 5`, 17 đặc trưng, `random_state = 42`)
> - **Đầu vào:** gói `H02` của TV2, `data/PROCESSED/tv3_clustering/city_climate_profiles.csv` (63 tỉnh × 22 đặc trưng), `city_climate_profiles_by_period.csv` (cùng 22 đặc trưng cho 3 giai đoạn 5 năm) và `city_metadata.csv`
> - **Notebook đi kèm:** `notebooks/03_clustering.ipynb`
> - **Trạng thái:** đủ nội dung theo Mục 8.5 `task.md`, **chờ TV4 review**.

---

## 1. Dữ Liệu Và Lựa Chọn Đặc Trưng (`CLU-01`, `CLU-02`)

### 1.1. Kiểm tra đầu vào

Trước khi phân cụm, `load_inputs` kiểm tra gói `H02` và dừng nếu sai:

- Đúng 63 `city_id`, không trùng, khớp giữa `city_climate_profiles.csv` và `city_metadata.csv`.
- `dataset_version` đúng phiên bản hiện hành.
- Đủ 22 đặc trưng như TV2 bàn giao, không có giá trị null hoặc vô hạn.

### 1.2. Nguyên tắc không ép cụm theo địa lý

`city_id`, tên tỉnh, `region`, `latitude`, `longitude` và `elevation` **không đưa vào mô hình**. Metadata địa lý chỉ dùng sau khi phân cụm, để vẽ bản đồ và so sánh với vùng hành chính.

Ngoại lệ duy nhất: tọa độ được dùng để **nhận ra 3 cặp tỉnh dùng chung một ô lưới ERA5**, nhờ đó mô hình fit trên 60 ô lưới duy nhất (Mục 2.2). Tọa độ không phải đặc trưng của mô hình.

### 1.3. Loại bỏ đặc trưng

Từ 22 đặc trưng, nhóm giữ lại **17** theo hai quy tắc, áp dụng theo thứ tự ưu tiên diễn giải cố định trong `src/clustering/pipeline.py`:

| Đặc trưng bị loại | Lý do | Giữ lại thay thế | Tương quan |
|---|---|---|---|
| `pressure_mean_annual` | Đại diện cho độ cao (r = −0,93 với độ cao) | — | — |
| `temp_min_mean` | Trùng thông tin | `temp_mean_annual` | 0,976 |
| `temp_std_daily` | Trùng thông tin | `temp_annual_range` | 0,999 |
| `wind_speed_mean_annual` | Trùng thông tin | `wind_speed_max_mean` | 0,988 |
| `wind_speed_max_p95` | Trùng thông tin | `wind_speed_max_mean` | 0,972 |

- **Quy tắc 1:** loại `pressure_mean_annual` vì áp suất bề mặt gần như là hàm của độ cao. Giữ biến này là gián tiếp đưa địa hình vào mô hình.
- **Quy tắc 2:** khi hai biến có `|r| ≥ 0,95`, chỉ giữ biến đứng trước trong thứ tự ưu tiên. Giữ cả hai thì yếu tố đó bị tính trọng số gấp đôi.

**17 đặc trưng cuối cùng:**

| Nhóm | Đặc trưng |
|---|---|
| Nhiệt độ | `temp_mean_annual`, `temp_annual_range`, `diurnal_temp_range_mean`, `temp_max_mean` |
| Mưa | `precip_annual_mean_mm`, `rainy_days_per_year`, `heavy_rain_days_per_year`, `precip_seasonality_index`, `dry_months_count`, `top3_wettest_months_ratio`, `precip_annual_std_mm`, `precip_std_daily` |
| Ẩm, mây, bức xạ | `humidity_mean_annual`, `cloud_cover_mean_annual`, `solar_radiation_daily_mean_mj`, `tcwv_mean_annual` |
| Gió | `wind_speed_max_mean` |

Các đặc trưng có đơn vị khác nhau (°C, mm, %, km/h, MJ/m²) nên được chuẩn hóa bằng `StandardScaler` trước khi phân cụm. Scaler được lưu cùng mô hình (Mục 6).

---

## 2. Phương Pháp (`CLU-03`, `CLU-04`)

### 2.1. Thuật toán so sánh

| Thuật toán | Tham số | Ghi chú |
|---|---|---|
| K-Means | `k = 2..7`, `n_init = 50`, `random_state = 42` | Có tâm cụm, nên tính được `distance_to_centroid` |
| Agglomerative Clustering | `k = 2..7`, `linkage = "ward"` | Phân cấp, không có tâm cụm và không có `predict` |

Ba chỉ số đánh giá:

- **Silhouette:** từ −1 đến 1, càng cao càng tốt. Đo mức một tỉnh gần cụm của mình hơn cụm gần nhất.
- **Davies–Bouldin:** càng thấp càng tốt. Đo mức chồng lấn giữa các cụm.
- **Calinski–Harabasz:** càng cao càng tốt. Tỷ số phương sai giữa các cụm trên phương sai trong cụm.

### 2.2. Fit trên 60 ô lưới

Ba cặp tỉnh dùng chung một ô lưới ERA5 nên có dữ liệu **giống hệt nhau**:

- Bình Dương và Đồng Nai
- Nam Định và Thái Bình
- Phú Thọ và Vĩnh Phúc

Nếu fit trên 63 tỉnh, mỗi ô lưới này bị tính hai lần. Vì vậy scaler và mô hình được fit trên **60 ô lưới duy nhất**, rồi gán nhãn cho đủ 63 tỉnh bằng `predict`. Mọi chỉ số chính trong báo cáo này tính trên 60 ô lưới.

### 2.3. Đánh số cụm

K-Means đánh số cụm tùy ý. Để kết quả ổn định giữa các lần chạy, `cluster_id` được đánh lại theo **nhiệt độ trung bình năm tăng dần**: cụm 0 mát nhất, cụm 4 nóng nhất.

---

## 3. Lựa Chọn Số Cụm

| Thuật toán | k | Silhouette ↑ | Davies–Bouldin ↓ | Calinski–Harabasz ↑ | Cụm nhỏ nhất (ô lưới) |
|---|---|---|---|---|---|
| K-Means | 2 | 0,271 | 1,446 | 21,17 | 24 |
| Ward | 2 | 0,257 | 1,485 | 19,05 | 23 |
| K-Means | 3 | 0,326 | 1,205 | 21,49 | 9 |
| Ward | 3 | 0,305 | 1,232 | 19,39 | 7 |
| K-Means | 4 | 0,359 | 1,037 | **23,31** | 7 |
| Ward | 4 | 0,337 | 1,091 | 21,27 | 7 |
| **K-Means** | **5** | **0,376** | **1,022** | **23,31** | **6** |
| Ward | 5 | 0,360 | 1,027 | 21,76 | 6 |
| K-Means | 6 | 0,367 | 1,047 | 22,66 | 4 |
| Ward | 6 | 0,379 | 1,046 | 22,63 | 5 |
| K-Means | 7 | 0,372 | 1,042 | 20,78 | 3 |
| Ward | 7 | 0,370 | 0,946 | 20,87 | 2 |

*Nguồn: `models/clustering/model_comparison.csv`; hình `reports/figures/clustering/clu01_k_selection.png`.*

**Lựa chọn: K-Means, `k = 5`.**

- Trong các mô hình K-Means, `k = 5` có Silhouette cao nhất và Davies–Bouldin thấp nhất. Calinski–Harabasz ngang `k = 4` (23,308 so với 23,309).
- **Ward `k = 6`** có Silhouette nhỉnh hơn (0,379), nhưng Davies–Bouldin và Calinski–Harabasz kém hơn K-Means `k = 5`.
- **Ward `k = 7`** có Davies–Bouldin thấp nhất bảng (0,946), nhưng có cụm chỉ gồm 2 ô lưới, quá nhỏ để diễn giải.
- K-Means `k = 5` ổn định (Mục 4) và cho 5 cụm dễ giải thích về khí hậu (Mục 5).

Silhouette 0,376 cho thấy các cụm **chỉ tách biệt ở mức vừa phải**. Đây là đặc điểm thật của dữ liệu: khí hậu Việt Nam thay đổi dần theo không gian, không có ranh giới rõ hẳn.

Trên 63 tỉnh (tính cả 3 tỉnh trùng lưới), mô hình đạt Silhouette 0,387, Davies–Bouldin 1,022, Calinski–Harabasz 24,90. Các số này được ghi kèm trong `metrics.json` (`scores_on_63_locations`) nhưng không dùng để chọn mô hình.

---

## 4. Độ Ổn Định (`CLU-05`)

### 4.1. Theo seed, lấy mẫu con và thuật toán

Độ ổn định đo bằng **ARI** (Adjusted Rand Index): bằng 1 khi hai cách chia cụm giống hệt nhau, gần 0 khi trùng nhau chỉ do ngẫu nhiên.

| k | ARI thấp nhất qua 30 seed | ARI trung bình khi lấy mẫu 80% | ARI so với Ward |
|---|---|---|---|
| 2 | 1,000 | 0,958 | 0,689 |
| 3 | 0,940 | 0,878 | 0,874 |
| 4 | 1,000 | 0,926 | 0,812 |
| **5** | **1,000** | **0,929** | **0,914** |
| 6 | 0,890 | 0,877 | 0,929 |
| 7 | 0,727 | 0,798 | 0,883 |

*Nguồn: `models/clustering/stability.csv`.*

- **Theo seed:** K-Means `k = 5` chạy lại với 30 seed khác nhau cho cùng một kết quả.
- **Lấy mẫu con:** bỏ ngẫu nhiên 20% số ô lưới, chuẩn hóa và phân cụm lại, lặp 200 lần. ARI trung bình đạt 0,929.
- **Theo thuật toán:** Ward cho kết quả gần giống K-Means (ARI 0,914).
- So sánh: `k = 7` kém ổn định rõ, ARI thấp nhất theo seed chỉ còn 0,727.

### 4.2. Ba cặp tỉnh trùng ô lưới

Ba cặp tỉnh dùng chung ô lưới luôn được gán cùng cụm. Điều này được kiểm tra trong `tests/test_clustering.py` và trong bộ kiểm nhận `H05` của TV5.

### 4.3. Theo giai đoạn

TV2 cung cấp 22 đặc trưng tính riêng cho 2010–2014, 2015–2019 và 2020–2024. Với mỗi giai đoạn, dữ liệu được chuẩn hóa và phân cụm lại từ đầu trên 60 ô lưới, dùng đúng 17 đặc trưng và `k = 5` của mô hình chính. Nhãn thu được đem so với nhãn toàn kỳ.

| Giai đoạn | ARI so với toàn kỳ | Số tỉnh đổi cụm | Tỉnh đổi cụm (toàn kỳ → giai đoạn) |
|---|---|---|---|
| 2010–2014 | 0,914 | 2 | Khánh Hòa (4 → 3), Ninh Thuận (4 → 1) |
| 2015–2019 | 0,964 | 1 | Lạng Sơn (0 → 2) |
| 2020–2024 | 0,964 | 1 | Hòa Bình (2 → 0) |

| Cặp giai đoạn | ARI |
|---|---|
| 2010–2014 và 2015–2019 | 0,878 |
| 2010–2014 và 2020–2024 | 0,876 |
| 2015–2019 và 2020–2024 | 0,931 |
| *Trung bình* | *0,895* |

*Nguồn: `models/clustering/period_stability.csv` và `period_pairwise_ari.csv`.*

- **Cấu trúc 5 cụm giữ được qua thời gian:** mỗi giai đoạn chỉ có 1–2 trong 63 tỉnh đổi cụm, và không tỉnh nào đổi ở nhiều hơn một giai đoạn.
- **Tỉnh đổi cụm phần lớn là tỉnh vốn nằm ở rìa cụm:** Lạng Sơn có Silhouette thấp nhất (−0,071), Khánh Hòa thấp thứ ba (0,057), Ninh Thuận xa tâm cụm nhất (Mục 5.4).
- **Cách đọc ARI:** mỗi giai đoạn là một phần của toàn kỳ, nên ARI so với toàn kỳ có xu hướng cao. ARI giữa các cặp giai đoạn (trung bình 0,895) là thước đo chặt hơn vì các giai đoạn không trùng năm.

---

## 5. Kết Quả Và Diễn Giải Cụm (`CLU-06`)

### 5.1. Hồ sơ 5 cụm

| Cụm | Tên | Số tỉnh | Nhiệt độ TB (°C) | Biên độ năm (°C) | Biên độ ngày (°C) | Mưa năm (mm) | Ngày mưa/năm | Tháng khô | Bức xạ (MJ/m²/ngày) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | Mát ẩm, nhiều ngày mưa | 7 | 21,2 | 11,4 | 6,7 | 2.099 | 234 | 1,1 | 14,0 |
| 1 | Ít mưa, biên độ nhiệt ngày lớn | 6 | 23,5 | 6,1 | 8,4 | 1.698 | 189 | 4,5 | 16,9 |
| 2 | Biên độ nhiệt năm lớn, ít nắng | 19 | 24,5 | 13,1 | 5,7 | 1.930 | 176 | 3,7 | 13,7 |
| 3 | Mưa nhiều, không có tháng khô | 9 | 26,0 | 8,6 | 4,7 | 2.523 | 225 | 0,0 | 16,6 |
| 4 | Nóng quanh năm, nhiều nắng | 22 | 27,6 | 3,0 | 5,9 | 1.996 | 222 | 3,2 | 18,3 |
| | *Trung bình 63 tỉnh* | | *25,3* | *8,1* | *6,0* | *2.035* | *207* | *2,8* | *16,0* |

*Nguồn: `models/clustering/cluster_profiles.csv`; hình `clu04_profiles.png` (z-score của cả 17 đặc trưng).*

| Cụm | Các tỉnh/thành |
|---|---|
| 0 | Bắc Kạn, Cao Bằng, Hà Giang, Lai Châu, Lào Cai, Lạng Sơn, Lâm Đồng |
| 1 | Điện Biên, Sơn La, Gia Lai, Kon Tum, Đắk Lắk, Đắk Nông |
| 2 | Bắc Giang, Bắc Ninh, Hà Nam, Hà Nội, Hòa Bình, Hưng Yên, Hải Dương, Hải Phòng, Nam Định, Nghệ An, Ninh Bình, Phú Thọ, Quảng Ninh, Thanh Hóa, Thái Bình, Thái Nguyên, Tuyên Quang, Vĩnh Phúc, Yên Bái |
| 3 | Hà Tĩnh, Quảng Bình, Quảng Trị, Thừa Thiên Huế, Đà Nẵng, Quảng Nam, Quảng Ngãi, Bình Định, Phú Yên |
| 4 | An Giang, Bà Rịa - Vũng Tàu, Bạc Liêu, Bến Tre, Bình Dương, Bình Phước, Bình Thuận, Cà Mau, Cần Thơ, Đồng Nai, Đồng Tháp, Hậu Giang, Khánh Hòa, Kiên Giang, Long An, Ninh Thuận, Sóc Trăng, Tây Ninh, Tiền Giang, TP. Hồ Chí Minh, Trà Vinh, Vĩnh Long |

*Bản đồ: `reports/figures/clustering/clu03_map.png`.*

### 5.2. Diễn giải

- **Cụm 0 – Mát ẩm, nhiều ngày mưa:** lạnh nhất, ẩm nhất (83,2%), nhiều ngày mưa nhất, gió yếu nhất. Mùa mưa ít tập trung (chỉ số mùa vụ thấp nhất), gần như không có tháng khô.
- **Cụm 1 – Ít mưa, biên độ nhiệt ngày lớn:** mưa ít nhất, mùa khô dài nhất (4,5 tháng), ít mây và ít ẩm. Ngày nóng, đêm mát rõ rệt (biên độ ngày 8,4°C).
- **Cụm 2 – Biên độ nhiệt năm lớn, ít nắng:** mùa đông lạnh rõ nhất (biên độ năm 13,1°C), ít ngày mưa nhất và ít bức xạ nhất. Đây là đặc trưng của khí hậu có mùa đông lạnh ở Bắc Bộ và Bắc Trung Bộ.
- **Cụm 3 – Mưa nhiều, không có tháng khô:** mưa nhiều nhất, không có tháng nào dưới 60 mm. Lượng mưa giữa các năm dao động mạnh nhất (độ lệch chuẩn 504 mm/năm, gần gấp đôi trung bình), phù hợp với ảnh hưởng của bão và áp thấp ở duyên hải miền Trung.
- **Cụm 4 – Nóng quanh năm, nhiều nắng:** nóng nhất, biên độ năm chỉ 3,0°C, bức xạ cao nhất. Đây là khí hậu nhiệt đới gần xích đạo của Nam Bộ.

### 5.3. So sánh với 8 vùng hành chính

Mức trùng khớp giữa cụm và vùng hành chính đạt **ARI = 0,415**. Mô hình không dùng địa lý nhưng vẫn tìm lại được các vùng lớn:

- Toàn bộ Đông Nam Bộ (6 tỉnh) và ĐBSCL (13 tỉnh) vào cụm 4.
- Toàn bộ Đồng bằng sông Hồng (10 tỉnh) vào cụm 2.

Cụm cũng chỉ ra những nhóm vượt ranh giới vùng:

- **Cụm 1 gộp Tây Nguyên với Tây Bắc:** Gia Lai, Kon Tum, Đắk Lắk, Đắk Nông đi cùng Điện Biên và Sơn La. Các tỉnh này xa nhau nhưng giống nhau ở mùa khô dài và biên độ nhiệt ngày lớn.
- **Duyên hải Nam Trung Bộ bị tách đôi:** Đà Nẵng đến Phú Yên vào cụm 3, còn Khánh Hòa, Ninh Thuận, Bình Thuận vào cụm 4.
- **Bắc Trung Bộ bị tách đôi:** Thanh Hóa, Nghệ An vào cụm 2, còn Hà Tĩnh đến Thừa Thiên Huế vào cụm 3.

### 5.4. Tỉnh chuyển tiếp

Silhouette của từng tỉnh cho biết tỉnh đó thuộc cụm rõ đến đâu. Giá trị gần 0 hoặc âm nghĩa là tỉnh nằm giữa hai cụm.

- **Lạng Sơn (Silhouette −0,071):** được gán vào cụm 0 nhưng có mùa đông lạnh (biên độ năm 13,7°C) giống cụm 2 hơn.
- **Đắk Nông (−0,021):** nằm giữa cụm 1 và cụm 4.
- **Lâm Đồng (cụm 0):** mát (20,5°C) và ẩm (85%) như vùng núi phía Bắc, nhưng biên độ năm chỉ 3,7°C so với 11,4°C của cụm. Tỉnh này giống cụm 0 về độ mát ẩm, không giống về mùa.

Các tỉnh xa tâm cụm nhất (`distance_to_centroid`, đơn vị độ lệch chuẩn) là Ninh Thuận (4,96) và Bà Rịa - Vũng Tàu (4,87) ở cụm 4, Đắk Lắk (4,15) ở cụm 1. Đây là các tỉnh có khí hậu riêng nhất trong cụm của mình.

### 5.5. Trực quan hóa PCA

Hình `clu02_pca.png` chiếu 63 tỉnh lên hai thành phần chính. Hai thành phần này giải thích 55,0% phương sai (PC1 30,9%, PC2 24,1%). PCA **chỉ dùng để trực quan hóa**, không dùng để chọn mô hình.

---

## 6. Hiện Vật Bàn Giao (`H05`, `CLU-07`)

### 6.1. Danh sách tệp

| Tệp | Nội dung | Trong Git |
|---|---|---|
| `models/clustering/cluster_assignments.csv` | 63 dòng: `dataset_version, model_version, city_id, cluster_id, distance_to_centroid` | Có |
| `models/clustering/cluster_profiles.csv` | 5 dòng: `cluster_id, cluster_label, city_count` và trung bình 17 đặc trưng | Có |
| `models/clustering/metrics.json` | Phiên bản, thuật toán, tham số, scaler, danh sách đặc trưng, 3 chỉ số, độ ổn định, môi trường | Có |
| `models/clustering/model_comparison.csv` | Bảng so sánh ở Mục 3 | Có |
| `models/clustering/stability.csv` | Bảng độ ổn định ở Mục 4.1 | Có |
| `models/clustering/period_stability.csv` | ARI và tỉnh đổi cụm của từng giai đoạn ở Mục 4.3 | Có |
| `models/clustering/period_pairwise_ari.csv` | ARI giữa các cặp giai đoạn ở Mục 4.3 | Có |
| `models/clustering/dropped_features.csv` | Bảng đặc trưng bị loại ở Mục 1.3 | Có |
| `models/clustering/clustering_bundle.joblib` | Pipeline `StandardScaler` + `KMeans`, bảng đổi số cụm, danh sách đặc trưng, phiên bản | **Không**, gửi qua kênh nội bộ kèm SHA-256 |
| `reports/figures/clustering/clu01..clu04_*.png` | So sánh `k`, PCA, bản đồ, hồ sơ cụm | Có |

### 6.2. Cách dùng cho TV5

- Join `cluster_assignments.csv` với `configs/locations.csv` theo `city_id` (quan hệ 1–1, đủ 63 tỉnh).
- Lấy tên cụm từ `cluster_profiles.csv` theo `cluster_id`.
- Dashboard **chỉ đọc** các tệp trên, không fit lại mô hình.
- `clustering_bundle.joblib` chỉ cần khi muốn tái lập hoặc kiểm tra. `predict` của pipeline trả về số cụm gốc của K-Means; cần đổi sang `cluster_id` bằng `cluster_id_map` trong bundle.

---

## 7. Tái Lập Và Kiểm Thử

```bash
python scripts/run_clustering.py          # tạo lại toàn bộ models/clustering/ và 4 hình
python -m pytest tests/test_clustering.py -q
python scripts/verify_tv5_handoffs.py     # bộ kiểm nhận H05 của TV5
```

- Thời gian chạy khoảng 45 giây, chủ yếu cho phần kiểm tra độ ổn định.
- Môi trường tạo kết quả: Python 3.14.7, scikit-learn 1.10.0 (ghi trong `metrics.json`). README và CI của dự án dùng Python 3.13.
- 9 test trong `tests/test_clustering.py` kiểm tra:
  - Không có đặc trưng địa lý trong mô hình.
  - `cluster_assignments.csv` đúng hợp đồng Mục 5.3.
  - Ba cặp tỉnh trùng ô lưới cùng cụm.
  - Tên cụm khớp đặc điểm của cụm.
  - Chạy lại cho cùng kết quả.
  - Kết quả ổn định qua 3 giai đoạn (ARI so với toàn kỳ trên 0,9, tối đa 2 tỉnh đổi cụm).
  - Trung bình 3 giai đoạn khớp với bảng 15 năm của TV2.
  - Thiếu tỉnh, kể cả trong một giai đoạn, thì dừng với lỗi.

---

## 8. Giới Hạn

1. **Cụm chỉ tách biệt vừa phải** (Silhouette 0,376), và có tỉnh chuyển tiếp nằm giữa hai cụm (Mục 5.4).
2. **Kết quả phụ thuộc bộ đặc trưng.** Trong thử nghiệm phụ dùng đủ 22 biến, `k = 6` cho chỉ số tốt hơn `k = 5`. Thử nghiệm này chưa nằm trong script chính thức.
3. **Không có thông tin về thời điểm mùa mưa.** Các đặc trưng cho biết mưa nhiều hay ít, tập trung hay đều, nhưng không cho biết đỉnh mưa rơi vào tháng nào. Vì vậy chưa phân biệt được mùa mưa Thu–Đông của miền Trung với mùa mưa hè của miền Bắc.
4. **Độ phân giải ERA5 khoảng 27 km** làm trơn địa hình. Ba cặp tỉnh dùng chung ô lưới có dữ liệu giống hệt nhau.
5. **Mỗi giai đoạn chỉ có 5 năm**, nên các đặc trưng về dao động giữa các năm (như `precip_annual_std_mm`) nhiễu hơn so với toàn kỳ. Kiểm tra ở Mục 4.3 cho thấy cụm ổn định trong 2010–2024, không phải bằng chứng về xu hướng khí hậu dài hạn.
6. **Tên cụm do nhóm đặt** dựa trên đặc trưng nổi bật, không phải phân loại khí hậu chuẩn như Köppen.

---

## 9. Đối Chiếu Tiêu Chí Nghiệm Thu TV3 (`task.md` Mục 8.5)

| Tiêu chí | Trạng thái | Bằng chứng |
|---|---|---|
| So sánh ít nhất 2 thuật toán và giải thích lựa chọn số cụm | **Đạt** | Mục 3, `model_comparison.csv`, `clu01_k_selection.png` |
| Đủ 3 chỉ số, kiểm tra độ ổn định và nhận xét trùng lưới | **Đạt** | Mục 3, 4.1, 4.2, 4.3 |
| Đúng 63 địa điểm, không dùng nhãn vùng để ép cụm | **Đạt** | Mục 1.2, `tests/test_clustering.py` |
| Có nhãn, hồ sơ cụm, model/preprocessor, hình và hướng dẫn | **Đạt** | Mục 6, 7 |
| TV4 review chuyên môn; TV5 nhận và hiển thị được mà không fit lại | **Chưa** | Bộ kiểm nhận của TV5 đã báo `H05: READY`; còn chờ TV4 review và TV5 kiểm nhận |
