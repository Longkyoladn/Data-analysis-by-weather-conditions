# Phiếu Gửi Gói `H05` (`TV3 → TV5`)

> Phiếu của **người gửi**. Biên bản kiểm nhận chính thức `H05_receipt.md` do TV5 xuất bằng `scripts/verify_tv5_handoffs.py`, sau khi TV4 review.

```text
Mã bàn giao / đầu việc: H05 / CLU-01..07 (Phân cụm khí hậu 63 tỉnh)
Người gửi: TV3
Người nhận: TV5
Reviewer chuyên môn: TV4 — [CHỜ REVIEW]
Ngày gửi / ngày kiểm nhận: [ĐIỀN KHI GỬI] / [CHỜ TV5]
Commit code: 9fe15d4 (nhánh feat/tv3-period-stability)
dataset_version: era5_hourly_vietnam_63_locations_2010_2024_v1
model_version: kmeans_k5_17feat_v1
Kênh/vị trí trao đổi nội bộ: kho Git nhóm; riêng clustering_bundle.joblib gửi qua kênh nội bộ vì không đưa lên Git
Mapping thư mục nguồn → đích: models/clustering/ và reports/figures/clustering/ → giữ nguyên
Môi trường thư viện: Python 3.14.7, scikit-learn 1.10.0
Cách kiểm tra: python scripts/verify_tv5_handoffs.py (kỳ vọng H05 READY, 63/63 tỉnh, 5 cụm)
Kết quả trên máy nhận: [CHỜ TV5]
Bằng chứng kiểm tra: 9/9 test phân cụm đạt; bộ kiểm nhận trên máy TV3 báo H05 READY
Lỗi/giới hạn còn lại: xem docs/tv3_report_section.md Mục 8
```

## Tệp và checksum

Checksum của CSV và JSON tính với xuống dòng LF, đúng như nội dung lưu trong Git.

| Tệp | SHA-256 |
|---|---|
| `models/clustering/cluster_assignments.csv` | `0f0692095fd5145417963fdbf3e23d9052f0de97be53fa06fb786361749036c3` |
| `models/clustering/cluster_profiles.csv` | `72c7cf5a0214d1bf7ab5d4c3bd07edf1a814f1c1fbd11d566b63511913810d67` |
| `models/clustering/metrics.json` | `7271dde4d24c962af772c6f1602ab3b1de303af6205faa9a94e4f11076afb074` |
| `models/clustering/model_comparison.csv` | `1e9445786c052211b5d6555b84a0fb56f94cc71871811e3b9849bf38ed929274` |
| `models/clustering/stability.csv` | `f9e3e72c04c37f0e763eed1dba7dcf3532d6ba5c57f258dc86a4851f2e1222db` |
| `models/clustering/period_stability.csv` | `1d98d8924d3036c1cc10d426d581f69e129de8cd590ffe6c9a637bc847d87382` |
| `models/clustering/period_pairwise_ari.csv` | `c3ab1af4c98b37e9e136a84758e4d82643ccf1efa3d6d5cdb87ec342528a2bde` |
| `models/clustering/dropped_features.csv` | `f7ce78a60d9611bc53492ad3ad23a79e31798491bcafe8b7b0cef4d652cbcfa1` |
| `models/clustering/clustering_bundle.joblib` *(ngoài Git, 3.712 byte)* | `b3409db03f900cc1a9be01379c7e826582ba83d79fe73765f0a93fbd52e72db0` |
| `reports/figures/clustering/clu01_k_selection.png` | `24a1455b663f5359791a4295b3dcf19884db77aba085ec0e5ffac9e0ecc2658e` |
| `reports/figures/clustering/clu02_pca.png` | `56e29627f2fcc49df5a347706321a54d6c8b4969116e3ba0bbe3443cbde8b434` |
| `reports/figures/clustering/clu03_map.png` | `54aff91e55f6bac8b1469c86a7eb51b87ef15e4c173c02bcb656c4adb2a532a8` |
| `reports/figures/clustering/clu04_profiles.png` | `dd41b3f192b8b1d673e195db126cb5b0b7904bfc26194e6498431d1fc812979a` |

## Đề nghị TV5 sửa trong báo cáo và slide LaTeX

Sửa xong cần biên dịch lại `reports/final_report.pdf` và `reports/presentation_slides.pdf`.

| Vị trí | Đang viết | Đề nghị | Lý do |
|---|---|---|---|
| `report.tex`, đoạn sau Hình `fig:clu01` | "Silhouette đạt đỉnh 0,3764 ... Davies--Bouldin đạt đáy 1,0225" | "Trong các mô hình K-Means, $k = 5$ có Silhouette cao nhất (0,3764) và Davies--Bouldin thấp nhất (1,0225)" | Ward `k = 6` có Silhouette 0,3792 và Ward `k = 7` có Davies–Bouldin 0,9458 |
| `report.tex`, đoạn mô tả 5 cụm | "Cụm 0 quy tụ 7 tỉnh miền núi cao phía Bắc" | "Cụm 0 gồm 6 tỉnh miền núi phía Bắc và Lâm Đồng" | Lâm Đồng thuộc cụm 0 |
| `report.tex`, đoạn mô tả 5 cụm | "Cụm 4 tập trung 22 tỉnh Nam Bộ" | "Cụm 4 gồm 19 tỉnh Nam Bộ cùng Khánh Hòa, Ninh Thuận, Bình Thuận" | Ba tỉnh này thuộc Duyên hải Nam Trung Bộ |
| `slides.tex`, slide 26 (tiêu đề) | "5 cụm không giám sát tái tạo chính xác phân vùng địa lý--khí hậu" | "5 cụm khớp một phần với phân vùng địa lý (ARI = 0,415)" | ARI so với 8 vùng chỉ là 0,415 |
| `slides.tex`, slide 26 (chú thích bản đồ) | "5 cụm tự nhiên khớp chặt với cấu trúc địa lý--khí hậu Việt Nam" | "5 cụm khí hậu trên bản đồ 63 tỉnh" | Như trên |
| `slides.tex`, slide 27 | "Cụm 0: núi cao Bắc Bộ; Cụm 1: Tây Nguyên" | "Cụm 0: miền núi phía Bắc và Lâm Đồng; Cụm 1: Tây Nguyên, Điện Biên, Sơn La" | Thiếu 3 tỉnh |
| `slides.tex`, slide 27 | "Cụm 4: 22 tỉnh Nam Bộ nóng ổn định" | "Cụm 4: Nam Bộ, Khánh Hòa, Ninh Thuận, Bình Thuận" | Như trên |
