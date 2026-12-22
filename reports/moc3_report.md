# Báo cáo thực nghiệm Mốc 3 — ML02 (5-fold CV trên tập Train)

- **Cấu hình đặc trưng:** `main` (T0=18, T1=24, T2=30 biến gốc; `use_engineered=True`).
- **SHA-256 `data.csv`:** `a1b1a6531bbb93a5c7fdf0093b47172776652a4ffb12342fb79655c85b74801b` (khớp `split_indices.npz`).
- **Tập Test (885 dòng):** KHÓA hoàn toàn trong Mốc 3.

## 1. Bảng so sánh tổng hợp (5-fold CV, mean ± std)

| Thời điểm | Mô hình | Macro-F1 (mean ± std) | Recall Dropout | Recall Enrolled | Precision@10% | Accuracy |
|---|---|---|---|---|---|---|
| T0 | Baseline (Lớp đa số) | 0.2220 ± 0.0002 | 0.0000 | 0.0000 | 0.2873 | 0.4993 |
| T1 | Baseline (Luật <50% TC kỳ 1) | 0.4678 ± 0.0097 | 0.5576 | 0.0000 | 0.7662 | 0.6584 |
| T2 | Baseline (Luật <50% TC kỳ 1) | 0.4678 ± 0.0097 | 0.5576 | 0.0000 | 0.7662 | 0.6584 |
| T0 | Logistic Regression | 0.5209 ± 0.0241 | 0.5276 | 0.4693 | 0.7183 | 0.5530 |
| T0 | Random Forest | 0.5283 ± 0.0225 | 0.5690 | 0.3559 | 0.7268 | 0.5787 |
| T0 | HistGradientBoosting | 0.5262 ± 0.0179 | 0.5373 | 0.4520 | 0.7380 | 0.5617 |
| T1 | Logistic Regression | 0.6475 ± 0.0235 | 0.6684 | 0.5118 | 0.9775 | 0.6943 |
| T1 | Random Forest | 0.6569 ± 0.0084 | 0.6895 | 0.4630 | 0.9662 | 0.7123 |
| T1 | HistGradientBoosting | 0.6586 ± 0.0212 | 0.6587 | 0.5197 | 0.9718 | 0.7075 |
| T2 | Logistic Regression | 0.6904 ± 0.0208 | 0.6887 | 0.5811 | 0.9746 | 0.7347 |
| T2 | Random Forest | 0.6902 ± 0.0155 | 0.7247 | 0.4520 | 0.9746 | 0.7530 |
| T2 | HistGradientBoosting | 0.6980 ± 0.0203 | 0.7071 | 0.5732 | 0.9718 | 0.7434 |

## 2. Sanity check so với mốc kỳ vọng

- T0: Random Forest | CV Macro-F1 = 0.5283 ± 0.0225 vs 0.52 -> ĐẠT / VƯỢT
- T1: HistGradientBoosting | CV Macro-F1 = 0.6586 ± 0.0212 vs 0.66 -> DƯỚI NGƯỠNG (cần giải thích)
- T2: HistGradientBoosting | CV Macro-F1 = 0.6980 ± 0.0203 vs 0.70 -> DƯỚI NGƯỠNG (cần giải thích)

## 3. Khai báo sử dụng AI (Tuần 3)
Mã nguồn khung thí nghiệm Mốc 3 và notebook được hỗ trợ soạn thảo bằng Gemini; toàn bộ kết quả được chạy thực nghiệm trực tiếp trên dữ liệu UCI ID 697 và được thành viên nhóm rà soát.
