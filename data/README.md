
# Dataset: Predict Students' Dropout and Academic Success

## 1. Thông tin dữ liệu

- Nguồn: UCI Machine Learning Repository (ID 697).
- Tác giả: Realinho, Vieira Martins, Machado, Baptista.
- DOI: 10.24432/C5MC89.
- Giấy phép: CC BY 4.0.
- Dataset: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
- Số mẫu: 4.424 sinh viên.
- Số đặc trưng: 36.
- Biến mục tiêu: Target.
- Các lớp: Graduate, Dropout, Enrolled.

## 2. Nguồn dữ liệu thống nhất

- Đường dẫn: data/raw/data.csv.
- Dấu phân cách: dấu phẩy (,).
- Encoding: utf-8-sig.

## 3. Hướng dẫn tải dữ liệu

Chạy lệnh sau từ thư mục gốc dự án:

```bash
python data/download_data.py
```

## 4. Quy định sử dụng

- Sử dụng data/raw/data.csv cho tất cả các mốc.
- Không chỉnh sửa trực tiếp dữ liệu gốc.
- Không đưa dữ liệu gốc lên GitHub.
- Giữ nguyên thứ tự các dòng dữ liệu.
- Sử dụng chung chỉ số chia Train/Test và Cross Validation.
- Kiểm tra SHA-256 trước khi tái sử dụng chỉ số chia tập.
- Chỉ fit bộ tiền xử lý trên tập huấn luyện.

## 5. Tài liệu liên quan

- data_dictionary.md: Từ điển đặc trưng.
- ../reports/category_mapping.csv: Bảng ánh xạ mã danh mục.
- ../reports/feature_timing.csv: Phân nhóm đặc trưng T0/T1/T2.
- ../reports/split_indices.npz: Chỉ số chia dữ liệu.
