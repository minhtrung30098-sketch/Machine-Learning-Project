# Báo cáo Mốc 2 – ML02

Nguyễn Hoàng Trung – Lê Đông Trường

Đề tài: Cảnh báo sớm sinh viên có nguy cơ bỏ học theo từng thời điểm.

## 1. Thông tin dữ liệu

Nguồn: UCI Predict Students Dropout and Academic Success (ID 697).

Đường dẫn dữ liệu: `data/raw/data.csv`.

Số dòng: 4424.

Số cột: 37.

Giá trị thiếu: 0.

Dòng trùng lặp: 0.

## 2. Phân chia dữ liệu

- Train: 3539 mẫu (80%).

- Test: 885 mẫu (20%).

- Stratified Split, random_state=42.

- 5-fold Stratified Cross Validation trên tập Train.

- Các mô hình sử dụng chung chỉ số chia tập.

- Tập Test dành cho đánh giá cuối cùng.

- Chỉ số được lưu tại `reports/split_indices.npz`.

- SHA-256 được lưu để kiểm tra phiên bản dữ liệu.

### Phân bố tập Train

```text
Target
Graduate    1767
Dropout     1137
Enrolled     635
```

## 3. Kết quả EDA

Phân tích chuyên sâu được thực hiện trên tập Train.

- **Course:** Nhóm 9130 có tỷ lệ Dropout cao nhất trong các nhóm có ít nhất 30 mẫu (55.7%). Đây là liên hệ thống kê, không khẳng định quan hệ nhân quả. Quyết định: Mã hóa danh mục, xem xét gom nhóm hiếm.

- **Scholarship holder:** Nhóm 0 có tỷ lệ Dropout cao nhất trong các nhóm có ít nhất 30 mẫu (38.6%). Đây là liên hệ thống kê, không khẳng định quan hệ nhân quả. Quyết định: Phân tích độ nhạy do chưa rõ thời điểm ghi nhận.

- **Debtor:** Nhóm 1 có tỷ lệ Dropout cao nhất trong các nhóm có ít nhất 30 mẫu (64.0%). Đây là liên hệ thống kê, không khẳng định quan hệ nhân quả. Quyết định: Loại khỏi cấu hình chính để hạn chế nguy cơ rò rỉ dữ liệu.

- **Tuition fees up to date:** Nhóm 0 có tỷ lệ Dropout cao nhất trong các nhóm có ít nhất 30 mẫu (86.9%). Đây là liên hệ thống kê, không khẳng định quan hệ nhân quả. Quyết định: Loại khỏi cấu hình chính do chưa rõ thời điểm ghi nhận.

- **Age:** Nhóm (25, 35] có tỷ lệ Dropout cao nhất trong các nhóm có ít nhất 30 mẫu (58.5%). Đây là liên hệ thống kê, không khẳng định quan hệ nhân quả. Quyết định: Giữ biến tuổi dạng số và chuẩn hóa khi cần.

- **Approved:** Nhóm (-1, 0] có tỷ lệ Dropout cao nhất trong các nhóm có ít nhất 30 mẫu (79.0%). Đây là liên hệ thống kê, không khẳng định quan hệ nhân quả. Quyết định: Chỉ sử dụng khi đã có kết quả học kỳ tương ứng.

- **1st:** Nhóm Zero_with_evaluation có tỷ lệ Dropout cao nhất trong các nhóm có ít nhất 30 mẫu (87.5%). Đây là liên hệ thống kê, không khẳng định quan hệ nhân quả. Quyết định: Giữ điểm 0 và tạo cờ không có lượt đánh giá học kỳ 1.

- **2nd:** Nhóm Zero_with_evaluation có tỷ lệ Dropout cao nhất trong các nhóm có ít nhất 30 mẫu (91.8%). Đây là liên hệ thống kê, không khẳng định quan hệ nhân quả. Quyết định: Giữ điểm 0 và tạo cờ không có lượt đánh giá học kỳ 2.

## 4. Phân nhóm đặc trưng T0/T1/T2

| Thời điểm | Cấu hình chính | Phân tích độ nhạy |
|---|---:|---:|
| T0 | 18 | 24 |
| T1 | 24 | 30 |
| T2 | 30 | 36 |

- T0: Thông tin tại thời điểm nhập học.

- T1: T0 và kết quả học kỳ 1.

- T2: T1 và kết quả học kỳ 2.

- Số lượng trên chưa bao gồm đặc trưng bổ sung và OneHotEncoder.

- Các biến chưa rõ thời điểm ghi nhận: Debtor, Tuition fees up to date, Scholarship holder, Unemployment rate, Inflation rate, GDP.

- Cấu hình phân tích độ nhạy không mặc nhiên được xem là cấu hình dự đoán hợp lệ.

## 5. Bảng mã danh mục

- Bảng ánh xạ được lưu tại `reports/category_mapping.csv`.

- Đối chiếu mã danh mục với tài liệu UCI.

- Không tự gán nghĩa cho mã chưa xác minh.

## 6. Kế hoạch tiền xử lý

- Biến danh mục: SimpleImputer với most_frequent.

- Biến số: SimpleImputer với median.

- Mã hóa danh mục bằng OneHotEncoder.

- Gom nhóm danh mục có tần suất dưới 30 mẫu trong tập fit.

- Xử lý danh mục chưa xuất hiện khi huấn luyện.

- StandardScaler cho biến số khi thuật toán yêu cầu.

- Giữ điểm 0, bổ sung cờ không có lượt đánh giá.

- Không tự động loại bỏ ngoại lệ nếu chưa có căn cứ.

- Xem xét class_weight để xử lý mất cân bằng lớp.

- Fit bộ tiền xử lý riêng trong từng fold huấn luyện.

- Không fit bộ tiền xử lý trên tập Validation hoặc Test.

## 7. Chỉ số đánh giá dự kiến

- Macro-F1: Trung bình F1 của ba lớp với trọng số bằng nhau.

- Recall Dropout: Tỷ lệ sinh viên Dropout thực tế được phát hiện.

- Precision@10%: Tỷ lệ Dropout thực tế trong 10% sinh viên có điểm nguy cơ cao nhất.

- Accuracy và Confusion Matrix: Chỉ số bổ sung.

## 8. Chuẩn bị cho Mốc 3

- Tái sử dụng `src/features.py` và `src/preprocessing.py`.

- Tái sử dụng chỉ số chia tập và kiểm tra SHA-256.

- Huấn luyện baseline và các mô hình theo yêu cầu đề tài.

- So sánh kết quả tại T0, T1 và T2.

- Thực hiện phân tích độ nhạy đối với các biến chưa rõ thời điểm.

- Chưa huấn luyện mô hình tại Mốc 2.

## 9. Khai báo sử dụng AI

AI hỗ trợ xây dựng mã nguồn, rà soát logic và soạn thảo báo cáo. Nhóm cần kiểm tra kết quả, hiểu mã nguồn và chịu trách nhiệm về nội dung khi nộp.