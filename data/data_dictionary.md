```markdown
# Từ điển dữ liệu & Phân nhóm theo thời điểm (ML02)

## 1. Phân chia thời điểm dự đoán
- **T0 (Thời điểm nhập học):** Các thông tin nhân khẩu học, hoàn cảnh gia đình, hồ sơ xét tuyển và chỉ số kinh tế vĩ mô tại thời điểm nhập học (21 đặc trưng chắc chắn + 2 biến tài chính cần kiểm chứng).
- **T1 (Sau học kỳ 1):** Bổ sung 6 đặc trưng kết quả đăng ký, dự thi và điểm trung bình học kỳ 1.
- **T2 (Sau học kỳ 2):** Bổ sung 6 đặc trưng kết quả đăng ký, dự thi và điểm trung bình học kỳ 2.

## 2. Bảng mô tả 36 đặc trưng và biến mục tiêu

| STT | Tên cột (Dataset) | Ý nghĩa tiếng Việt | Kiểu dữ liệu | Miền giá trị / Ghi chú | Thời điểm |
| :-: | :--- | :--- | :--- | :--- | :-: |
| 1 | `Marital status` | Tình trạng hôn nhân | Danh mục (mã số) | 1–6 (1: Độc thân, 2: Đã kết hôn, 3: Góa, 4: Ly hôn, 5: Sống chung, 6: Ly thân) | **T0** |
| 2 | `Application mode` | Hình thức xét tuyển | Danh mục (mã số) | Mã các phương thức tuyển sinh theo quy chế Bồ Đào Nha (nhiều mã hiếm < 30 mẫu) | **T0** |
| 3 | `Application order` | Thứ tự nguyện vọng | Số nguyên thứ bậc | 0 (nguyện vọng 1) đến 9 | **T0** |
| 4 | `Course` | Ngành đào tạo | Danh mục (mã số) | Mã 17 ngành học (VD: 33 - Công nghệ hoạt hình, 9500 - Điều dưỡng...) | **T0** |
| 5 | `Daytime/evening attendance` | Ca học (Ngày / Tối) | Nhị phân | 1: Ban ngày, 0: Buổi tối | **T0** |
| 6 | `Previous qualification` | Trình độ học vấn trước đó | Danh mục (mã số) | Mã bậc học trước khi nhập học (THPT, cao đẳng, cử nhân...) | **T0** |
| 7 | `Previous qualification (grade)` | Điểm tốt nghiệp bậc học trước | Số thực | 0 – 200 | **T0** |
| 8 | `Nacionality` | Quốc tịch | Danh mục (mã số) | Mã quốc gia (đa số là 1 - Bồ Đào Nha) | **T0** |
| 9 | `Mother's qualification` | Trình độ học vấn của mẹ | Danh mục (mã số) | Mã bậc học của mẹ | **T0** |
| 10 | `Father's qualification` | Trình độ học vấn của cha | Danh mục (mã số) | Mã bậc học của cha | **T0** |
| 11 | `Mother's occupation` | Nghề nghiệp của mẹ | Danh mục (mã số) | Mã nhóm nghề nghiệp của mẹ | **T0** |
| 12 | `Father's occupation` | Nghề nghiệp của cha | Danh mục (mã số) | Mã nhóm nghề nghiệp của cha | **T0** |
| 13 | `Admission grade` | Điểm xét tuyển đầu vào | Số thực | 0 – 200 | **T0** |
| 14 | `Displaced` | Sinh viên xa nhà / chuyển chỗ ở | Nhị phân | 1: Có, 0: Không | **T0** |
| 15 | `Educational special needs` | Nhu cầu giáo dục đặc biệt | Nhị phân | 1: Có, 0: Không | **T0** |
| 16 | `Debtor` | Đang nợ học phí / khoản phí | Nhị phân | 1: Có nợ, 0: Không *(Chưa rõ thời điểm ghi nhận — cần kiểm tra rò rỉ tại T0)* | **T0*** |
| 17 | `Tuition fees up to date` | Đóng học phí đúng hạn | Nhị phân | 1: Đúng hạn, 0: Trễ hạn *(Chưa rõ thời điểm ghi nhận — cần kiểm tra rò rỉ tại T0)* | **T0*** |
| 18 | `Gender` | Giới tính | Nhị phân | 1: Nam, 0: Nữ | **T0** |
| 19 | `Scholarship holder` | Nhận học bổng | Nhị phân | 1: Có học bổng, 0: Không | **T0** |
| 20 | `Age at enrollment` | Tuổi tại thời điểm nhập học | Số nguyên | Từ 17 tuổi trở lên | **T0** |
| 21 | `International` | Sinh viên quốc tế | Nhị phân | 1: Quốc tế, 0: Bản địa | **T0** |
| 22 | `Curricular units 1st sem (credited)` | Số học phần được công nhận / miễn (Kỳ 1) | Số nguyên | ≥ 0 | **T1** |
| 23 | `Curricular units 1st sem (enrolled)` | Số học phần đăng ký học (Kỳ 1) | Số nguyên | ≥ 0 | **T1** |
| 24 | `Curricular units 1st sem (evaluations)` | Số lượt thi / đánh giá (Kỳ 1) | Số nguyên | ≥ 0 | **T1** |
| 25 | `Curricular units 1st sem (approved)` | Số học phần thi đạt / qua môn (Kỳ 1) | Số nguyên | ≥ 0 | **T1** |
| 26 | `Curricular units 1st sem (grade)` | Điểm trung bình học kỳ 1 | Số thực | 0 – 20 *(Lưu ý: giá trị 0 mang nghĩa "không dự thi", không phải điểm kém)* | **T1** |
| 27 | `Curricular units 1st sem (without evaluations)` | Số học phần không dự thi (Kỳ 1) | Số nguyên | ≥ 0 | **T1** |
| 28 | `Curricular units 2nd sem (credited)` | Số học phần được công nhận / miễn (Kỳ 2) | Số nguyên | ≥ 0 | **T2** |
| 29 | `Curricular units 2nd sem (enrolled)` | Số học phần đăng ký học (Kỳ 2) | Số nguyên | ≥ 0 | **T2** |
| 30 | `Curricular units 2nd sem (evaluations)` | Số lượt thi / đánh giá (Kỳ 2) | Số nguyên | ≥ 0 | **T2** |
| 31 | `Curricular units 2nd sem (approved)` | Số học phần thi đạt / qua môn (Kỳ 2) | Số nguyên | ≥ 0 | **T2** |
| 32 | `Curricular units 2nd sem (grade)` | Điểm trung bình học kỳ 2 | Số thực | 0 – 20 *(Giá trị 0 mang nghĩa "không dự thi")* | **T2** |
| 33 | `Curricular units 2nd sem (without evaluations)` | Số học phần không dự thi (Kỳ 2) | Số nguyên | ≥ 0 | **T2** |
| 34 | `Unemployment rate` | Tỷ lệ thất nghiệp vĩ mô lúc nhập học | Số thực | Đơn vị % | **T0** |
| 35 | `Inflation rate` | Tỷ lệ lạm phát vĩ mô lúc nhập học | Số thực | Đơn vị % | **T0** |
| 36 | `GDP` | Tăng trưởng GDP vĩ mô lúc nhập học | Số thực | Chỉ số GDP | **T0** |
| — | **`Target` (Biến mục tiêu)** | **Trạng thái cuối cùng của sinh viên** | **Danh mục (3 lớp)** | **`Graduate` (2.209 - 49,9%), `Dropout` (1.421 - 32,1%), `Enrolled` (794 - 17,9%)** | **Nhãn** |
