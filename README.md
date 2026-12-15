# MACHINE LEARNING PROJECT

## 1. Giới thiệu đề tài
- **Mã đề tài:** ML02
- **Tên đề tài:** Cảnh báo sớm sinh viên có nguy cơ bỏ học theo từng thời điểm (*Multi-stage Early Warning System for Student Dropout*)
- **Mô tả bài toán:** Xây dựng hệ thống phân loại 3 lớp (`Dropout`, `Enrolled`, `Graduate`) tại ba mốc thời gian: **T0** (nhập học), **T1** (sau học kỳ 1) và **T2** (sau học kỳ 2), giúp cố vấn học tập và phòng đào tạo lượng hóa sự đánh đổi giữa mức độ cảnh báo sớm và độ chính xác để ưu tiên hỗ trợ sinh viên kịp thời.

## 2. Thành viên nhóm
- **Thành viên 1:** Nguyễn Hoàng Trung
- **Thành viên 2:** Lê Đông Trường

## 3. Dataset & Hướng dẫn cài đặt
- **Tên dataset:** Predict Students' Dropout and Academic Success (UCI ID 697)
- **Nguồn & Giấy phép:** Học viện Bách khoa Portalegre (Realinho et al.) — [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) | DOI: `10.24432/C5MC89` | Giấy phép: **CC BY 4.0**
- **Quy mô:** 4.424 sinh viên, 36 đặc trưng đầu vào và 1 biến mục tiêu `Target` (`Graduate`: 49,9%, `Dropout`: 32,1%, `Enrolled`: 17,9%). Chi tiết ý nghĩa từng cột và phân nhóm thời điểm xem tại [`data/data_dictionary.md`](data/data_dictionary.md).

### Cài đặt môi trường & Tải dữ liệu
```bash
# 1. Cài đặt các thư viện cần thiết
pip install -r requirements.txt

# 2. Tải tự động bộ dữ liệu về thư mục data/raw/data.csv
python data/download_data.py
