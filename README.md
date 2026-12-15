# MACHINE LEARNING PROJECT — ĐỀ TÀI ML02

## 1. Giới thiệu đề tài
- **Mã đề tài:** ML02
- **Tên đề tài:** Cảnh báo sớm sinh viên có nguy cơ bỏ học theo từng thời điểm (*Multi-stage Early Warning System for Student Dropout*)
- **Lĩnh vực & Dạng bài toán:** Giáo dục — Phân loại đa lớp 3 lớp (`Dropout`, `Enrolled`, `Graduate`) theo 3 mốc thời gian: **T0** (nhập học), **T1** (sau học kỳ 1) và **T2** (sau học kỳ 2).
- **Mục tiêu:** Xây dựng hệ thống cảnh báo sớm giúp cố vấn học tập và phòng đào tạo lượng hóa sự đánh đổi giữa thời điểm cảnh báo sớm và độ chính xác, giải thích yếu tố rủi ro cho từng sinh viên và đề xuất danh sách ưu tiên tư vấn theo năng lực hỗ trợ.

## 2. Thành viên nhóm & Phân công
- **Thành viên 1:** Nguyễn Hoàng Trung — *Phụ trách: Khung đề xuất bài toán, chiến lược chia dữ liệu, huấn luyện & tinh chỉnh mô hình (T0/T1/T2), đánh giá test & ứng dụng demo.*
- **Thành viên 2:** Lê Đông Trường — *Phụ trách: Script & từ điển dữ liệu, EDA, tiền xử lý, kỹ thuật đặc trưng (Feature Engineering), baseline luật học vụ & phân tích lỗi.*

## 3. Cấu trúc kho mã nguồn
```text
Machine-Learning-Project/
├── README.md                 # Tổng quan dự án, lộ trình và hướng dẫn cài đặt/chạy
├── requirements.txt          # Danh sách thư viện và phiên bản sử dụng
├── data/                     # Script tải tự động, tài liệu nguồn và từ điển dữ liệu (không lưu file CSV lớn)
│   ├── download_data.py
│   ├── data_dictionary.md
│   └── README.md
├── notebooks/                # Các notebook phân tích và thực nghiệm (Tuần 2 - Tuần 4)
│   ├── 01_eda.ipynb
│   ├── 02_features.ipynb
│   ├── 03_models.ipynb
│   └── 04_error_analysis.ipynb
├── src/                      # Mã nguồn module hóa (tiền xử lý, đặc trưng, huấn luyện, đánh giá)
├── models/                   # Lưu trữ mô hình đã huấn luyện (.joblib) hoặc link tải (Tuần 3 - Tuần 4)
├── app/                      # Ứng dụng demo cảnh báo sớm hai chế độ (Tuần 4)
└── reports/                  # Đề xuất dự án, báo cáo PDF, slide thuyết trình, khuyến nghị phòng đào tạo
