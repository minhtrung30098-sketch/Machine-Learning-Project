# DỰ ÁN HỌC MÁY (MACHINE LEARNING) — ĐỀ TÀI ML02

> **Trạng thái hiện tại:** Đã hoàn thành Mốc 3 (Tuần 3) — Feature Engineering, kiểm chứng rò rỉ nhóm biến `UNCERTAIN`, baseline luật học vụ, đối chứng `class_weight`, tinh chỉnh `GridSearchCV` (5-fold CV trên tập Train) cho 3 mô hình qua `T0/T1/T2` và lưu pipeline tốt nhất. Tập Test (885 mẫu) vẫn được khóa hoàn toàn cho Mốc 4.

---

## 1. Giới thiệu đề tài & Mục tiêu
- **Mã đề tài:** `ML02`
- **Tên tiếng Việt:** Cảnh báo sớm sinh viên có nguy cơ bỏ học theo từng thời điểm
- **Tên tiếng Anh:** *Multi-stage Early Warning System for Student Dropout*
- **Cấp độ & Dạng bài toán:** Vừa (15/35 điểm độ khó) — Phân loại đa lớp 3 trạng thái (`Dropout`, `Enrolled`, `Graduate`).
- **Bối cảnh thực tế:** Cố vấn học tập quản lý hàng trăm sinh viên nên khó theo dõi thủ công, trong khi nhà trường thường chỉ cảnh báo khi sinh viên đã nợ nhiều tín chỉ. Hệ thống cần dự đoán nguy cơ tại **3 mốc thời gian** để lượng hóa sự đánh đổi giữa **cảnh báo sớm** và **độ chính xác**:
  - **T0 (Thời điểm nhập học):** Dựa trên hồ sơ tuyển sinh và hoàn cảnh gia đình/cá nhân *(cấu hình chính loại 6 biến chưa rõ thời điểm ghi nhận gồm học bổng, nợ/tình trạng học phí và 3 biến kinh tế vĩ mô; các biến này được đối chứng riêng trong phân tích độ nhạy)*.
  - **T1 (Sau học kỳ 1):** Bổ sung kết quả đăng ký, dự thi và điểm trung bình học kỳ 1.
  - **T2 (Sau học kỳ 2):** Bổ sung kết quả đăng ký, dự thi và điểm trung bình học kỳ 2.
- **Mục tiêu cụ thể:**
  1. Phân nhóm 36 đặc trưng theo đúng thời điểm có thể biết (`T0`, `T1`, `T2`), loại bỏ nguy cơ rò rỉ thông tin tương lai.
  2. Xây dựng và so sánh mốc luật học vụ (*"đạt dưới 50% tín chỉ kỳ 1"*) với ít nhất 3 mô hình Học máy tại mỗi thời điểm.
  3. Đề xuất thời điểm cảnh báo tối ưu và xuất danh sách ưu tiên tư vấn theo năng lực hỗ trợ của cố vấn (`Precision@10%`).
  4. Giải thích được các yếu tố tác động đến nguy cơ bỏ học cho từng sinh viên.
- **Phạm vi & Giới hạn:** Dữ liệu thu thập tại một cơ sở giáo dục ở Bồ Đào Nha; mô hình dùng để hỗ trợ tư vấn học tập, **không** dùng để xét tuyển hay kỷ luật sinh viên.

---

## 2. Thành viên nhóm & Phân công công việc (Nhóm 2 người)

| Thành viên | Tài khoản GitHub | Phụ trách chuyên môn chính | Nhiệm vụ xuyên suốt |
| :--- | :--- | :--- | :--- |
| **Nguyễn Hoàng Trung** | `@minhtrung30098-sketch` | Xây dựng & tinh chỉnh mô hình tại T0/T1/T2, khung đánh giá (`Macro-F1`, `Precision@10%`), hiệu chỉnh trọng số lớp và phát triển ứng dụng Demo 2 chế độ. | Cả hai thành viên cùng viết báo cáo (15–25 trang PDF), làm slide giữa kỳ & cuối kỳ, cập nhật `README.md`, phân tích lỗi Bước 7 và nắm vững toàn bộ quy trình để vấn đáp. |
| **Lê Đông Trường** | `@Haiizzu` | Script dữ liệu, Từ điển đặc trưng & phân nhóm T0/T1/T2, EDA, tiền xử lý (gộp danh mục hiếm, cờ không dự thi), tạo đặc trưng mới, luật học vụ baseline và phân tích lỗi. | Cả hai thành viên cùng viết báo cáo (15–25 trang PDF), làm slide giữa kỳ & cuối kỳ, cập nhật `README.md`, phân tích lỗi Bước 7 và nắm vững toàn bộ quy trình để vấn đáp. |

---

## 3. Dataset, Hướng dẫn chạy & Từ điển 36 đặc trưng (`Tuần 1 — Đã hoàn thành`)

### 3.1. Thông tin bộ dữ liệu
- **Tên dataset:** Predict Students' Dropout and Academic Success (UCI ID 697)
- **Nguồn cung cấp:** Realinho, Vieira Martins, Machado, Baptista — Học viện Bách khoa Portalegre, Bồ Đào Nha ([Trang dữ liệu UCI](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success))
- **DOI & Giấy phép:** `10.24432/C5MC89` | Giấy phép **CC BY 4.0** (trích dẫn nguồn tác giả khi sử dụng).
- **Quy mô & Phân phối nhãn:** `4.424` sinh viên, `36` đặc trưng đầu vào và `1` biến mục tiêu `Target`:
  - `Graduate` (Tốt nghiệp): `2.209` sinh viên (`49,9%`)
  - `Dropout` (Bỏ học): `1.421` sinh viên (`32,1%`)
  - `Enrolled` (Còn đang học): `794` sinh viên (`17,9%`)
- **Từ điển 36 đặc trưng:** [Xem chi tiết tại `data/data_dictionary.md`](data/data_dictionary.md)
- **Dataset dự phòng:** Student Performance (UCI ID 320, 649 mẫu).

### 3.2. Cấu trúc kho mã nguồn & Hướng dẫn tái lập
```text
Machine-Learning-Project/
├── README.md                 # Tài liệu tổng quan, lộ trình, kết quả và hướng dẫn chạy
├── requirements.txt          # Danh sách thư viện và phiên bản sử dụng
├── data/
│   ├── data_dictionary.md    # Từ điển 36 đặc trưng và biến Target
│   └── download_data.py      # Script tải tự động file data.csv từ UCI (không đẩy dữ liệu lên Git)
├── notebooks/                # 01_eda.ipynb, 02_features.ipynb, 03_models.ipynb (04_error_analysis ở Tuần 4)
├── src/                      # Mã nguồn module hóa (preprocessing.py, features.py, evaluate.py, train.py)
├── models/                   # Mô hình tốt nhất đã lưu (best_T0/T1/T2.joblib, model_metadata.json)
├── app/                      # Ứng dụng web cảnh báo sớm (Streamlit — hoàn thiện ở Tuần 4)
└── reports/                  # Đề xuất Tuần 1, báo cáo Mốc 2/3, CSV/JSON kết quả, split_indices.npz, figures/
```

---

## 4. Tiền xử lý dữ liệu (Mốc 2 — Tuần 2)

- Hoàn thành EDA trên tập Train và kiểm tra chất lượng dữ liệu.
- Dataset gồm 4.424 dòng, 37 cột, không có giá trị thiếu hoặc dòng trùng lặp.
- Xây dựng bảng ánh xạ mã danh mục dựa trên tài liệu UCI.
- Chia phân tầng 80% Train (3.539 mẫu) và 20% Test (885 mẫu).
- Sử dụng 5-fold Stratified Cross Validation, `random_state=42`.
- Lưu chỉ số chia tập và SHA-256 tại `reports/split_indices.npz`.
- Sử dụng chung chỉ số chia tập cho T0, T1 và T2.
- Cấu hình chính gồm 18, 24 và 30 đặc trưng tương ứng.
- Cấu hình phân tích độ nhạy gồm 24, 30 và 36 đặc trưng tương ứng.
- Loại 6 biến chưa rõ thời điểm ghi nhận khỏi cấu hình chính.
- Xử lý dữ liệu thiếu bằng `SimpleImputer`.
- Mã hóa `OneHotEncoder`, gom nhóm danh mục dưới 30 mẫu.
- Chuẩn hóa biến số bằng `StandardScaler` khi cần.
- Giữ điểm 0 và tạo cờ không có lượt đánh giá.
- Fit bộ tiền xử lý riêng trên tập huấn luyện từng fold.
- Kiểm tra tiền xử lý thành công 15/15 lượt trên T0/T1/T2 và 5 fold.
- Dự kiến so sánh `class_weight` ở Mốc 3.
- Chưa huấn luyện mô hình.

### Kết quả Mốc 2
- [Notebook EDA](notebooks/01_eda.ipynb)
- [Báo cáo Mốc 2](reports/moc2_report.md)
- [Bảng mã danh mục](reports/category_mapping.csv)
- [Phân nhóm đặc trưng](reports/feature_timing.csv)
- [Danh mục hiếm](reports/rare_categories.csv)
- [Biểu đồ EDA](reports/figures/)

---

## 5. Feature Engineering (Mốc 3 — Tuần 3 — Đã hoàn thành)

- **Kiểm chứng tiền xử lý thực tế:** Đã `.fit()` / `.transform()` đầy đủ `15/15` tổ hợp (`T0/T1/T2 × 5 fold`) trên tập Train qua pipeline `FeatureEngineer → ColumnTransformer`, xác nhận `0` giá trị `NaN`/`Inf` (`reports/moc3_preprocessor_audit.csv`).
- **Tạo đặc trưng mới (tính theo từng dòng, không rò rỉ tương lai):**
  - `*_pass_rate = approved / enrolled` (xử lý an toàn khi `enrolled == 0`).
  - `*_eval_per_unit = evaluations / enrolled` và `*_without_eval_ratio = without evaluations / enrolled`.
  - `*_zero_grade_with_eval`: cờ nhị phân đánh dấu trường hợp có lượt đánh giá nhưng điểm trung bình bằng `0`.
  - Các biến chênh lệch giữa học kỳ 2 và học kỳ 1 (`delta_grade_2nd_1st`, `delta_pass_rate_2nd_1st`, `delta_approved_2nd_1st`) chỉ được tạo tại `T2`.
- **Ablation & Kiểm chứng rò rỉ nhóm biến `UNCERTAIN`:** So sánh đặc trưng gốc vs gốc + đặc trưng mới (`reports/moc3_feature_ablation.csv`) và đối chứng 3 cấu hình `Main` (18/24/30) / `Main + Finance (Debtor, Tuition fees up to date)` (20/26/32) / `Full` (24/30/36) tại `reports/moc3_uncertainty_sensitivity.csv`.
- **Độ quan trọng đặc trưng:** Đã tính `Permutation Importance` qua 5-fold CV (mô hình `Random Forest` `balanced`, cấu hình `Main`) tại từng mốc `T0 → T1 → T2`.

### Kết quả Feature Engineering
- [Notebook Feature Engineering](notebooks/02_features.ipynb)
- [Kiểm chứng 15/15 tiền xử lý](reports/moc3_preprocessor_audit.csv)
- [Kết quả Ablation](reports/moc3_feature_ablation.csv)
- [Kiểm chứng độ nhạy UNCERTAIN](reports/moc3_uncertainty_sensitivity.csv) | [Biểu đồ](reports/figures/uncertainty_sensitivity.png)
- [Permutation Importance](reports/moc3_permutation_importance.csv) | [Biểu đồ](reports/figures/permutation_importance_stages.png)

---

## 6. Xây dựng mô hình (Mốc 3 — Tuần 3 — Đã hoàn thành)

- **Nguyên tắc chống rò rỉ:** Mọi thí nghiệm chỉ chạy trên **3.539 mẫu Train** với đúng 5 fold cố định từ `reports/split_indices.npz` (xác minh khớp mã băm `SHA-256`). **Tập Test (885 mẫu) được khóa hoàn toàn** để đánh giá duy nhất 1 lần ở Mốc 4.
- **Baseline (Mốc so sánh bắt buộc):**
  - Tại **T0**: Dự đoán theo lớp đa số (`Majority Class`).
  - Tại **T1, T2**: Luật cảnh báo học vụ thủ công (đạt dưới 50% tín chỉ kỳ 1 hoặc `enrolled == 0` thì dự đoán `Dropout`).
- **Đối chứng xử lý lệch lớp:** So sánh `class_weight=None` và `class_weight='balanced'` trên cả 3 mô hình qua `T0/T1/T2`.
- **Huấn luyện & Tinh chỉnh:** Đã chạy `GridSearchCV` (5-fold, tối ưu theo `Macro-F1`, **cùng ngân sách 8 tổ hợp/mô hình/thời điểm** — tổng 72 cấu hình / 360 lượt fit) cho `Logistic Regression`, `Random Forest` và `HistGradientBoosting`; xuất dự đoán OOF cho bước phân tích lỗi và lưu pipeline tốt nhất cho từng mốc (`models/best_T0.joblib`, `models/best_T1.joblib`, `models/best_T2.joblib`).

### Kết quả Huấn luyện & Tinh chỉnh (5-fold CV trên tập Train)
- [Notebook Huấn luyện mô hình](notebooks/03_models.ipynb)
- [Báo cáo tổng hợp Mốc 3](reports/moc3_report.md)
- [Đối chứng `class_weight`](reports/moc3_class_weight_comparison.csv) | [Biểu đồ](reports/figures/class_weight_impact.png)
- [Bảng so sánh T0/T1/T2](reports/moc3_stage_comparison.csv) | [Đường tăng trưởng Macro-F1](reports/figures/macro_f1_progression.png) | [Recall Dropout & Precision@10%](reports/figures/dropout_recall_precision10.png)
- [Kết quả chi tiết `GridSearchCV`](reports/moc3_cv_results.csv) & [Tham số tốt nhất](reports/moc3_grid_best_params.json)
- [Dự đoán OOF (dùng cho phân tích lỗi Mốc 4)](reports/moc3_oof_predictions.csv) | [Ma trận nhầm lẫn OOF](reports/figures/oof_confusion_matrices.png)
- [Thư mục mô hình đã lưu](models/) (`best_T0.joblib`, `best_T1.joblib`, `best_T2.joblib`, `model_metadata.json`)

---

## 7. Đánh giá mô hình *(CV đã hoàn thành ở Mốc 3; mở khóa Test ở Mốc 4)*
- **Chỉ số đánh giá:**
  - `Macro-F1` (chỉ số chính vì 3 lớp quan trọng ngang nhau) và `Recall` của lớp `Dropout` (mục tiêu nghiệp vụ không bỏ sót sinh viên sắp nghỉ học).
  - `Precision@10%`: nếu chỉ đủ nguồn lực tư vấn cho `10%` sinh viên rủi ro cao nhất thì trúng bao nhiêu người thực sự bỏ học.
- **Tiến độ hiện tại:**
  - *Đã hoàn thành (Mốc 3 — tập Train CV):* tính đủ `trung bình ± độ lệch chuẩn` qua 5 fold, `Recall Dropout`, `Precision@10%`, ma trận nhầm lẫn OOF và đường tăng trưởng `Macro-F1` qua `T0 → T1 → T2` (mốc kỳ vọng của đề: `Macro-F1 ≥ 0,66` tại `T1` và `≥ 0,70` tại `T2`).
  - *Để Tuần 4 làm (Mốc 4):* mở khóa **tập Test (885 mẫu)** đánh giá duy nhất 1 lần bộ mô hình `models/best_T*.joblib` và đối chiếu độ chênh với CV.

---

## 8. Hướng dẫn cài đặt & Chạy thực nghiệm
```bash
# 1. Cài đặt các thư viện cần thiết
pip install -r requirements.txt

# 2. Tải tự động dữ liệu từ UCI về thư mục data/raw/data.csv
python data/download_data.py
```

### Chạy Notebook Mốc 2 (VS Code / Local)
1. Mở dự án bằng VS Code.
2. Chọn môi trường Python `.venv`.
3. Mở `notebooks/01_eda.ipynb`.
4. Chọn **Restart Kernel** và **Run All**.
5. Kiểm tra kết quả trong thư mục `reports/`.

### Chạy Notebook Mốc 3 (Google Colab / Local)
1. Mở lần lượt `notebooks/02_features.ipynb` và `notebooks/03_models.ipynb` trên Google Colab (hoặc VS Code với môi trường `.venv`).
2. Trên Colab, cell thiết lập đầu tiên sẽ tự động clone kho mã nguồn và gọi `python data/download_data.py` nếu chưa có `data/raw/data.csv`.
3. Chọn **Runtime → Run all** (trên Colab) hoặc **Restart Kernel and Run All** (local).
4. Kiểm tra các bảng `.csv`, `.json`, `.md`, biểu đồ `.png` trong `reports/` và 3 pipeline `.joblib` cùng `model_metadata.json` trong `models/`.

---

## 9. Hướng dẫn chạy ứng dụng *(Để Tuần 4 làm — Mốc 4)*
- Phát triển ứng dụng web Demo (`app/`) hỗ trợ **2 chế độ**: nhập hồ sơ 1 sinh viên đơn lẻ hoặc tải file CSV danh sách cả lớp.
- Cho phép chọn mốc thời điểm `T0 / T1 / T2` (giao diện tự động chỉ hiện các trường đã biết ở thời điểm đó) và xuất danh sách ưu tiên tư vấn kèm lý do.
- *(Lệnh chạy chi tiết sẽ bổ sung sau khi hoàn thiện giao diện ở Tuần 4).*

---

## 10. Kết quả và kết luận *(Để Tuần 4 & Tuần thi làm — Mốc 4, Mốc 5)*
- **Tổng hợp kết quả thực nghiệm:** Xem trước kết quả 5-fold CV (khi còn khóa tập Test) tại [`reports/moc3_report.md`](reports/moc3_report.md); bảng tổng hợp cuối cùng gồm cả tập Test sẽ được chốt ở Mốc 4.
- **Phân tích lỗi:** Làm rõ lớp `Enrolled` hay bị nhầm với lớp nào (khởi đầu từ `reports/moc3_oof_predictions.csv`) và phân tích chi tiết **15 sinh viên thực tế bỏ học nhưng mô hình dự đoán tốt nghiệp**.
- **Khuyến nghị & Đạo đức AI:** Viết **1 trang khuyến nghị gửi Phòng Đào tạo** chốt thời điểm cảnh báo tối ưu, đồng thời thảo luận rủi ro dán nhãn sinh viên và thiên lệch theo giới tính/hoàn cảnh.

---

## 11. Tài liệu tham khảo *(Cập nhật xuyên suốt)*
- Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout and Academic Success* [Dataset]. UCI Machine Learning Repository. DOI: `10.24432/C5MC89` (Giấy phép: CC BY 4.0).
- Tài liệu chính thức thư viện `scikit-learn` (`Pipeline`, `ColumnTransformer`, `GridSearchCV`, `LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, `permutation_importance`).
- *(Bổ sung thêm tài liệu lý thuyết và trích dẫn chuẩn cho báo cáo PDF ở các tuần tiếp theo).*

---

## 12. Khai báo sử dụng AI *(Cập nhật xuyên suốt)*
- **Tuần 1:** Nhóm sử dụng công cụ AI hỗ trợ tra cứu tài liệu mô tả dataset UCI ID 697, chuẩn hóa bảng từ điển 36 đặc trưng, phân nhóm thời điểm `T0 / T1 / T2` và rà soát cấu trúc kịch bản tải dữ liệu tự động `data/download_data.py`. Toàn bộ nội dung và mã nguồn đều được thành viên nhóm kiểm tra lại trước khi đưa vào kho lưu trữ.
- **Tuần 2:** Sử dụng ChatGPT hỗ trợ xây dựng EDA, bảng mã danh mục, phân nhóm đặc trưng, tiền xử lý, kiểm tra Cross Validation và cập nhật báo cáo. Nhóm kiểm tra lại mã nguồn và kết quả thực thi trước khi nộp.
- **Tuần 3:** Sử dụng Gemini hỗ trợ thiết kế mã nguồn khung thí nghiệm Mốc 3 (`src/features.py`, `src/preprocessing.py`, `src/evaluate.py`, `src/train.py`), notebook thực nghiệm (`02_features.ipynb`, `03_models.ipynb`) và cập nhật `README.md`. Toàn bộ số liệu và mô hình được chạy thực nghiệm trực tiếp trên dữ liệu UCI ID 697 bằng Google Colab và được thành viên nhóm rà soát lại trước khi đưa lên kho lưu trữ.
