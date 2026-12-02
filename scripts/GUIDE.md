# Vai trò các script

| File | Chức năng |
|---|---|
| `download_data.py` | Tải riêng dữ liệu Oddball và lưu thông tin nguồn, dung lượng, hash trong manifest. |
| `build_data_report.py` | Tạo PDF kiểm kê dữ liệu đã tải, giải thích các file và mã sự kiện. |
| `preprocess.py` | Lọc EEG, fit ICA, chọn kênh, cắt lượt, chỉnh nền và loại lượt lỗi. Hỗ trợ tạo mẫu từ EEG đã làm sạch. |
| `apply_saved_ica.py` | Dùng ICA đã fit để loại thành phần nghi nhiễu mắt, dựng lại EEG và xuất hình trước/sau. |
| `create_splits.py` | Kiểm tra dữ liệu cuối và chia train/test theo người, lưu vào splits.json. |
| `extract_features.py` | Tạo 320 đặc trưng mỗi mẫu bằng trung bình 20 cửa sổ 50 ms trên 16 kênh. |
| `train_ml.py` | Huấn luyện baseline, Shrinkage LDA và SVM RBF; lưu macro-F1 và confusion matrix. |
| `train_dl.py` | Huấn luyện Compact EEG CNN và EEG-Inception; lưu checkpoint, lịch sử epoch và kết quả test. |
| `visualize.py` | Vẽ kết quả mô hình, đường học, ERP Pz, phân bố đặc trưng và độ nhạy khi che tín hiệu. |
| `analyze_responses.py` | Ghép mốc kích thích với lần bấm nút, thống kê thời gian phản ứng trên nhóm train để khảo sát thông tin muộn. |
| `analyze_model_responses.py` | Ghép thời gian phản ứng với mẫu EEG đã giữ và so target recall của năm mô hình trên nhóm validation. |
| `train_rt_weighted.py` | Thử nghiệm B, huấn luyện đối chứng và tăng trọng số target phản hồi chậm, so macro-F1 và lỗi theo nhóm RT trên validation. |
| `train_rt_multitask.py` | Thử nghiệm C hoặc B+C qua `--slow-multiplier`, so hai lượt lambda 0 và 0,1 bằng macro-F1 validation. |
| `tune_thresholds.py` | Bước A, chọn ngưỡng standard/target bằng macro-F1 validation cho checkpoint gốc, B, C và tùy chọn B+C, lưu cấu hình được chọn. |
| `evaluate_selected_test.py` | Đánh giá checkpoint và ngưỡng đã chọn bằng validation trên tám người test, lưu macro-F1, confusion matrix và dự đoán từng lượt. |
| `plot_rt_test_comparison.py` | Vẽ đường precision–recall và hai ma trận nhầm lẫn từ các dự đoán test của EEG-Inception gốc và B+C. |
| `train_xdawn.py` | Học xDAWN trên fit rồi train EEG-Inception hoặc Compact EEG CNN; `--stage test --test-components k` xuất test macro-F1 riêng cho từng k. |
| `cleanup_intermediate.py` | Kiểm tra và dọn các file trung gian đã được thay thế hoặc xác nhận trùng. |

Thứ tự và lệnh chạy được trình bày trong [README chính](../README.md).
