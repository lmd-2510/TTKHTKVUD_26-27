# Kế hoạch thí nghiệm xDAWN

## Mục tiêu

Đánh giá việc thêm bộ lọc không gian xDAWN trước EEG-Inception có cải thiện macro-F1 trên tám người test hay không. Validation dùng để chọn số thành phần, epoch và ngưỡng. Kết quả báo cáo chính là test macro-F1, kèm confusion matrix. Code triển khai ở scripts/train_xdawn.py, gồm hai bước --stage train và --stage test.

## Ý tưởng

Mỗi mẫu hiện có 16 kênh và 129 điểm thời gian. xDAWN học trọng số kết hợp các điện cực để tăng tỷ lệ đáp ứng gắn với kích thích so với tín hiệu nền. Mỗi thành phần đầu ra vẫn là một chuỗi thời gian. Ví dụ một thành phần là tổng có trọng số của Fz, Cz, Pz và các kênh khác. Trọng số được học từ EEG và nhãn của tập fit.

ERP trung bình theo lớp được dùng để ước lượng bộ lọc. Sau khi học bộ lọc, từng lượt EEG được biến đổi và phân loại riêng. Lượt mới được biến đổi bằng cùng ma trận bộ lọc, với đầu vào là EEG.

## Vị trí trong pipeline

EEG đã preprocessing trong data/processed/channels16/after_ica → xDAWN → chuẩn hóa theo từng thành phần bằng thống kê fit → EEG-Inception → điểm target → ngưỡng đã chọn bằng validation → nhãn.

Trong cách dùng MNE Xdawn được đề xuất, fit cả standard và target, chọn k bộ lọc cho mỗi lớp. Thử k=2 và k=4, tương ứng 4 hoặc 8 chuỗi đầu ra khi biến đổi bằng bộ lọc của cả hai lớp. Khi viết code phải xác nhận shape thực tế và lưu thứ tự bộ lọc/lớp. Dùng regularization OAS cho ước lượng covariance làm cấu hình khởi đầu cần kiểm chứng.

## Thiết kế thử đầu tiên

- Đối chiếu EEG-Inception gốc với xDAWN + EEG-Inception trên cùng 30 người fit, 4 người validation và 8 người test.
- Đầu vào 16 × 129, đầu ra standard/target.
- Học xDAWN và thống kê chuẩn hóa từ 30 người fit. Dùng cùng bộ lọc và thống kê để biến đổi validation và test.
- Lấy epoch đã lưu từ 0 đến 1.000 ms. Dùng EpochsArray và tắt hiệu chỉnh overlap cho các đoạn đã cắt, đồng thời ghi rõ lựa chọn này.
- CNN được khởi tạo mới với số kênh bằng số thành phần đầu ra.
- AdamW, learning rate 0,001, weight decay 0,01, batch size 64, seed 42, 100 epoch, class weights tính trên fit.
- Chọn k, checkpoint và ngưỡng bằng macro-F1 validation. Sau đó đánh giá test bằng cấu hình đã chốt.
- Thử đầu tiên dùng nhiệm vụ phân loại hai lớp. Việc kết hợp trọng số B và nhiệm vụ phụ C là một thí nghiệm tiếp theo để xác định đóng góp riêng của xDAWN.
- Đối chiếu mô hình gốc tại ngưỡng cũng đã chọn bằng validation, để phép so sánh cùng quy trình.

## File dự kiến khi triển khai

- scripts/train_xdawn.py dùng lại loader, model factory, đánh giá và quy tắc tìm ngưỡng trong repo.
- results/analysis/xdawn/ lưu lịch sử, cấu hình, kết quả lựa chọn trên validation và hash split.
- results/checkpoints/xdawn/ lưu bộ lọc xDAWN, thống kê chuẩn hóa và checkpoint mạng.
- results/metrics/xdawn/ lưu test macro-F1, confusion matrix và dự đoán từng lượt.

## Nguồn đối chiếu

### Rivet và cộng sự, 2009

Rivet, B., Souloumiac, A., Attina, V., & Gibert, G. xDAWN Algorithm to Enhance Evoked Potentials Application to Brain–Computer Interface. IEEE Transactions on Biomedical Engineering, 56(8), 2035–2043.

DOI 10.1109/TBME.2009.2012869.

https://doi.org/10.1109/TBME.2009.2012869

Bài gốc cung cấp cơ sở học bộ lọc không gian nhằm tăng cường P300 trong P300 speller. Hiệu quả trên Nencki–Symfonia và macro-F1 cross-subject sẽ do thí nghiệm của nhóm xác định.

### Cecotti, Eckstein và Giesbrecht, 2014

Single-trial classification of event-related potentials in rapid serial visual presentation tasks using supervised spatial filtering. IEEE Transactions on Neural Networks and Learning Systems.

DOI 10.1109/TNNLS.2014.2302898.

https://www.icb.ucsb.edu/publications/2245

Nghiên cứu so sánh lọc không gian và bộ phân loại trong phân biệt target hiếm với non-target thường gặp. xDAWN được dùng cùng các bộ phân loại truyền thống. CNN trong bài có lớp lọc không gian học được. Khi trích dẫn cần mô tả đúng các phương án so sánh.

### Habibi Bina và Daliri, 2026

A Compact xDAWN-Guided Spatio-Temporal Network with Filter-Bank Convolution for P300 Detection. arXiv preprint, nộp ngày 12/11/2026.

https://arxiv.org/abs/2611.17101

Tác giả kết hợp xDAWN, filter bank và CNN trên BCI Competition II Dataset IIb và BCI Competition III Dataset II. Đây là tiền lệ trực tiếp cho đưa xDAWN vào trước mạng convolution. Nguồn hiện được dẫn dưới dạng preprint. Kiến trúc CNN và dữ liệu khác project này.

### Tài liệu MNE

https://mne.tools/stable/generated/mne.preprocessing.Xdawn.html

Đối chiếu API fit/transform, n_components theo từng loại sự kiện, regularization và shape đầu ra trước khi triển khai. Ghi phiên bản MNE trong kết quả.

## Cách diễn đạt trong báo cáo

Nhóm khảo sát liệu bộ lọc xDAWN học từ dữ liệu fit có làm rõ thông tin liên quan đến ERP và cải thiện khả năng phân loại single-trial của EEG-Inception trên người khác hay không. Kết luận sẽ dựa trên macro-F1 test và ma trận nhầm lẫn của các cấu hình được chọn bằng validation.
