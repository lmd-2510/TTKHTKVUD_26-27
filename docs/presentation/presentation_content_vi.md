# Nội dung cốt lõi để chuẩn bị thuyết trình

**Lớp:** AIT3012  
**Dự án:** Phân loại EEG theo từng lượt trong tác vụ Oddball  
**Ngày nộp báo cáo:** 23/11/2026  
**Trạng thái:** Bản thảo tiếng Việt để cùng đọc và chỉnh sửa. Chưa cố định số slide, bố cục hay lời thoại tiếng Anh.

Tài liệu này tổng hợp các ý cần hiểu và trình bày từ báo cáo. Mục tiêu trước mắt là làm rõ nội dung bằng tiếng Việt; sau khi chốt sẽ chuyển thành slide và lời nói tiếng Anh.

## Cách đọc và chỉnh sửa tài liệu

- Đọc theo thứ tự từ bài toán đến kết luận.
- Ở mỗi phần, nắm câu “Ý chính cần truyền đạt” trước, rồi đọc cách giải thích và số liệu.
- Dùng câu hỏi tự kiểm tra để biết mình đã hiểu hay chưa.
- Khi sửa số liệu, đối chiếu báo cáo và file kết quả gốc. Không thay kết quả dựa trên trí nhớ.
- Các mục dưới đây là phần nội dung, chưa phải mỗi mục tương ứng với một slide.

## 1. Bài này muốn giải quyết điều gì?

### Ý chính cần truyền đạt

Dùng một đoạn EEG của một lượt kích thích để xác định lượt đó là standard hay target, rồi so sánh ML với DL.

### Giải thích đơn giản

Người tham gia được xem các kích thích khác nhau trong khi ghi tín hiệu EEG. Trong tác vụ Oddball:

- **Standard / frequent:** kích thích thường gặp. Hai tên này chỉ cùng một lớp.
- **Target:** kích thích mục tiêu hiếm gặp, người tham gia được yêu cầu bấm nút khi thấy nó.
- **Distractor:** kích thích hiếm khác có trong thí nghiệm gốc, nhưng không thuộc bài phân loại hai lớp của dự án.

Bài của nhóm chỉ dự đoán **standard hoặc target**. Nhãn dựa vào loại kích thích được trình bày; một target vẫn có nhãn target ngay cả khi người tham gia không bấm nút hoặc phản ứng sai.

### Ba câu hỏi nghiên cứu trong đề bài

1. Kết quả phân loại từng lượt tốt nhất giữa frequent/standard và target là gì?
2. Trong các cấu hình đã thử, DL có tốt hơn ML truyền thống không?
3. Có giải thích được thông tin mà mạng DL sử dụng để dự đoán không?

Nhóm còn thực hiện một phân tích bổ sung: khả năng nhận diện target có khác nhau giữa các lượt phản ứng nhanh, vừa và chậm không?

**Câu hỏi tự kiểm tra:** Standard và frequent có phải hai lớp khác nhau không? Vì sao bài này không có lớp distractor?

## 2. Dữ liệu đầu vào thực sự là gì?

### Ý chính cần truyền đạt

Một mẫu là một đoạn EEG nhiều kênh gắn với một lần xuất hiện standard hoặc target, có một nhãn cho cả đoạn.

### Bộ dữ liệu sử dụng

- Nencki–Symfonia EEG/ERP, mã OpenNeuro **ds004621**.
- Dùng tác vụ **Oddball của cả 42 người**.
- Bản ghi gốc có **127 kênh EEG**, tần số lấy mẫu **1.000 Hz**.
- Mũ của thí nghiệm có 128 điện cực; khi mô tả bản ghi đã tải phải dùng số kênh thực tế là 127.
- Không đưa các tác vụ MSIT+, SRT và resting-state vào bài phân loại này.

### Mã sự kiện và nhãn của mô hình

| Mã sự kiện | Ý nghĩa | Cách sử dụng |
|---|---|---|
| S 5 | Standard / frequent | Nhãn 0 |
| S 6 | Target | Nhãn 1 |
| S 7 | Distractor | Không đưa vào phân loại hai lớp |
| S 1 | Marker bấm nút | Metadata hành vi, dùng trong phân tích thời gian phản ứng |

**S 1 không phải một lớp phân loại thứ ba.** Marker bấm nút khác với marker kích thích.

### Single-trial nghĩa là gì?

Mỗi lần standard hoặc target xuất hiện, nhóm lấy một đoạn tín hiệu quanh mốc kích thích đó. Mốc xuất hiện được gọi là thời điểm 0 ms.

Ví dụ minh họa, không phải trích số liệu thực tế:

| Mẫu | Kích thích tại mốc 0 | Dữ liệu của mẫu sau tiền xử lý | Nhãn |
|---|---|---|---:|
| A | Standard | 16 kênh × 129 điểm thời gian | 0 |
| B | Target | 16 kênh × 129 điểm thời gian | 1 |

Đoạn 0–1.000 ms chứa nhiều số đo, nhưng cả đoạn chỉ có một nhãn theo kích thích làm mốc. Đây không phải bài gán nhãn 0/1 cho từng điểm thời gian.

“Single-trial” là dự đoán từng lượt riêng biệt, không lấy trung bình nhiều lượt rồi mới dự đoán. Một mẫu có thể được mô hình nhìn lại qua nhiều epoch huấn luyện; single-trial không có nghĩa chỉ train mẫu đó một lần.

**Câu hỏi tự kiểm tra:** 16 kênh là 16 vị trí đo hay 16 lượt? Một mẫu có bao nhiêu nhãn?

## 3. Vì sao cần preprocessing và nhóm đã làm gì?

### Ý chính cần truyền đạt

Xử lý tín hiệu trước khi học để giảm nhiễu, thống nhất đầu vào và loại những epoch không đạt quy tắc chất lượng đã chọn.

### Các bước theo thứ tự

| Bước | Nhóm thực hiện | Giải thích đơn giản và mục đích |
|---|---|---|
| 1 | Kiểm tra kênh | Kiểm tra kênh đã đánh dấu xấu, giá trị không hợp lệ hoặc tín hiệu không đổi |
| 2 | Tham chiếu trung bình | Lấy trung bình các kênh EEG sử dụng được tại từng thời điểm làm tham chiếu, rồi trừ khỏi từng kênh |
| 3 | Lọc 0,5–30 Hz | Giảm trôi chậm và hoạt động ngoài khoảng tần số phân tích; đây không phải thao tác loại outlier theo biên độ |
| 4 | Fit và áp dụng ICA theo người | Tách thành phần, chọn thành phần được xác định là nhiễu để loại, rồi dựng lại tín hiệu |
| 5 | Chọn 16 kênh | Tạo biểu diễn đầu vào gọn hơn, giữ các vị trí đã chọn cho nghiên cứu ERP |
| 6 | Resample xuống 128 Hz | Giảm số điểm thời gian cần xử lý; mốc sự kiện được điều chỉnh tương ứng |
| 7 | Cắt epoch và chỉnh nền | Lấy khoảng quanh kích thích, dùng −200 đến 0 ms để chỉnh nền từng kênh của từng epoch |
| 8 | Kiểm tra biên độ | Loại epoch nếu có kênh được chọn vượt ngưỡng đỉnh-đỉnh hoặc gần như phẳng |
| 9 | Giữ đoạn 0–1.000 ms | Lưu đầu vào cho ML và DL: 16 kênh × 129 điểm thời gian |

16 kênh gồm: **F3, Fz, F4, T7, C3, Cz, C4, T8, CP3, CP4, P3, Pz, P4, PO7, PO8, Oz**.

Tham chiếu trung bình và ICA sử dụng các kênh của bản ghi trước khi chọn 16 kênh. Các kênh trán Fp1/Fp2 hỗ trợ nhận diện thành phần nhiễu mắt trong giai đoạn ICA, dù không nằm trong đầu vào 16 kênh cuối.

### ICA đã xử lý như thế nào?

- Fit riêng cho từng người, tối đa 30 thành phần, seed 42.
- Fit trên bản sao 250 Hz có lọc thông cao 1 Hz; áp dụng phân rã lên tín hiệu liên tục đã lọc 0,5–30 Hz.
- Sub-01: thành phần 0 được chọn sau khi xem xét cùng Fp1/Fp2.
- Các người còn lại: quy tắc tự động yêu cầu thành phần là ứng viên ở cả Fp1/Fp2 và có tương quan tuyệt đối ít nhất 0,9 với mỗi kênh.
- Có **29 người được loại thành phần ICA**, gồm sub-01 và 28 người theo quy tắc tự động.
- **13 người không có thành phần đạt quy tắc**: giữ tín hiệu đã lọc, không ép loại thành phần và không bỏ người đó khỏi dataset.

ICA không tự loại epoch. Nó loại thành phần đã chọn rồi dựng lại tín hiệu. Quy tắc kiểm tra biên độ ở bước sau mới loại epoch.

### Ngưỡng loại epoch

Epoch bị loại nếu có bất kỳ kênh được chọn nào có biên độ đỉnh-đỉnh:

- **Lớn hơn 150 µV**, hoặc
- **Nhỏ hơn 0,1 µV**.

Đỉnh-đỉnh là giá trị lớn nhất trừ giá trị nhỏ nhất của một kênh trong epoch. Đây không phải ngưỡng tần số, cũng không phải chỉ kiểm tra một điểm đo có vượt +150 µV hay không.

Ngưỡng 150 µV được đối chiếu với nghiên cứu ERP nhưng được áp dụng ở cửa sổ khác; 0,1 µV là ngưỡng bảo vệ gần phẳng của dự án. Không trình bày hai giá trị này như ngưỡng tối ưu đã được chứng minh cho mọi dữ liệu EEG.

### Vì sao nhóm phải xem lại ICA?

Lần chạy đầu ở sub-01 giữ 175 standard và 12 target, tổng **187/579 lượt**. Việc bị loại quá nhiều dẫn đến kiểm tra biên độ và các thành phần ICA. Các xung lớn xuất hiện rõ ở vùng trán.

Sau khi bỏ thành phần 0 đã xem xét, cùng ngưỡng biên độ giữ được 496 standard và 81 target, tổng **577/579 lượt**. Chọn 16 kênh sau bước này vẫn giữ cùng 577 lượt ở sub-01.

Đây là minh chứng cho quyết định xử lý nhiễu trước khi loại epoch; số lượt giữ lại cao hơn chưa tự chứng minh mô hình phân loại sẽ tốt hơn.

### Kết quả cuối của preprocessing

| Lớp | Lượt ứng viên | Giữ lại | Loại |
|---|---:|---:|---:|
| Standard | 21.018 | 20.827 | 191 |
| Target | 3.422 | 3.399 | 23 |
| Tổng | 24.440 | **24.226** | 214 |

Cả 42 người được giữ trong phiên bản dữ liệu cuối. Tỷ lệ giữ lượt khoảng 99,12%.

**Hình có thể dùng khi làm slide:** ảnh sub-01 trước/sau ICA. Cần nói rõ đường trước và sau là gì, tại sao dùng ảnh này, và nó minh họa tác động xử lý tín hiệu của một người.

**Câu hỏi tự kiểm tra:** ICA loại thành phần hay loại lượt? Vì sao không bỏ cả 13 người không có thành phần đạt ngưỡng?

## 4. Chia dữ liệu để đánh giá như thế nào?

### Ý chính cần truyền đạt

Chia theo người để người trong test không xuất hiện trong train.

| Tập cơ sở | Số người | Standard | Target | Tổng lượt |
|---|---:|---:|---:|---:|
| Train | 34 | 16.931 | 2.761 | 19.692 |
| Test | 8 | 3.896 | 638 | 4.534 |

- **ML:** fit cả 34 người train, với cấu hình cố định.
- **DL:** tách 4 người validation bên trong 34 người train, còn 30 người fit.
- DL có 17.383 lượt fit và 2.309 lượt validation.
- Hai phía dùng cùng 8 người test.
- Validation dùng chọn checkpoint DL. Test dùng đánh giá kết quả chính và phân tích occlusion mô tả.

Validation của DL: sub-10, sub-20, sub-27, sub-28.

Test: sub-02, sub-07, sub-08, sub-09, sub-15, sub-16, sub-18, sub-41.

Tập test có người chưa xuất hiện trong fit. Vì vậy, kết quả phản ánh khả năng dự đoán trên người chưa gặp trong lần chia này. ML và DL có cách fit/chọn mô hình khác nhau; khi so sánh, cần hiểu rằng đây là so sánh các hệ thống đã triển khai với các quy trình đó.

**Câu hỏi tự kiểm tra:** Nếu một người xuất hiện ở cả train và test thì ta còn đánh giá khả năng chuyển sang người mới rõ ràng như hiện tại không?

## 5. ML và DL học từ đầu vào khác nhau như thế nào?

### Ý chính cần truyền đạt

Cùng bắt đầu từ EEG đã xử lý, nhưng ML nhận đặc trưng nhóm tính trước, còn DL nhận trực tiếp chuỗi tín hiệu.

### Nhánh ML: trích đặc trưng trung bình 50 ms

- Chia khoảng 0–1.000 ms thành **20 cửa sổ 50 ms**.
- Trong mỗi cửa sổ, tính trung bình tín hiệu riêng cho từng kênh.
- **16 kênh × 20 cửa sổ = 320 đặc trưng cho một trial**.
- Không gộp 16 kênh thành một kênh và không lấy trung bình nhiều trial thành một trial.

Việc trích đặc trưng tạo biểu diễn biên độ theo thời gian gọn hơn cho ML. Nó vừa giảm kích thước, vừa thể hiện mức điện thế trung bình ở từng giai đoạn sau kích thích.

Các mô hình:

| Mô hình | Cấu hình cốt lõi |
|---|---|
| Majority baseline | Luôn dự đoán lớp standard phổ biến hơn |
| Shrinkage LDA | StandardScaler, LDA lsqr, shrinkage tự động, prior hai lớp bằng nhau |
| RBF SVM | StandardScaler, kernel RBF, C=1, gamma=scale, class_weight=balanced |

### Nhánh DL: học đặc trưng từ chuỗi EEG

- Đầu vào trực tiếp: **16 × 129**.
- Compact EEG CNN: **1.162 tham số**, cấu hình nhỏ gọn triển khai trong dự án.
- EEG-Inception: **15.310 tham số**, dùng nhiều thang thời gian, từ EEGInceptionERP của Braindecode.
- Hai mạng đều hoàn thành **100 epoch**.
- AdamW, learning rate 0,001, weight decay 0,01, batch size 64, không dừng sớm.
- Chuẩn hóa theo từng kênh bằng thống kê chỉ tính từ người thuộc tập fit.
- Dùng cross-entropy có trọng số lớp để tăng đóng góp của target ít gặp.
- Chọn checkpoint có Macro-F1 validation cao nhất: Compact CNN ở epoch 83, EEG-Inception ở epoch 80.

**Câu hỏi tự kiểm tra:** 320 đặc trưng đến từ đâu? Vì sao train 100 epoch nhưng chọn checkpoint ở epoch 80 hoặc 83?

## 6. Kết quả chính là gì và đọc thước đo như thế nào?

### Ý chính cần truyền đạt

EEG-Inception đạt kết quả cao nhất trên tập test chung trong các cấu hình đã thực hiện.

| Mô hình | Macro-F1 test | Balanced accuracy |
|---|---:|---:|
| Majority baseline | 0,4622 | 0,5000 |
| Shrinkage LDA | 0,7103 | 0,7802 |
| RBF SVM | 0,7578 | 0,7432 |
| Compact EEG CNN | 0,7937 | 0,8086 |
| EEG-Inception | **0,8440** | **0,8632** |

### Giải thích thước đo

- **Macro-F1:** tính F1 riêng cho mỗi lớp rồi lấy trung bình bằng nhau. F1 phụ thuộc cả precision và recall.
- **Balanced accuracy:** trung bình recall của standard và target.
- **Target recall:** trong tất cả lượt thật sự là target, mô hình nhận đúng bao nhiêu lượt.
- **Confusion matrix:** số dự đoán đúng/sai cụ thể. Trong bài này, hàng là nhãn thật, cột là nhãn dự đoán; thứ tự standard rồi target.

Baseline có Macro-F1 khoảng 0,4622 vì F1 của target bằng 0, còn F1 của standard không bằng 1. Balanced accuracy của baseline là 0,5. Không nhầm Macro-F1 với accuracy hoặc balanced accuracy.

### Các số lỗi cụ thể trên test

| Mô hình | Standard đúng | Standard đoán thành target | Target đoán thành standard | Target đúng |
|---|---:|---:|---:|---:|
| Majority baseline | 3.896 | 0 | 638 | 0 |
| Shrinkage LDA | 3.258 | 638 | 176 | 462 |
| RBF SVM | 3.690 | 206 | 294 | 344 |
| Compact EEG CNN | 3.620 | 276 | 199 | 439 |
| EEG-Inception | 3.673 | 223 | 138 | 500 |

EEG-Inception nhận đúng **500/638 target**, khoảng 78,4%. So với SVM, mạng này nhận thêm 156 target, đồng thời tăng 17 lượt standard bị dự đoán thành target.

Cách kết luận: **Trong các cấu hình và cách chia theo người của dự án, hai mạng DL đạt Macro-F1 cao hơn các mô hình ML đã thử.** Không suy rộng thành mọi mô hình DL luôn tốt hơn mọi mô hình ML.

**Hình có thể dùng:** biểu đồ Macro-F1 và confusion matrix của SVM/EEG-Inception.

**Câu hỏi tự kiểm tra:** Vì sao LDA có balanced accuracy cao hơn SVM nhưng Macro-F1 thấp hơn SVM?

## 7. Nhóm giải thích mô hình bằng cách nào?

### Ý chính cần truyền đạt

Các hình mô tả tín hiệu và phép che thời gian giúp hiểu dữ liệu cũng như những khoảng thời gian có ích cho mô hình.

### 7.1. ERP trung bình tại Pz

ERP được tạo bằng cách căn các lượt theo mốc kích thích rồi lấy trung bình để quan sát phản ứng chung.

- Trục ngang: thời gian sau kích thích.
- Trục dọc: điện thế tại Pz.
- Đường standard và target: tín hiệu trung bình của mỗi lớp.
- Hình dùng nhóm người train và trọng số bằng nhau giữa những người tham gia.
- Target có phần điện thế dương rộng, đỉnh trong khoảng 300–600 ms gần **445 ms**, khoảng **5,84 µV**.

Đây là hình trực quan hóa lấy trung bình nhiều lượt. Đầu vào của mô hình vẫn là từng trial riêng biệt.

### 7.2. Phân bố đặc trưng ML

Histogram minh họa một số đặc trưng trung bình 50 ms tại Pz. Mỗi giá trị đến từ một trial.

Các phân bố standard và target có chồng lấn. Vì vậy, chỉ một đặc trưng chưa tách hoàn toàn hai lớp; mô hình kết hợp nhiều cửa sổ và nhiều kênh. Histogram minh họa đầu vào, không trực tiếp đo độ quan trọng của đặc trưng đối với mô hình.

### 7.3. Temporal occlusion

Cách làm:

1. Dùng checkpoint đã train, kiểm tra dự đoán với đầu vào đầy đủ.
2. Che một khoảng 100 ms trên cả 16 kênh bằng giá trị 0 sau chuẩn hóa, tương đương trung bình kênh của tập fit.
3. Cho mô hình dự đoán lại mà không train thêm.
4. Tính mức giảm: Macro-F1 chưa che trừ Macro-F1 sau che.
5. Lặp lại cho các khoảng khác nhau.

Nếu điểm giảm, đoạn bị che có thông tin hữu ích cho mô hình theo phép thử này. Không nhất thiết mọi lần che đều làm điểm giảm.

| Mạng | Khoảng che gây giảm mạnh nhất | Macro-F1 chưa che | Sau che | Mức giảm |
|---|---|---:|---:|---:|
| Compact EEG CNN | 500–600 ms | 0,7937 | 0,7721 | 0,0216 |
| EEG-Inception | 700–800 ms | 0,8440 | 0,8117 | 0,0323 |

Các mạng sử dụng thông tin trong khoảng 300–600 ms; EEG-Inception còn nhạy với thông tin ở khoảng 600–900 ms. Phép thử xác định khoảng thời gian hữu ích. Do che cả 16 kênh đồng thời, nó chưa cho biết kênh nào đóng góp nhiều nhất hoặc xác định nguồn thần kinh cụ thể.

**Câu hỏi tự kiểm tra:** Che đoạn nào làm điểm giảm có nghĩa gì? Vì sao chưa thể nói đó chắc chắn là P300 hay tín hiệu bấm nút?

## 8. Phân tích bổ sung về thời gian phản ứng

### Ý chính cần truyền đạt

Kiểm tra xem khả năng nhận diện target có khác nhau giữa các lượt bấm nút nhanh, vừa và chậm không. Phân tích áp dụng cho tất cả mô hình.

### Cách thực hiện

- Ghép epoch target đã giữ với marker kích thích gốc theo người và vị trí mẫu.
- Tìm marker S 1 đầu tiên từ 100 ms đến trước 1.000 ms sau kích thích, đồng thời trước kích thích S 5/S 6/S 7 tiếp theo.
- Dùng thời gian bấm nút để chia nhóm dự đoán, **không đưa nó thành đầu vào mô hình**.
- Ngưỡng phân vị được tính từ target hợp lệ của 30 người fit, xấp xỉ **446 ms và 582 ms**. Code dùng giá trị đầy đủ độ chính xác; số trình bày được làm tròn.
- Chỉ đánh giá trên **4 người validation**, gồm 2.309 mẫu: 1.985 standard và 324 target.
- ML được fit lại trên cùng 30 người như DL cho phân tích này. Hai checkpoint DL được dùng lại, không train lại.
- Đây là phân tích bổ sung trên validation, khác với kết quả test chính thức ở mục 6.

### Kết quả: target recall theo nhóm

| Mô hình | Nhanh, 51 target | Vừa, 163 target | Chậm, 95 target | Không có phản hồi hợp lệ, 15 target |
|---|---:|---:|---:|---:|
| Majority baseline | 0% | 0% | 0% | 0% |
| Shrinkage LDA | 94,1% | 86,5% | 82,1% | 40,0% |
| RBF SVM | 90,2% | 84,0% | 76,8% | 33,3% |
| Compact CNN | 96,1% | 83,4% | 74,7% | 26,7% |
| EEG-Inception | 96,1% | 88,3% | 85,3% | 20,0% |

### Cách diễn giải

- Cả bốn mô hình học được có target recall tổng hợp giảm từ nhóm nhanh sang vừa rồi chậm.
- EEG-Inception giữ recall cao nhất ở nhóm vừa và chậm.
- Nhóm không tìm thấy phản hồi hợp lệ ít mẫu, nên cần thận trọng khi diễn giải.
- Sub-27 đóng góp **42/51 target nhanh**; sub-10 đóng góp **14/15 target không có phản hồi hợp lệ**. Thành phần người không đồng đều có thể ảnh hưởng xu hướng tổng hợp.
- Validation đã dùng chọn checkpoint DL, nên phần này là phân tích mô tả, không phải một đánh giá độc lập mới.

Kết luận hiện tại: **Có mối liên hệ quan sát được giữa nhóm thời gian phản ứng và khả năng nhận diện target trên nhóm validation này.** Chưa chứng minh phản ứng chậm gây dự đoán sai hoặc mô hình học tín hiệu bấm nút.

“Không có phản hồi hợp lệ” nghĩa là không tìm thấy marker thỏa quy tắc ghép, không khẳng định người đó hoàn toàn không bấm nút ngoài khoảng này.

**Câu hỏi tự kiểm tra:** Vì sao cần xem tiếp xu hướng trong từng người trước khi kết luận mạnh hơn?

## 9. Kết luận và định hướng tiếp theo

### Trả lời ngắn gọn ba câu hỏi của đề

1. **Kết quả tốt nhất:** EEG-Inception đạt Macro-F1 test 0,8440 và balanced accuracy 0,8632.
2. **ML so với DL:** cả hai mạng DL vượt các cấu hình ML đã thử về Macro-F1 trên lần chia này.
3. **Giải thích mô hình:** occlusion chỉ ra các khoảng thời gian có ích; kết hợp ERP giúp hiểu thêm thông tin mà mạng có thể sử dụng, nhưng chưa xác định nguồn não hay quan hệ nhân quả.

### Thông điệp cuối cùng

Nhóm xây dựng quy trình từ EEG thô đến phân loại từng lượt standard/target trên những người chưa xuất hiện trong tập fit. EEG-Inception đạt kết quả cao nhất. Trực quan hóa và occlusion giúp hiểu những khoảng thời gian có ích cho dự đoán; phân tích thời gian phản ứng bổ sung góc nhìn về những trường hợp mô hình dễ bỏ sót target.

### Định hướng phát triển

- Phân tích thời gian phản ứng riêng trong từng người.
- Lặp lại các lần chia theo người và seed để đánh giá độ ổn định.
- So sánh bộ kênh và thiết lập tiền xử lý trong cùng quy trình đánh giá.
- Che theo kênh hoặc vùng điện cực và đối chiếu tín hiệu căn theo thời điểm bấm nút.

Đây là hướng đề xuất cho giai đoạn tiếp theo, không mô tả thành những thí nghiệm nhóm đã hoàn thành.

## 10. Phân công đã ghi trong báo cáo

| Thành viên | MSV | Phần đóng góp | Tỷ lệ |
|---|---|---|---:|
| Lê Minh Đức | 24022291 | Preprocessing và chất lượng dữ liệu | 20% |
| Nguyễn Đức Trung | 24022473 | Đặc trưng ERP và ML truyền thống | 20% |
| Phạm Sỹ Toàn | 24022467 | Huấn luyện CNN và so sánh mô hình | 20% |
| Đỗ Hoàng Minh | 24022399 | Trực quan hóa và giải thích CNN | 20% |
| Đào Văn Việt | 24022489 | Tái lập thực nghiệm, báo cáo và tích hợp | 20% |

Tổng đóng góp: **100%**. Phân công nói và thời lượng trình bày sẽ chốt sau; chưa mặc định mỗi phần ở tài liệu này là một slide.

## 11. Những điểm cần tránh gây hiểu nhầm khi viết nội dung

- Không đặt standard ở cột “dữ liệu gốc” còn target ở cột “lựa chọn của nhóm”; cả hai đều là lớp cần phân loại.
- Không ghép “42 người” với “chỉ chọn Oddball” như thể đó là một cặp trước/sau. Số người và lựa chọn tác vụ là hai thông tin khác nhau.
- Phân biệt 127 kênh ghi được, 16 kênh đầu vào cuối và 128 Hz sau resample.
- Phân biệt lấy trung bình kênh để tham chiếu, lấy trung bình 50 ms để trích đặc trưng, và lấy trung bình nhiều trial để vẽ ERP.
- Phân biệt ICA loại thành phần với quy tắc biên độ loại epoch.
- Phân biệt baseline correction với majority baseline.
- Phân biệt Macro-F1, balanced accuracy và target recall.
- Ghi rõ kết quả chính trên test, còn phân tích thời gian phản ứng trên validation.
- Phân biệt phát hiện đã quan sát với giả thuyết và định hướng chưa thực hiện.

## 12. Nguồn để đối chiếu khi chỉnh sửa

### Trong repo

- [Báo cáo LaTeX tiếng Anh](../report/latex/main.tex) và [bản tiếng Việt](../report/latex/main_vi.tex).
- [Các phần nội dung tiếng Việt](../report/latex/sections/vi/).
- [Tài liệu tham khảo](../report/latex/references.bib).
- [Metrics ML](../../results/metrics/ml/) và [metrics DL](../../results/metrics/dl/).
- [Kết quả temporal occlusion](../../results/figures/).
- [Summary phân tích thời gian phản ứng](../../results/analysis/response_models/summary.json).
- [Danh sách người và dữ liệu đã chia](../../configs/splits.json).

### Nguồn phương pháp và dataset

- Dataset paper: https://doi.org/10.1093/gigascience/giac015
- OpenNeuro: https://openneuro.org/datasets/ds004621
- MNE ICA: https://mne.tools/stable/auto_tutorials/preprocessing/40_artifact_correction_ica.html
- MNE Epochs: https://mne.tools/stable/generated/mne.Epochs.html
- Bộ kênh tham khảo: https://pmc.ncbi.nlm.nih.gov/articles/PMC4133302/
- Ngưỡng ERP tham khảo: https://doi.org/10.3390/s19112610
- EEGInceptionERP: https://braindecode.org/stable/generated/braindecode.models.EEGInceptionERP.html
- Occlusion: https://captum.ai/api/occlusion.html

Danh mục nguồn đầy đủ nằm trong báo cáo. Khi bổ sung một khẳng định mới ngoài các kết quả đã có, cần kiểm tra nguồn trước khi đưa vào bản thuyết trình.

## 13. Cách cùng chỉnh sửa tiếp

Mạch nội dung chung: **Bài toán → dữ liệu → preprocessing → cách chia → mô hình → kết quả → giải thích → kết luận**.

Ở mỗi lần chỉnh, có thể chỉ rõ số mục và câu cần thay đổi. Ta sẽ chốt lần lượt:

1. Nội dung có đúng và dễ hiểu không?
2. Ý nào bắt buộc phải nói, ý nào dành cho hỏi đáp?
3. Hình hoặc bảng nào minh họa tốt nhất cho từng ý?
4. Cách diễn đạt tiếng Anh và lời nói tương ứng.
5. Cuối cùng mới chốt số slide, bố cục và thời lượng.
