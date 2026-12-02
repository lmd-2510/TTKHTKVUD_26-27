# Outline mở rộng khoảng 20 phút

**Trạng thái:** Đề xuất nội dung để cùng rà soát; chưa dựng slide hay chốt thiết kế.  
**Nguồn nội dung:** [presentation_content_vi.md](presentation_content_vi.md).  
**Mục tiêu:** Bổ sung kiến thức cơ bản để người chưa quen EEG/ML vẫn theo được mạch bài.

## Thời lượng và phạm vi

Theo yêu cầu hiện tại, dùng **22 slide chính**, thời gian nội dung dự kiến **19 phút 05 giây**, còn khoảng **55 giây** cho chuyển người hoặc nhịp nói. Có **8 slide dự phòng**, tổng 30 mục đề xuất. Hỏi đáp chưa nằm trong 20 phút này.

**Lưu ý về đề bài:** slide ban đầu ghi thuyết trình tối đa 10 phút. Đây là bản đầy đủ khoảng 20 phút theo yêu cầu hiện tại, không phải xác nhận giảng viên đã thay đổi giới hạn. Nếu giới hạn 10 phút vẫn áp dụng, dùng lộ trình rút gọn ở cuối file.

Không đưa toàn bộ phần giải thích tiếng Việt lên slide. Phần đó để người trình bày hiểu và chuẩn bị nói.

## Cách đối chiếu PDF

- [PDF tiếng Việt](../report/latex/report_latex_vi.pdf): hiện 21 trang.
- [PDF tiếng Anh](../report/latex/report_latex_en.pdf): hiện 22 trang.
- Số trang là **thứ tự trong trình xem PDF, tính bìa là trang 1**, khác số in chân trang sau bìa.
- Nếu biên dịch lại làm đổi trang, tìm theo mục báo cáo. Bản đồ không áp dụng cho PDF cũ `report_complete`.
- Các ví dụ đơn giản hóa chỉ giải thích cấu trúc/phương pháp, không tự đặt số rồi gọi là dữ liệu thực.

## Danh sách slide chính

| Slide | Chủ đề | Thời lượng |
|---|---|---:|
| 1 | Tiêu đề và giới thiệu nhóm | 20 giây |
| 2 | Mục tiêu và câu hỏi nghiên cứu | 35 giây |
| 3 | EEG, kênh đo và tác vụ Oddball | 50 giây |
| 4 | Dataset và nhãn sử dụng | 55 giây |
| 5 | Một mẫu single-trial thực sự là gì? | 40 giây |
| 6 | Quy trình preprocessing | 40 giây |
| 7 | Tham chiếu, lọc và chỉnh nền khác nhau ra sao? | 50 giây |
| 8 | ICA làm gì và vì sao nhóm dùng nó | 65 giây |
| 9 | Chọn kênh, loại epoch và đầu ra preprocessing | 55 giây |
| 10 | Chia theo người và vai trò validation | 50 giây |
| 11 | 320 đặc trưng ML được tạo như thế nào? | 60 giây |
| 12 | Ba mô hình ML và vai trò baseline | 60 giây |
| 13 | CNN học chuỗi EEG như thế nào? | 55 giây |
| 14 | Huấn luyện và chọn checkpoint DL | 65 giây |
| 15 | Cách đọc confusion matrix và các metric | 65 giây |
| 16 | Kết quả phân loại chính | 65 giây |
| 17 | ERP và phân bố đặc trưng ML | 45 giây |
| 18 | Giải thích DL bằng temporal occlusion | 60 giây |
| 19 | Cách nghiên cứu thời gian phản ứng | 65 giây |
| 20 | Phân tích bổ sung về thời gian phản ứng | 65 giây |
| 21 | Trả lời ba câu hỏi và kết luận | 35 giây |
| 22 | Định hướng tiếp theo và hỏi đáp | 45 giây |
| **Tổng** | | **1.145 giây = 19 phút 05 giây** |

Mạch kể: bài toán → kiến thức dữ liệu → preprocessing → chia tập → ML/DL → metric và kết quả → giải thích → nghiên cứu bổ sung → kết luận.

---

## Slide 1. Tiêu đề và giới thiệu nhóm

**Thời lượng dự kiến:** 20 giây.

**Tiêu đề tiếng Anh dự kiến:** Single-Trial EEG Classification in the Oddball Task

**Mục đích:** Cho người nghe biết tên đề tài và nhóm thực hiện.

### Nội dung hiển thị dự kiến

- Single-Trial EEG Classification in the Oddball Task
- Nencki–Symfonia EEG/ERP dataset
- AIT3012 — 23 November 2026
- Lê Minh Đức, Nguyễn Đức Trung, Phạm Sỹ Toàn, Đỗ Hoàng Minh, Đào Văn Việt.

### Ý cần nói bằng lời

Nhóm nghiên cứu khả năng phân biệt standard và target bằng một lượt EEG, so sánh ML truyền thống với hai mạng DL.

**Không cần đưa lên trang bìa:** bảng kết quả, cấu hình model hoặc bảng đóng góp. MSV và đóng góp đầy đủ nằm ở slide dự phòng 29.

**Đối chiếu:** PDF VI trang 1; PDF EN trang 1.

**Chuyển ý:** “Trước hết, nhóm xác định ba câu hỏi nghiên cứu.”

## Slide 2. Mục tiêu và câu hỏi nghiên cứu

**Thời lượng dự kiến:** 35 giây.

**Tiêu đề tiếng Anh dự kiến:** Research questions

**Mục đích:** Giải thích vì sao bài có cả phân loại, so sánh mô hình và giải thích DL.

### Nội dung hiển thị dự kiến

1. How well can we classify a single standard or target trial?
2. Do the tested DL models outperform classical ML?
3. Which EEG information supports the networks’ predictions?

Additional analysis: target detection across response-time groups.

### Ý cần nói bằng lời

Ba câu hỏi đầu lấy từ đề bài. Phân tích thời gian phản ứng là phần bổ sung, giúp xem mô hình dễ bỏ sót target trong trường hợp nào. Nó không thay mục tiêu phân loại standard/target.

**Đối chiếu:** Mục 2 và 11 của báo cáo. PDF VI trang 3 và 18; PDF EN trang 3 và 19–20.

**Chuyển ý:** “Để trả lời các câu hỏi đó, nhóm dùng phần Oddball của dataset.”

## Slide 3. EEG, kênh đo và tác vụ Oddball

**Thời lượng dự kiến:** 50 giây.

**Tiêu đề tiếng Anh dự kiến:** EEG and the Oddball task

**Mục đích:** Bổ sung nền tảng cho người chưa quen tín hiệu thần kinh.

### Nội dung hiển thị dự kiến

- EEG records electrical potential differences at scalp electrodes over time.
- A channel is a recording location, not a participant or a trial.
- Standard: frequent stimulus.
- Target: rare stimulus that requires a button response.
- Distractor: another rare stimulus in the original task.

### Giải thích tiếng Việt và ý cần nói

Mỗi kênh có thể hình dung như một đường ghi điện thế theo thời gian tại một vị trí điện cực trên da đầu. Nhiều kênh ghi đồng thời tạo nhiều đường tín hiệu. Trong Oddball, các kích thích thường gặp xen với kích thích hiếm; người tham gia có nhiệm vụ bấm nút với target.

Ví dụ thứ tự để giải thích: standard, standard, target, standard, distractor. Phải ghi đây là minh họa, không phải trích thứ tự thực của một người. Không nói điện cực nằm bên trong não hoặc đo riêng một tế bào.

**Hình/bảng hoặc cách thể hiện:** Một ví dụ chuỗi kích thích và mô tả nhiều kênh theo thời gian; chưa cần thông số xử lý.

**Đối chiếu:** Mục 2–3. PDF VI trang 3–4; PDF EN trang 3–4. Đây là phần diễn giải cơ bản bổ sung.

**Câu hỏi tự kiểm tra:** Phân biệt được channel, participant và trial chưa?

## Slide 4. Dataset và nhãn sử dụng

**Thời lượng dự kiến:** 55 giây.

**Tiêu đề tiếng Anh dự kiến:** Dataset and class labels

**Mục đích:** Giúp người nghe hình dung đúng dữ liệu và nhãn trước khi nghe preprocessing.

### Nội dung hiển thị dự kiến: chia rõ ba nhóm thông tin

**A. Dữ liệu sử dụng**

- Nencki–Symfonia, OpenNeuro ds004621.
- 42 participants, Oddball recordings.
- Raw EEG: 127 channels at 1,000 Hz.

**B. Cách gán nhãn**

| Event | Stimulus | Use |
|---|---|---|
| S 5 | Standard / frequent | Label 0 |
| S 6 | Target | Label 1 |
| S 7 | Distractor | Excluded from classification |

### Ý cần nói bằng lời

127 kênh và 1.000 Hz mô tả bản ghi gốc. Cấu trúc một mẫu sau tiền xử lý được giải thích ở slide 5. Cả đoạn EEG có một nhãn theo kích thích làm mốc, không phải mỗi thời điểm có một nhãn. Standard và frequent là hai cách gọi cùng một lớp. Bấm nút không quyết định lại nhãn kích thích.

**Cách thể hiện:** thông tin dataset ở trên, bảng nhãn ở giữa, mô tả một mẫu ở dưới. Không ghép các ý không cùng loại vào hai cột “Recording / Our selection”. Không để standard và target thành hai phía của một phép so sánh trước/sau.

**Đối chiếu:** Mục 3 và 4 của báo cáo. PDF VI trang 3–5; PDF EN trang 3–6.

**Chi tiết dành cho hỏi đáp:** file EEG/VHDR/VMRK/TSV và marker S 1, xem slide 23.

## Slide 5. Một mẫu single-trial thực sự là gì?

**Thời lượng dự kiến:** 40 giây.

**Tiêu đề tiếng Anh dự kiến:** One EEG trial and one label

**Mục đích:** Giúp người nghe hình dung đơn vị dữ liệu được phân loại.

### Nội dung hiển thị dự kiến

- One standard or target onset defines one EEG trial.
- Time zero is the onset of that stimulus.
- Final model input: 16 channels × 129 time points over 0–1,000 ms.
- One label for the whole trial: standard or target.

### Giải thích tiếng Việt và ý cần nói

Cắt một đoạn tín hiệu gắn với một mốc kích thích. Đoạn có nhiều kênh và nhiều số đo theo thời gian, nhưng chỉ có một nhãn theo kích thích làm mốc. Không phải mỗi điểm thời gian mang một nhãn 0/1.

Ví dụ minh họa: mẫu A chứa bảng số đo 16 hàng kênh × 129 cột thời gian, nhãn 0; mẫu B có cùng cấu trúc, nhãn 1. Những số này mô tả đầu vào sau preprocessing. Single-trial không có nghĩa mẫu chỉ được dùng một lần khi train. Nó khác việc gộp nhiều lượt để tạo một dự đoán.

**Hình/bảng hoặc cách thể hiện:** Một bảng nhỏ minh họa cấu trúc kênh × thời gian; không tự đặt số rồi gọi là dữ liệu thực.

**Đối chiếu:** Mục 3.3, 4 và 7.1. PDF VI trang 4–5, 9; PDF EN trang 4–6, 10.

**Câu hỏi tự kiểm tra:** Một mẫu có bao nhiêu nhãn? Single-trial có đồng nghĩa train một lần không?

## Slide 6. Quy trình preprocessing

**Thời lượng dự kiến:** 40 giây.

**Tiêu đề tiếng Anh dự kiến:** Preprocessing pipeline

**Mục đích:** Nói rõ biến đổi từ EEG thô thành đầu vào dùng cho cả ML và DL.

### Nội dung hiển thị dự kiến

1. Channel checks and common-average reference.
2. Band-pass filtering: 0.5–30 Hz.
3. Participant-specific ICA and signal reconstruction.
4. Select 16 channels and resample to 128 Hz.
5. Epoching and baseline correction: −200 to 0 ms.
6. Amplitude rejection and model input: 0–1,000 ms.

Đi kèm chú thích ngắn: Peak-to-peak rejection above 150 µV or below 0.1 µV.

### Ý cần nói bằng lời

Tham chiếu trung bình thay mốc điện thế. Lọc giữ khoảng tần số đã chọn. ICA tách và loại thành phần được xác định là nhiễu rồi dựng lại tín hiệu. Chỉ sau đó mới chọn 16 kênh. Đoạn trước kích thích dùng chỉnh nền, đoạn sau kích thích dùng học. Ngưỡng loại dùng biên độ đỉnh-đỉnh trên epoch, không phải ngưỡng tần số.

**Cách thể hiện:** danh sách theo thứ tự hoặc sơ đồ quy trình. Không đưa tên đủ 16 kênh và mọi thông số ICA lên slide chính.

**Đối chiếu:** Mục 4.1–4.3. PDF VI trang 5–6; PDF EN trang 5–7.

**Chi tiết dành cho hỏi đáp:** slide 24.

## Slide 7. Tham chiếu, lọc và chỉnh nền khác nhau ra sao?

**Thời lượng dự kiến:** 50 giây.

**Tiêu đề tiếng Anh dự kiến:** Reference, filtering and baseline correction

**Mục đích:** Giải thích các bước thường bị nhầm lẫn.

### Nội dung hiển thị dự kiến

| Step | Operation | Purpose |
|---|---|---|
| Common-average reference | Subtract the channel average at each time point | Set a common reference |
| 0.5–30 Hz filter | Keep the selected frequency band | Reduce drift and out-of-band activity |
| Baseline correction | Subtract each channel’s prestimulus mean within a trial | Adjust the trial baseline |

Baseline: −200 to 0 ms. Model input: 0 to 1,000 ms.

### Giải thích tiếng Việt và ý cần nói

Tham chiếu trung bình lấy trung bình giữa các kênh tại từng thời điểm. Chỉnh nền lấy trung bình theo thời gian trước kích thích, riêng từng kênh trong từng epoch. Hai phép trung bình khác nhau.

Lọc 0,5–30 Hz không có nghĩa xóa điểm nào có điện thế quá lớn. Sau chỉnh nền, chỉ phần 0–1.000 ms đưa vào model. Baseline correction cũng khác mô hình majority baseline.

**Hình/bảng hoặc cách thể hiện:** Bảng ba thao tác và trục thời gian đánh dấu −200, 0 và 1.000 ms.

**Đối chiếu:** Mục 4.2. PDF VI trang 5–6; PDF EN trang 5–6.

**Câu hỏi tự kiểm tra:** Đoạn −200–0 ms có nằm trong input cuối cùng của mô hình không?

## Slide 8. ICA làm gì và vì sao nhóm dùng nó

**Thời lượng dự kiến:** 65 giây.

**Tiêu đề tiếng Anh dự kiến:** ICA artifact correction

**Mục đích:** Giải thích một quyết định của nhóm dựa trên kiểm tra dữ liệu, thay vì chỉ kể tên các bước.

### Nội dung hiển thị dự kiến

- Sub-01 pilot: **187 / 579 retained trials** before component removal.
- After reviewed removal of ICA component 0: **577 / 579**, using the same amplitude thresholds.

Kết quả toàn bộ cohort chuyển sang slide 9; ở đây tập trung giải thích ví dụ sub-01.

### Hình minh họa

[EEG sub-01 trước/sau ICA](../report/latex/figures/sub-01-before-after.png).

### Ý cần nói bằng lời

Lần đầu nhiều mẫu bị loại do các xung lớn ở vùng trán. Nhóm kiểm tra thành phần ICA và tín hiệu Fp1/Fp2. Ví dụ sub-01 cho thấy xử lý nhiễu trước kiểm tra biên độ giúp giữ thêm mẫu. Với 13 người không đạt quy tắc tự động, nhóm giữ tín hiệu đã lọc, không bỏ người đó hoặc ép loại thành phần.

Không nói “ICA loại 392 mẫu”. ICA xử lý thành phần; bước ngưỡng sau đó loại epoch. Cũng không dùng số mẫu giữ lại cao để tự kết luận mọi tín hiệu đã sạch hoàn toàn.

**Đối chiếu:** Mục 4.4–4.5. PDF VI trang 6–8; PDF EN trang 7–9.

**Chi tiết dành cho hỏi đáp:** ngưỡng và bảng số mẫu từng lớp ở slide 24.

## Slide 9. Chọn kênh, loại epoch và đầu ra preprocessing

**Thời lượng dự kiến:** 55 giây.

**Tiêu đề tiếng Anh dự kiến:** Final preprocessing outputs

**Mục đích:** Chốt đầu ra và quy tắc chất lượng trước khi học máy.

### Nội dung hiển thị dự kiến

- Select 16 channels after ICA, then resample to 128 Hz.
- Reject an epoch if any selected channel has peak-to-peak amplitude >150 µV or <0.1 µV.

| Class | Candidates | Retained | Rejected |
|---|---:|---:|---:|
| Standard | 21,018 | 20,827 | 191 |
| Target | 3,422 | 3,399 | 23 |
| Total | 24,440 | 24,226 | 214 |

42 participants retained. ICA component removal in 29 participants; no qualifying component in 13.

### Giải thích tiếng Việt và ý cần nói

Đỉnh-đỉnh là giá trị lớn nhất trừ giá trị nhỏ nhất của một kênh trong epoch. Không phải chỉ kiểm tra một điểm có vượt +150 µV. Nếu một kênh được chọn không đạt quy tắc, epoch bị loại.

13 người không có thành phần đạt điều kiện vẫn giữ tín hiệu đã lọc, không bị bỏ khỏi dataset. Chọn 16 kênh làm đầu vào gọn hơn theo cấu hình nghiên cứu ERP đã chọn. Giữ nhiều mẫu hơn không tự chứng minh model tốt hơn. Hai ngưỡng có nguồn đối chiếu và điều chỉnh cho dự án, không gọi là ngưỡng tối ưu phổ quát.

**Hình/bảng hoặc cách thể hiện:** Bảng số lượt và dòng kích thước cuối 16 × 129. Danh sách kênh chi tiết ở phần dự phòng.

**Đối chiếu:** Mục 4.5. PDF VI trang 7–8; PDF EN trang 8–9.

**Câu hỏi tự kiểm tra:** Có bao nhiêu người bị bỏ khỏi dữ liệu cuối? Đáp án: không người nào trong 42 người.

## Slide 10. Chia theo người và vai trò validation

**Thời lượng dự kiến:** 50 giây.

**Tiêu đề tiếng Anh dự kiến:** Participant-level data split

**Mục đích:** Giải thích cách đánh giá và sự khác nhau giữa input ML/DL.

### Nội dung hiển thị dự kiến

| System | Fit participants | Validation | Common test |
|---|---:|---|---:|
| Classical ML | 34 | Fixed model settings | 8 participants |
| Deep learning | 30 | 4 participants | Same 8 participants |

- Common test set: **4,534 trials**, including **638 targets**.

### Ý cần nói bằng lời

Chia theo người giúp người trong test không xuất hiện ở fit. Bốn người validation của DL nằm trong 34 người train ban đầu. ML và DL cùng dùng một tập test, nhưng cách fit và chọn mô hình khác nhau. Với ML, trung bình 50 ms được tính riêng cho từng kênh của từng trial; không gộp các trial với nhau và không gộp 16 kênh thành một.

**Cách thể hiện:** bảng chia người và số mẫu test chung. Hai loại đầu vào sẽ được giải thích ở slide 11 và 13. Không viết đơn giản “train 34 / test 8” rồi bỏ qua validation của DL.

**Đối chiếu:** Mục 5, 6.1 và 7. PDF VI trang 8–10; PDF EN trang 9–11.

**Chi tiết dành cho hỏi đáp:** danh sách người, số mẫu và ví dụ 320 feature ở slide 25.

## Slide 11. 320 đặc trưng ML được tạo như thế nào?

**Thời lượng dự kiến:** 60 giây.

**Tiêu đề tiếng Anh dự kiến:** ML feature extraction

**Mục đích:** Giải thích cụ thể việc lấy trung bình cửa sổ 50 ms.

### Nội dung hiển thị dự kiến

- Split 0–1,000 ms into 20 consecutive 50 ms windows.
- Calculate the mean amplitude for each channel in each window.
- 16 channels × 20 windows = 320 features per trial.
- Keep one label per trial.

### Giải thích tiếng Việt và ý cần nói

Riêng kênh Pz của một trial tạo 20 số: trung bình 0–50 ms, 50–100 ms và các khoảng tiếp theo. Làm tương tự cho 16 kênh rồi nối thành vector 320 giá trị.

Không gộp 16 kênh thành một đường, không gộp nhiều trial với nhau. Biểu diễn gọn hơn, mô tả biên độ trung bình theo từng giai đoạn sau kích thích. 50 ms không tương ứng số nguyên điểm mẫu ở 128 Hz nên code chọn theo mốc thời gian; không nói mọi cửa sổ luôn chứa đúng cùng số điểm.

**Hình/bảng hoặc cách thể hiện:** Một hàng cửa sổ 50 ms và ví dụ cấu trúc vector; nếu dùng số tự đặt phải ghi là minh họa.

**Đối chiếu:** Mục 6.1. PDF VI trang 8–9; PDF EN trang 9–10.

**Câu hỏi tự kiểm tra:** Tại sao nhánh ML nhận 16 × 20 còn DL nhận 16 × 129?

## Slide 12. Ba mô hình ML và vai trò baseline

**Thời lượng dự kiến:** 60 giây.

**Tiêu đề tiếng Anh dự kiến:** Classical ML models

**Mục đích:** Giải thích ý nghĩa mô hình, không chỉ liệt kê tên.

### Nội dung hiển thị dự kiến

| Model | Simple role | Main setting |
|---|---|---|
| Majority baseline | Reference that ignores EEG | Always predict standard |
| Shrinkage LDA | Linear classification from features | Automatic shrinkage, equal class priors |
| RBF SVM | Nonlinear classification from features | C=1, gamma=scale, balanced class weights |

StandardScaler precedes LDA and SVM.

### Giải thích tiếng Việt và ý cần nói

Baseline cho biết mức tham chiếu nếu luôn đoán lớp đông hơn. LDA tạo quyết định tuyến tính từ vector đặc trưng; shrinkage giúp ước lượng hiệp phương sai ổn định hơn. SVM RBF cho phép ranh giới phi tuyến.

Không cần giải phương trình trong bài nói cơ bản. Nhấn mạnh LDA/SVM nhận cùng loại 320 feature, dùng cấu hình cố định. Prior/trọng số lớp tác động cách học, không tự tạo thêm sample target trong dữ liệu gốc.

**Hình/bảng hoặc cách thể hiện:** Bảng ba mô hình. Siêu tham số sâu hơn giữ trong ghi chú.

**Đối chiếu:** Mục 6. PDF VI trang 8–9; PDF EN trang 9–10.

**Câu hỏi tự kiểm tra:** Vì sao vẫn cần baseline dù nó không nhận diện được target?

## Slide 13. CNN học chuỗi EEG như thế nào?

**Thời lượng dự kiến:** 55 giây.

**Tiêu đề tiếng Anh dự kiến:** Learning directly from EEG

**Mục đích:** Giải thích CNN với người chỉ biết nó dùng cho ảnh.

### Nội dung hiển thị dự kiến

- Input: 16 channels × 129 time points.
- Temporal filters detect patterns across neighboring time samples.
- Spatial processing combines information across EEG channels.
- Compact EEG CNN: 1,162 parameters.
- EEG-Inception: 15,310 parameters, multiple temporal scales.

### Giải thích tiếng Việt và ý cần nói

CNN có thể trượt bộ lọc trên dãy số theo thời gian, không chỉ trên ảnh. Nó xem một nhóm điểm EEG gần nhau rồi dịch theo trục thời gian để tìm mẫu biến thiên. Xử lý theo kênh kết hợp thông tin từ các vị trí đo.

Khác ML, hai mạng nhận chuỗi nhiều điểm hơn và tự học biểu diễn từ đó, không cần bước gộp cửa sổ 50 ms trước. Compact CNN là kiến trúc của dự án, không gọi là EEGNet nguyên bản. Inception xét nhiều độ dài thời gian trong các nhánh của mạng.

**Hình/bảng hoặc cách thể hiện:** Đầu vào, bộ lọc theo thời gian và kết hợp kênh. Chỉ ghi kernel cụ thể nếu theo đúng code.

**Đối chiếu:** Mục 7.1. PDF VI trang 9; PDF EN trang 10.

**Câu hỏi tự kiểm tra:** CNN có bắt buộc phải nhận ảnh không?

## Slide 14. Huấn luyện và chọn checkpoint DL

**Thời lượng dự kiến:** 65 giây.

**Tiêu đề tiếng Anh dự kiến:** DL training and checkpoint selection

**Mục đích:** Giải thích normalization, class weighting, epoch và validation.

### Nội dung hiển thị dự kiến

- Fit-only channel normalization.
- Weighted cross-entropy for class imbalance.
- AdamW: learning rate 0.001, weight decay 0.01, batch size 64.
- Train for 100 epochs, with early stopping disabled.

| Network | Selected epoch | Best validation Macro-F1 |
|---|---:|---:|
| Compact CNN | 83 | 0.8317 |
| EEG-Inception | 80 | 0.8648 |

### Giải thích tiếng Việt và ý cần nói

Thống kê chuẩn hóa chỉ lấy từ người thuộc fit rồi áp dụng cho validation/test. Trọng số lớp tăng đóng góp của target ít gặp vào loss. Một epoch là một vòng qua tập fit, khác một trial.

Sau mỗi epoch, tính F1 validation và giữ checkpoint tốt nhất. Train đủ 100 epoch nhưng model cuối để test có thể từ epoch 80/83. Đồ thị hiện có là training loss và validation Macro-F1, không phải cặp loss train/validation để so trực tiếp.

**Hình/bảng hoặc cách thể hiện:** [Compact learning curve](../report/latex/figures/learning_compact_eeg_cnn.png) và [Inception learning curve](../report/latex/figures/learning_eeg_inception.png). Ưu tiên hình đủ lớn.

**Đối chiếu:** Mục 7.2. PDF VI trang 9–10; PDF EN trang 11–12.

**Câu hỏi tự kiểm tra:** Vì sao không mặc định lấy checkpoint epoch 100 để test?

## Slide 15. Cách đọc confusion matrix và các metric

**Thời lượng dự kiến:** 65 giây.

**Tiêu đề tiếng Anh dự kiến:** Evaluation metrics

**Mục đích:** Giải thích thước đo trước khi công bố bảng kết quả.

### Nội dung hiển thị dự kiến

- Confusion matrix: rows = true class, columns = prediction.
- Target recall = correctly detected targets / all true targets.
- Target precision = true targets / all predicted targets.
- Macro-F1 = mean of standard F1 and target F1.
- Balanced accuracy = mean of the two class recalls.

### Giải thích tiếng Việt và ý cần nói

Target đoán thành standard là bỏ sót target; standard đoán thành target là báo target sai. Recall quan tâm bỏ sót, precision quan tâm tính đúng của các lần báo target. F1 kết hợp cả hai.

Baseline luôn đoán standard có target F1 bằng 0. Balanced accuracy bằng 0,5, nhưng Macro-F1 khoảng 0,4622. Không gọi F1 0,8440 là accuracy 84,4%. Score trong báo cáo tính từ trial gộp của các người test, không phải trung bình score riêng từng người.

**Hình/bảng hoặc cách thể hiện:** Ma trận 2 × 2 có nhãn hàng/cột và ví dụ baseline. Công thức chi tiết để dự phòng.

**Đối chiếu:** Mục 7.3 và 8. PDF VI trang 10–14; PDF EN trang 12–15.

**Câu hỏi tự kiểm tra:** Vì sao Macro-F1 và balanced accuracy có thể cho thứ hạng khác nhau?

## Slide 16. Kết quả phân loại chính

**Thời lượng dự kiến:** 65 giây.

**Tiêu đề tiếng Anh dự kiến:** Test classification results

**Mục đích:** Trả lời mô hình nào đạt kết quả tốt nhất, bằng các thước đo và số dự đoán cụ thể.

### Nội dung hiển thị dự kiến

| Model | Test Macro-F1 | Balanced accuracy |
|---|---:|---:|
| Majority baseline | 0.4622 | 0.5000 |
| Shrinkage LDA | 0.7103 | 0.7802 |
| RBF SVM | 0.7578 | 0.7432 |
| Compact EEG CNN | 0.7937 | 0.8086 |
| EEG-Inception | **0.8440** | **0.8632** |

Thông điệp nổi bật: EEG-Inception detects **500/638 targets**, compared with **344/638** for SVM.

### Cách thể hiện dự kiến

Biểu đồ cột Macro-F1 cho năm mô hình cùng một bảng gọn chứa hai thước đo, hoặc chỉ bảng nếu biểu đồ làm nội dung trùng lặp. Giữ chú thích “same test participants”.

### Ý cần nói bằng lời

Macro-F1 trung bình đều F1 hai lớp. Balanced accuracy trung bình đều recall hai lớp. Baseline không có Macro-F1 bằng 0,5 vì target F1 bằng 0. Hai mạng DL tốt hơn các cấu hình ML đã thử trên lần chia này. Không khẳng định mọi DL luôn tốt hơn mọi ML.

**Đối chiếu:** Mục 6.2, 7.3 và 8. PDF VI trang 9–14; PDF EN trang 10–15.

**Chi tiết dành cho hỏi đáp:** confusion matrix, số lỗi và công thức metric ở slide 27.

## Slide 17. ERP và phân bố đặc trưng ML

**Thời lượng dự kiến:** 45 giây.

**Tiêu đề tiếng Anh dự kiến:** ERP and ML feature distributions

**Mục đích:** Giúp người nghe liên hệ tín hiệu EEG với biểu diễn đầu vào của mô hình.

### Nội dung hiển thị dự kiến

- Pz target ERP: broad positive response, peak near **445 ms**.
- Each ML feature summarizes one channel over one **50 ms window**.
- Class distributions overlap, so models combine information across channels and windows.

### Hình minh họa

- [ERP tại Pz](../report/latex/figures/erp_pz.png).
- [Phân bố đặc trưng Pz](../report/latex/figures/feature_distributions_pz.png).

Nếu hai hình đặt cùng nhau làm nhãn khó đọc, ưu tiên hình ERP trong phần chính; giữ hình phân bố đầy đủ trong tài liệu đối chiếu/hỏi đáp. Vẫn nói rõ ý nghĩa đặc trưng ML.

### Ý cần nói bằng lời

ERP là hình lấy trung bình nhiều trial để quan sát. Mô hình vẫn nhận từng trial riêng. Đỉnh tại Pz giúp hiểu thời gian phản ứng EEG trung bình, chưa chứng minh riêng nó quyết định dự đoán. Histogram minh họa feature đầu vào, không phải biểu đồ feature importance của LDA/SVM.

**Đối chiếu:** Mục 9.1–9.2. PDF VI trang 14–15; PDF EN trang 15–16.

## Slide 18. Giải thích DL bằng temporal occlusion

**Thời lượng dự kiến:** 60 giây.

**Tiêu đề tiếng Anh dự kiến:** Temporal occlusion of the DL models

**Mục đích:** Trả lời câu hỏi mạng sử dụng thông tin ở những khoảng thời gian nào.

### Nội dung hiển thị dự kiến

Method: mask one **100 ms interval** across all 16 channels, then predict again **without retraining**.

Metric: original Macro-F1 minus masked Macro-F1.

| Network | Largest decrease at | Macro-F1 decrease |
|---|---|---:|
| Compact CNN | 500–600 ms | 0.0216 |
| EEG-Inception | 700–800 ms | 0.0323 |

Thông điệp: Useful information appears in middle and late poststimulus intervals.

### Hình hoặc biểu đồ

Dùng biểu đồ tổng hợp hai mạng từ các JSON `occlusion_compact_eeg_cnn.json` và `occlusion_eeg_inception.json` trong [results/figures](../../results/figures/). Dữ liệu có mười cửa sổ, trục ngang phải nói rõ là đầu mỗi cửa sổ 100 ms.

### Ý cần nói bằng lời

Nếu che một đoạn làm điểm giảm, đoạn đó có thông tin hữu ích theo cách kiểm tra này. Giá trị che bằng 0 sau chuẩn hóa, tương đương trung bình kênh của tập fit. Phép thử chỉ ra khoảng thời gian, chưa xác định kênh đóng góp nhiều nhất hay nguồn não cụ thể. Độ nhạy muộn dẫn đến câu hỏi bổ sung về thời gian phản ứng, chưa tự chứng minh liên quan nhân quả với thao tác bấm nút.

**Đối chiếu:** Mục 9.3 và câu hỏi nghiên cứu 3. PDF VI trang 15–16 và 18; PDF EN trang 16–17 và 19–20.

## Slide 19. Cách nghiên cứu thời gian phản ứng

**Thời lượng dự kiến:** 65 giây.

**Tiêu đề tiếng Anh dự kiến:** Response-time analysis protocol

**Mục đích:** Tách phương pháp phần mở rộng khỏi kết quả test chính.

### Nội dung hiển thị dự kiến

- Match retained target trials to response markers.
- Eligible S 1: first response from 100 ms to below 1,000 ms, before the next stimulus.
- Derive approximately 446/582 ms boundaries from 30 fitting participants.
- Evaluate on four validation participants, with 324 targets.
- Refit ML on those same 30 fitting participants and reuse the DL checkpoints.

### Giải thích tiếng Việt và ý cần nói

Tính độ trễ từ target đến marker bấm nút thỏa quy tắc. Ngưỡng là phân vị 25/75 của target hợp lệ đã giữ trong nhóm fit; không dùng validation để đặt ngưỡng. Code dùng giá trị đầy đủ độ chính xác, số trên slide làm tròn.

Thời gian phản ứng chỉ dùng chia nhóm dự đoán, không thêm vào input model. ML fit lại để cùng 30 người như DL cho riêng phân tích này. Validation đã dùng chọn checkpoint nên đây là mô tả, không phải đánh giá độc lập mới.

**Hình/bảng hoặc cách thể hiện:** Ví dụ trục thời gian có kích thích và bấm nút, không gọi S 1 là target.

**Đối chiếu:** Mục 10.1. PDF VI trang 16–17; PDF EN trang 17–18.

**Câu hỏi tự kiểm tra:** Phân tích này có đổi kết quả test chính hoặc thêm thời gian bấm nút vào model không?

## Slide 20. Phân tích bổ sung về thời gian phản ứng

**Thời lượng dự kiến:** 65 giây.

**Tiêu đề tiếng Anh dự kiến:** Target detection across response-time groups

**Mục đích:** Giới thiệu phần mở rộng về những trường hợp mô hình dễ bỏ sót target.

### Nội dung hiển thị dự kiến

- Exploratory analysis on **4 validation participants**, with **324 targets**.
- Response-time boundaries from the **30 fitting participants**.
- Fast: approximately ≤446 ms. Middle: >446 to ≤582 ms. Slow: >582 ms.

| Model | Fast, n=51 | Middle, n=163 | Slow, n=95 |
|---|---:|---:|---:|
| LDA | 94.1% | 86.5% | 82.1% |
| SVM | 90.2% | 84.0% | 76.8% |
| Compact CNN | 96.1% | 83.4% | 74.7% |
| EEG-Inception | 96.1% | 88.3% | 85.3% |

Bảng trên là **target recall**, không phải Macro-F1. Có thể dùng biểu đồ thay bảng.

Chú thích quan trọng: Participant composition differs across groups. The result is descriptive.

### Ý cần nói bằng lời

Cả bốn mô hình học được có recall tổng hợp thấp hơn ở nhóm chậm so với nhóm nhanh. Inception giữ recall cao nhất ở nhóm vừa và chậm. Thời gian bấm nút chỉ để chia nhóm phân tích, không đưa vào đầu vào mô hình. ML được fit lại trên cùng 30 người như DL cho phần này; kết quả test chính không thay đổi.

Nhóm không có phản hồi hợp lệ gồm 15 target được trình bày ở slide 28. Baseline có target recall 0 ở mọi nhóm nên có thể bỏ khỏi biểu đồ chính để đỡ rối, nhưng phải có trong bảng chi tiết. Chưa kết luận nguyên nhân là tín hiệu vận động.

**Đối chiếu:** Mục 10. PDF VI trang 16–18; PDF EN trang 17–19.

## Slide 21. Trả lời ba câu hỏi và kết luận

**Thời lượng dự kiến:** 35 giây.

**Tiêu đề tiếng Anh dự kiến:** Conclusions

**Mục đích:** Trả lời lại ba câu hỏi ban đầu và khép lại bài trình bày.

### Nội dung hiển thị dự kiến

- **RQ1:** Best observed test Macro-F1: **0.8440**, EEG-Inception.
- **RQ2:** Both tested DL models exceed the initial ML models on this split.
- **RQ3:** Occlusion identifies useful middle and late EEG intervals.



### Ý cần nói bằng lời

Nhóm đã hoàn thành quy trình từ dữ liệu gốc đến đánh giá theo người và giải thích mô hình. Phần thời gian phản ứng tạo thêm góc nhìn hành vi. Các hướng tiếp theo là thí nghiệm đề xuất, không mô tả như kết quả đã hoàn thành.

**Đối chiếu:** Mục 11–13. PDF VI trang 18–19; PDF EN trang 19–20.

## Slide 22. Định hướng tiếp theo và hỏi đáp

**Thời lượng dự kiến:** 45 giây.

**Tiêu đề tiếng Anh dự kiến:** Future directions and questions

**Mục đích:** Nêu bước phát triển dự án từ các kết quả hiện có.

### Nội dung hiển thị dự kiến

- Compare response-time groups within each participant.
- Repeat participant splits and training seeds.
- Compare channel sets and preprocessing settings under a matched protocol.
- Extend explanations across channels and response-aligned EEG.

Thank you. Questions?

### Giải thích tiếng Việt và ý cần nói

Đây là thí nghiệm đề xuất, không phải công việc đã hoàn thành. Ưu tiên xem trong từng người vì các nhóm phản ứng có thành phần người khác nhau. Thử nghiệm chọn model tiếp theo dùng train/validation và cần kế hoạch đánh giá tách riêng để hỗ trợ kết luận mới.

**Hình/bảng hoặc cách thể hiện:** Các hướng phát triển gọn, không biến thành bảng công việc chưa làm dài.

**Đối chiếu:** Mục 12. PDF VI trang 18–19; PDF EN trang 20.

**Câu hỏi tự kiểm tra:** Đã phân biệt kết quả hiện tại và hướng đề xuất chưa?

## Slide dự phòng 23. File dữ liệu và mã sự kiện

**Tiêu đề tiếng Anh dự kiến:** Data files and event codes

**Dùng khi được hỏi:** Dữ liệu lấy từ đâu? EEG, VHDR, VMRK và events.tsv khác nhau thế nào? S 1 có phải một lớp không?

### Nội dung cần có

| File / information | Role |
|---|---|
| .eeg | Continuous EEG signal |
| .vhdr | Header for reading the BrainVision recording |
| .vmrk | Acquisition markers |
| events.tsv | Stimulus and response event metadata |
| channels.tsv | Channel descriptions |
| Shared JSON files | Task and event definitions |

- S 5: standard, S 6: target, S 7: distractor, S 1: button response.
- Download: 42 participants, 213 files, 27.19 GiB.
- Other tasks do not enter this binary classification experiment.

**Đối chiếu:** Mục 3. PDF VI trang 3–4; PDF EN trang 3–5. Nguồn kiểm kê chi tiết còn có `data_acquisition.pdf` được trích dẫn trong báo cáo.

## Slide dự phòng 24. Chi tiết preprocessing và số mẫu

**Tiêu đề tiếng Anh dự kiến:** Preprocessing settings and retained trials

**Dùng khi được hỏi:** Vì sao chọn kênh sau ICA? Ngưỡng loại tính thế nào? 13 người không bị loại thành phần có bị bỏ không?

### Nội dung cần có

- 16 channels: F3, Fz, F4, T7, C3, Cz, C4, T8, CP3, CP4, P3, Pz, P4, PO7, PO8, Oz.
- ICA: up to 30 components per participant, seed 42. Fit on a 250 Hz copy with a 1 Hz high-pass filter.
- Frontal-proxy criterion: candidate for both Fp1/Fp2, absolute correlation ≥0.9 with each.
- Epoch rejection: peak-to-peak >150 µV or <0.1 µV on any selected channel.

| Class | Candidates | Retained | Rejected |
|---|---:|---:|---:|
| Standard | 21,018 | 20,827 | 191 |
| Target | 3,422 | 3,399 | 23 |
| Total | 24,440 | 24,226 | 214 |

Nếu trình bày trên slide thật quá dày, giữ bảng và thông số chính hiển thị; danh sách kênh và cách fit nằm trong ghi chú. Không cần đọc tất cả thông số thành tiếng.

**Ý trả lời:** ICA dùng thông tin nhiều kênh trước khi chọn input 16 kênh. Giữ đủ 42 người. Không tự khẳng định các ngưỡng là tối ưu cho mọi dataset; báo cáo có nguồn và cách áp dụng cụ thể.

**Đối chiếu:** Mục 4. PDF VI trang 5–8; PDF EN trang 5–9.

## Slide dự phòng 25. Chia người và tạo 320 đặc trưng

**Tiêu đề tiếng Anh dự kiến:** Participant assignments and ML features

**Dùng khi được hỏi:** Ai ở test/validation? 320 feature từ đâu ra? Có gộp trial không?

### Nội dung cần có

| Set | Participants | Trials |
|---|---:|---:|
| Base train | 34 | 19,692 |
| DL fit, inside train | 30 | 17,383 |
| DL validation, inside train | 4 | 2,309 |
| Common test | 8 | 4,534 |

Không cộng cả bốn dòng thành tổng dataset: hai dòng DL fit/validation đã nằm trong dòng base train.

- Validation: sub-10, sub-20, sub-27, sub-28.
- Test: sub-02, sub-07, sub-08, sub-09, sub-15, sub-16, sub-18, sub-41.
- Một trial: mỗi kênh có 20 giá trị trung bình từ 20 cửa sổ 50 ms. Nối 16 kênh thành vector 320 giá trị.
- Thống kê chuẩn hóa chỉ tính từ tập fit tương ứng.

**Đối chiếu:** Mục 5, 6.1, 7.2. PDF VI trang 8–10; PDF EN trang 9–11.

## Slide dự phòng 26. Kiến trúc DL và learning curves

**Tiêu đề tiếng Anh dự kiến:** DL architectures and checkpoint selection

**Dùng khi được hỏi:** CNN học EEG thế nào? Vì sao chọn epoch trước 100? Model có lớn không?

### Nội dung cần có

| Network | Parameters | Completed epochs | Selected epoch | Best validation Macro-F1 |
|---|---:|---:|---:|---:|
| Compact EEG CNN | 1,162 | 100 | 83 | 0.8317 |
| EEG-Inception | 15,310 | 100 | 80 | 0.8648 |

- Compact CNN: temporal convolution, spatial processing across channels, pooling and a two-class classifier.
- EEG-Inception: parallel temporal scales with spatial processing.
- AdamW, learning rate 0.001, weight decay 0.01, batch 64, weighted cross-entropy.
- Use [Compact learning curve](../report/latex/figures/learning_compact_eeg_cnn.png) and [Inception learning curve](../report/latex/figures/learning_eeg_inception.png) as needed.

**Ý trả lời:** train đủ 100 epoch, chọn checkpoint bằng validation. Đồ thị hiện có là training loss và validation Macro-F1, không phải cặp training loss/validation loss để so trực tiếp. Chi tiết kernel và dropout tra mục 7.1 nếu có câu hỏi sâu.

**Đối chiếu:** Mục 7. PDF VI trang 9–10; PDF EN trang 10–12.

## Slide dự phòng 27. Confusion matrix và cách đọc metric

**Tiêu đề tiếng Anh dự kiến:** Prediction counts and evaluation metrics

**Dùng khi được hỏi:** Sai ở đâu? Vì sao baseline F1 không phải 50%? Vì sao LDA và SVM đổi thứ hạng giữa hai metric?

### Nội dung cần có

| Model | Standard correct | Standard predicted target | Target predicted standard | Target correct |
|---|---:|---:|---:|---:|
| Majority baseline | 3,896 | 0 | 638 | 0 |
| LDA | 3,258 | 638 | 176 | 462 |
| SVM | 3,690 | 206 | 294 | 344 |
| Compact CNN | 3,620 | 276 | 199 | 439 |
| EEG-Inception | 3,673 | 223 | 138 | 500 |

- Confusion matrix: rows = true class, columns = prediction, standard first.
- Macro-F1 = mean of the two class F1 scores.
- Balanced accuracy = mean of the two class recalls.
- Target recall = correctly detected targets / all true targets.

**Ý trả lời:** LDA nhận đúng nhiều target hơn SVM nhưng báo nhầm target ở standard nhiều hơn. Macro-F1 còn phụ thuộc precision, nên thứ hạng có thể khác balanced accuracy.

**Đối chiếu:** Mục 7.3 và 8. PDF VI trang 10–14; PDF EN trang 12–15.

## Slide dự phòng 28. Toàn bộ nhóm thời gian phản ứng

**Tiêu đề tiếng Anh dự kiến:** Response-time groups and interpretation

**Dùng khi được hỏi:** Có áp dụng tất cả mô hình không? Nhóm không phản hồi là gì? Có thể kết luận mạng học bấm nút chưa?

### Nội dung cần có

| Model | Fast, n=51 | Middle, n=163 | Slow, n=95 | No eligible response, n=15 |
|---|---:|---:|---:|---:|
| Majority baseline | 0% | 0% | 0% | 0% |
| LDA | 94.1% | 86.5% | 82.1% | 40.0% |
| SVM | 90.2% | 84.0% | 76.8% | 33.3% |
| Compact CNN | 96.1% | 83.4% | 74.7% | 26.7% |
| EEG-Inception | 96.1% | 88.3% | 85.3% | 20.0% |

- Eligible response: first S 1 at 100 ms to below 1,000 ms, before the next stimulus.
- Sub-27 contributes 42/51 fast targets.
- Sub-10 contributes 14/15 targets without an eligible response.
- Validation selected the DL checkpoints. This analysis is descriptive.

**Ý trả lời:** dữ liệu nhóm có thành phần người khác nhau; cần phân tích trong từng người để xem xu hướng có nhất quán không. Chưa khẳng định quan hệ nhân quả. Không tìm thấy phản hồi hợp lệ không đồng nghĩa chắc chắn không bấm nút ngoài khoảng ghép.

**Đối chiếu:** Mục 10. PDF VI trang 16–18; PDF EN trang 17–19.

## Slide dự phòng 29. Thành viên và đóng góp

**Tiêu đề tiếng Anh dự kiến:** Group contributions

| Member / Student ID | Contribution | Share |
|---|---|---:|
| Lê Minh Đức / 24022291 | Preprocessing and data quality | 20% |
| Nguyễn Đức Trung / 24022473 | ERP features and classical ML | 20% |
| Phạm Sỹ Toàn / 24022467 | CNN training and model comparison | 20% |
| Đỗ Hoàng Minh / 24022399 | Visualization and CNN explanations | 20% |
| Đào Văn Việt / 24022489 | Reproducibility, report and integration | 20% |

Total: 100%.

**Đối chiếu:** Mục 14. PDF VI trang 20; PDF EN trang 21.

## Slide dự phòng 30. Nguồn và cách tái lập

**Tiêu đề tiếng Anh dự kiến:** References and reproducibility

**Dùng khi được hỏi:** Nguồn phương pháp ở đâu? Có thể chạy lại kết quả bằng những file nào?

### Nội dung cần có

- Dataset paper: Dzianok et al., GigaScience (2022), DOI 10.1093/gigascience/giac015.
- OpenNeuro ds004621.
- MNE preprocessing/ICA, P300 channel-selection reference, ERP rejection reference.
- Braindecode EEGInceptionERP and the occlusion reference from Captum.
- Fixed participant split, preprocessing logs, configuration files, training scripts and metrics.
- Data download and training run on the server.

**Cách thể hiện:** chọn các nguồn chính cho trang tham khảo; giữ đầy đủ nguồn ở báo cáo và ghi chú của slide liên quan. Không nói nhóm phát minh thuật toán ICA hoặc EEG-Inception.

**Đối chiếu:** Tài liệu tham khảo, PDF VI trang 21; PDF EN trang 22. Các đường dẫn chạy và file tương ứng xem README và script trong repo.

---

## Những kiến thức cơ bản được bổ sung

1. EEG, kênh đo và Oddball: slide 3.
2. Mã sự kiện và cấu trúc một mẫu: tách rõ ở slide 4–5.
3. Tham chiếu, lọc, chỉnh nền và ICA khác nhau ra sao: slide 6–9.
4. Vì sao chia theo người và cần validation: slide 10.
5. 320 đặc trưng hình thành thế nào: slide 11.
6. Vai trò từng model ML và CNN học chuỗi số ra sao: slide 12–13.
7. Epoch huấn luyện, checkpoint và learning curves: slide 14.
8. Confusion matrix, precision/recall, Macro-F1, balanced accuracy: slide 15, trước khi đọc kết quả.
9. Tách phương pháp thời gian phản ứng khỏi kết quả: slide 19–20.

## Bảng kiểm bao phủ báo cáo

| Mục báo cáo | Slide chính | Dự phòng |
|---|---|---|
| 1. Tóm tắt | Ý chính ở 2, 16, 21 | Không cần đọc lại abstract |
| 2. Giới thiệu và mục tiêu | 2–3 | |
| 3. Dataset và thu thập | 4–5 | 23 |
| 4. Preprocessing | 6–9 | 24 |
| 5. Chia train/test | 10 | 25 |
| 6. ML và feature extraction | 11–12 | 25, 27 |
| 7. DL và metric | 13–15 | 26–27 |
| 8. So sánh ML/DL | 16 | 27 |
| 9. Visualization và giải thích | 17–18 | Hình gốc trong báo cáo |
| 10. Thời gian phản ứng | 19–20 | 28 |
| 11. Research questions | 21, đối chiếu 2 | Kết quả ở 16–20 |
| 12. Định hướng phát triển | 22 | |
| 13. Kết luận | 21 | |
| 14. Đóng góp | Tên nhóm ở 1 | 29 |
| Tài liệu tham khảo | Nguồn trên các slide liên quan | 30 |

## Lộ trình rút gọn nếu vẫn cần 10 phút

Không đọc cả bản này nhanh gấp đôi. Chọn và gộp thành 12 phần:

| Phần ngắn | Nội dung từ bản đầy đủ |
|---|---|
| 1. Tiêu đề | 1 |
| 2. Câu hỏi nghiên cứu | 2 |
| 3. Dataset và trial | 3–5, giữ các ý cần thiết |
| 4. Pipeline | 6–7 |
| 5. ICA và số mẫu | 8–9 |
| 6. Split và feature | 10–11 |
| 7. Models và train | 12–14 |
| 8. Kết quả | Ý metric cốt lõi ở 15 và kết quả 16 |
| 9. ERP/feature | 17 |
| 10. Occlusion | 18 |
| 11. Response time | 19–20 |
| 12. Kết luận và hướng tiếp | 21–22 |

Phần giải thích chi tiết và bảng phụ chuyển sang hỏi đáp. Lộ trình này chỉ dùng khi cần tuân thủ giới hạn thực tế.

## Cách chỉnh sửa tiếp

- Đối chiếu PDF và góp ý theo **số slide mới của bản 20 phút** này.
- Chốt nội dung đúng, dễ hiểu trước; chưa cần chốt thiết kế, font hoặc phân công người nói.
- Các bảng dài nhằm đủ thông tin để kiểm tra, không bắt buộc giữ hết chữ trên một trang trình chiếu.
- Khi dựng thật, có thể gộp/tách các slide dự phòng cho dễ đọc.
- Thời lượng cần đo lại khi tập, gồm cả chuyển người. Hỏi đáp tính riêng.
- Bước này chỉ cập nhật outline; không tạo hay chỉnh PowerPoint và không sửa số liệu báo cáo.
