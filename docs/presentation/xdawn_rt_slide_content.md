# Nội dung trình bày hai thí nghiệm mở rộng

Bản đầy đủ gồm **13 slide**, dự kiến **6–7 phút** cho riêng hai phần này. Đây là nội dung để chọn và ghép vào bài nhóm. Slide 1–5 đặt sau kết quả hai CNN gốc. Slide 6 có thể thay slide phân tích target nhanh/chậm hiện tại để chuyển sang slide 7–13. Nếu cả bài giới hạn 10 phút, cuối tài liệu có gợi ý rút gọn.

Mỗi slide có nội dung tiếng Anh để chiếu, lời nói mẫu tiếng Anh và ghi chú tiếng Việt. Các điểm macro-F1 trong bảng và hình kết quả đều lấy trên test. Slide 6 dùng **recall trên validation** để giải thích vì sao nhóm thực hiện thí nghiệm tiếp theo.

## Slide 1 · Why try a spatial filter?

**Trên slide**

- One stimulus produces an EEG response across several electrodes.
- Could a weighted combination make the target response easier for a CNN to detect?

**Lời nói**

> When a target appears, several electrodes can pick up part of the response. Some record it more clearly than others. We wanted to know whether combining their signals before classification would help the network recognize a target in a new person.

**Giải thích khi nói.** Cùng một lần kích thích, 16 điện cực ghi đồng thời 16 đường tín hiệu. Đó là lý do nhóm thử một phép lọc theo *không gian*. Từ “không gian” ở đây chỉ các vị trí điện cực trên đầu.

## Slide 2 · Where does xDAWN enter the pipeline?

**Sơ đồ trên slide**

```text
One preprocessed trial · 16 electrodes × 129 time points
  ├─ Electrode signals ────────────────────→ CNN → standard / target
  └─ xDAWN → 8 or 16 component signals ───→ CNN → standard / target
```

**Lời nói**

> Both paths start with the same cleaned trial and the same time window. In the first path, the CNN receives the electrode signals directly. In the second, xDAWN transforms the trial before it reaches the CNN. We compared these paths for both networks.

**Cách chỉ hình.** Chỉ vào đầu chung rồi lần lượt đi theo hai nhánh. ICA đã xử lý nhiễu ở phần preprocessing. Bước xDAWN ở đây thay đổi cách biểu diễn đầu vào của mô hình sau khi trial đã được chuẩn bị.

## Slide 3 · How do electrodes become a component?

**Trên slide**

*Illustrative example at one time point*

| Electrode signal | Learned weight (example) | Contribution |
|---|---:|---:|
| Pz = 6 µV | 0.6 | 3.6 |
| Cz = 2 µV | 0.4 | 0.8 |

**One component value = 3.6 + 0.8 = 4.4.** Repeat at every time point to obtain one waveform.

**Lời nói**

> Imagine two electrodes at a single moment. We multiply each signal by its weight and add the results. That gives one number. Repeating the calculation over time gives one new waveform, or component. A different set of weights gives a different waveform.

**Giải thích khi nói.** Hai kênh và các hệ số trong bảng chỉ là ví dụ tính tay. Thực nghiệm dùng cả 16 kênh. Một bộ trọng số được áp dụng qua đủ 129 mốc nên vẫn giữ được trục thời gian của trial. [Phương pháp xDAWN của Rivet và cộng sự](https://doi.org/10.1109/TBME.2009.2012869)

## Slide 4 · How did we test xDAWN?

**Trên slide**

| Filters learned per stimulus class | Total component signals per trial |
|---|---:|
| 4 for standard + 4 for target | 8 × 129 time points |
| 8 for standard + 8 for target | 16 × 129 time points |

*30 people to fit filters and train the network → 4 for validation → 8 for testing.*

**Lời nói**

> We learned four or eight filters per class using the training participants. Each new trial passes through all the filters, so the network receives eight or sixteen signals. The filters stay fixed for new people. We tested both Compact EEG CNN and EEG-Inception.

**Điểm dễ bị hỏi.** Khi dự đoán, mô hình chưa biết trial thuộc lớp nào. Một trial chạy qua **toàn bộ** bộ lọc đã học. “Bốn bộ lọc cho target” mô tả cách học bộ lọc trong train.

## Slide 5 · Which input gave the best test score?

![Test macro-F1 with electrode signals and xDAWN components](figures/xdawn_test_macro_f1.png)

**Chữ dưới hình:** *Direct electrode input achieved the highest test macro-F1 for both networks.*

**Lời nói**

> Follow the squares for EEG-Inception. Its score was 84.40 percent with electrode signals and about 81 percent with xDAWN. The circles show the same pattern for Compact CNN. For these two networks and this participant split, we kept the direct electrode input.

**Cách chỉ hình.** Chọn một màu và đọc từ hàng đầu xuống hai hàng dưới. Mỗi điểm là macro-F1 trên cùng tám người test. Dòng điện cực dùng quy tắc dự đoán mặc định của thí nghiệm gốc. Các cấu hình xDAWN dùng ngưỡng chọn trên validation và cũng thấp hơn mạng gốc khi dùng ngưỡng mặc định. Bài học là phép kết hợp cố định bằng xDAWN chưa giúp hai mạng trong thí nghiệm này; bản thân CNN vẫn có thể học cách kết hợp các điện cực. [Đối chiếu với báo cáo](../report/latex/sections/en/xdawn.tex)

## Slide 6 · Why look at response time?

![Target recall by response-time group on validation](../report/latex/figures/target_recall_by_response_time.png)

**Chữ dưới hình:** *Original EEG-Inception on validation: 49/51 fast targets detected (96.1%) and 81/95 slow targets detected (85.3%).*

**Lời nói**

> We also looked at how quickly people pressed the button. On validation, EEG-Inception detected about 96 percent of fast targets and 85 percent of slow targets. This observation led to a second question. Could response time help us train a better classifier?

**Cách chỉ hình.** Chỉ vào EEG-Inception và hai nhóm nhanh, chậm. Tỷ lệ ở đây trả lời “trong số các target thật của nhóm này, mạng tìm ra bao nhiêu?”. Các nhóm có thành phần người khác nhau. Hình là động cơ thử nghiệm, chưa đủ để kết luận phản ứng chậm gây ra lỗi.

## Slide 7 · Where do B, C and A act?

**Sơ đồ trên slide**

```text
TRAIN · 30 people       EEG + response-time information
                        B changes the loss; C adds a training task.
VALIDATE · 4 people     A selects a decision threshold for each model.
TEST · 8 people         EEG → target score → fixed threshold → class
```

**Lời nói**

> We made changes at two stages. B and C use timing information while the network learns. A comes after training and sets the decision threshold. On test day, the system only needs the EEG for that trial.

**Giải thích khi nói.** Cách nhớ ba chữ cái: B đổi mức phạt, C đổi đầu ra khi học, A đổi quy tắc đưa ra quyết định. Có bốn mạng để so sánh: gốc, B, C, B+C. Mỗi mạng có ngưỡng riêng.

## Slide 8 · B gives slow targets more weight

**Trên slide**

- Slow target: response later than about **582 ms**, based on the fitting participants.
- Relative target weights before normalization: **other targets 1.00 · slow targets 1.25**.
- The main prediction is still **standard or target**.

**Lời nói**

> Suppose two target trials produce the same classification loss. Before normalization, the slow trial contributes one quarter more to the training loss. The network gets a stronger training signal from these trials. We then checked whether this change helped on new people.

**Giải thích khi nói.** Hệ số 1,25 chỉ nói về trọng số tương đối trong hàm lỗi. Nhóm chuẩn hóa trọng số trung bình của các target về 1 để chủ yếu điều chỉnh mức ưu tiên **giữa các target**. Mức tăng macro-F1 thực tế phải đọc ở slide kết quả.

## Slide 9 · C adds a response-time prediction task

**Sơ đồ trên slide**

```text
EEG trial → shared EEG-Inception features
              ├─ Main output: standard / target
              └─ Auxiliary output: fast / intermediate / slow
```

*Training loss = classification loss + 0.1 × auxiliary loss.*

**Lời nói**

> Both outputs use the same EEG features. The main output learns the stimulus class for every trial. During training, a second output learns the response-time group for targets with a valid button press. For our final prediction, we use the main output.

**Giải thích khi nói.** Một target thiếu lần bấm hợp lệ vẫn giúp huấn luyện nhiệm vụ chính. Câu hỏi của C là liệu việc tập thêm nhiệm vụ phụ có giúp mạng học tín hiệu có ích cho nhiệm vụ chính không. B+C áp dụng cả trọng số của slide 8 và đầu ra phụ ở slide này.

## Slide 10 · A turns a target score into a decision

**Trên slide**

*Example: the original network gives a trial a target score of 0.70.*

| Rule | Prediction for this example |
|---|---|
| Predict target if score > 0.50 | Target |
| Predict target if score > 0.766 | Standard |

*Select the threshold on validation. Freeze it before testing.*

**Lời nói**

> A network gives us a score. We still need a rule to turn it into a class. For example, a score of 0.70 passes the default threshold but falls below the selected threshold for the original model. We selected each threshold using validation macro-F1.

**Giải thích khi nói.** 0,70 là ví dụ minh họa. Ngưỡng thật của mạng gốc xấp xỉ 0,766 và của B+C xấp xỉ 0,762. Khi đổi ngưỡng, cùng trial vẫn có cùng điểm số từ mạng. Chỉ bước chuyển điểm thành nhãn thay đổi.

## Slide 11 · Which change improved test macro-F1?

**Bảng trên slide**

| EEG-Inception configuration | Default rule | Validation-selected threshold |
|---|---:|---:|
| Original | 84.40% | **84.55%** |
| B · Slow-target weighting | 84.01% | 84.42% |
| C · Auxiliary task | 84.41% | 84.76% |
| B+C | 82.90% | **84.84%** |

*Both score columns report test macro-F1. The same eight participants were used throughout.*

**Lời nói**

> Look down the last column. The combined model reached 84.84 percent, compared with 84.55 percent for the original model. That is a gain of 0.29 percentage points. Weighting alone scored slightly lower than the original, and the auxiliary task alone came close to the combined result.

**Cách chỉ bảng.** Đọc dọc cột cuối để so các mạng cùng được chọn ngưỡng theo một quy trình. Khi được hỏi riêng về tác động của ngưỡng, đọc ngang hàng B+C: cùng trọng số mạng, macro-F1 từ 82,90% lên 84,84%. Không dùng mức tăng ngang hàng để kết luận hiệu quả của kiến trúc.

## Slide 12 · What does a gain of 0.29 points look like?

![Paired test confusion matrices](../report/latex/figures/rt_test_confusion_pair.png)

**Chữ dưới hình:** *At the selected thresholds: 17 more targets detected overall, alongside 19 more false target alerts.*

**Lời nói**

> Look first at the bottom-right cells. The original model detected 438 of the 638 targets. The combined model detected 455. Now look at the top-right cells. False target alerts rose from 121 to 140. These counts show what changed for the actual test trials.

**Cách chỉ hình.** Bên trái là mạng gốc, bên phải là B+C. Chỉ hai ô dưới bên phải trước, rồi chuyển lên hai ô trên bên phải. 17 là mức tăng ròng trên **tất cả target**. Muốn nói riêng về slow target, cần đối chiếu thêm từng lượt theo nhóm phản ứng.

## Slide 13 · How similar are the precision–recall curves?

![Target precision–recall curves on test](../report/latex/figures/rt_test_precision_recall.png)

**Chữ dưới hình:** *Targets account for 14.1% of test trials. Average precision was 0.8121 for the original model and 0.8133 for B+C.*

**Lời nói**

> Recall asks how many real targets we find. Precision asks how many target alerts are correct. Each color represents one model across many thresholds. The curves are close. The diamonds show the two decisions we used for the confusion matrices on the previous slide.

**Cách chỉ hình.** Trục ngang càng sang phải thì tìm được càng nhiều target thật. Trục dọc càng cao thì các cảnh báo target càng chính xác. Trên cùng màu, chấm tròn là ngưỡng mặc định, hình thoi là ngưỡng chọn trên validation. AP tóm tắt đường cong qua nhiều ngưỡng. Macro-F1 ở slide 11 đánh giá một quy tắc quyết định cụ thể. [Đối chiếu với báo cáo](../report/latex/sections/en/rt_training.tex)

**Câu kết khi chuyển lại phần kết luận chung**

> Direct electrode signals gave both CNNs their best results in the xDAWN comparison. For EEG-Inception, response-time-guided training produced a small gain in test macro-F1 at the selected threshold.

## Nếu chỉ dành được khoảng 2–3 phút

Dùng **slide 2 → 5 → 6 → 7 → 11 → 12**. Ở slide 2, giải thích một câu rằng xDAWN cộng các kênh với trọng số đã học. Ở slide 7, nói mỗi phương án một câu. Kết thúc bằng hai cặp số 438 → 455 và 121 → 140. Các slide còn lại dùng khi có thêm thời gian hoặc khi giảng viên hỏi sâu.