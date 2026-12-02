# Hướng dẫn đọc và sửa báo cáo LaTeX

Bộ nguồn này chuyển nội dung báo cáo hiện có sang LaTeX. Chưa làm slide ở bước này.

## Bắt đầu từ đâu?

1. Mở bản tiếng Việt `report_latex_vi.pdf` để hiểu nội dung.
2. Khi cần sửa một phần, tìm file trong `sections/vi/` theo bảng bên dưới.
3. Mở file cùng tên trong `sections/en/` để sửa bản tiếng Anh tương ứng.
4. Biên dịch lại và kiểm tra PDF. Bản nộp tiếng Anh bắt đầu từ `main.tex`.

Hai ngôn ngữ là hai bản đối chiếu, không tự dịch khi một bản thay đổi. Các PDF LaTeX có tên riêng, không ghi đè PDF cũ. Từ bước này, sửa trực tiếp các file `.tex`; các file Markdown ở thư mục cha là bản thảo trước khi chuyển định dạng và không tự đồng bộ.

## File nào làm gì?

| File/thư mục | Vai trò |
|---|---|
| `main.tex` | Ghép các phần của báo cáo tiếng Anh theo thứ tự. |
| `main_vi.tex` | Ghép các phần tương ứng của bản tiếng Việt để đọc hiểu. |
| `cover_en.tex`, `cover_vi.tex` | Trang bìa: lớp AIT3012, thành viên, MSV và ngày nộp. |
| `preamble.tex` | Thiết lập font, lề, bảng, hình và trích dẫn dùng chung. |
| `sections/en/` | Nội dung tiếng Anh, mỗi phần một file. |
| `sections/vi/` | Nội dung tiếng Việt tương ứng, tên file giống bản Anh. |
| `references.bib` | Danh mục nguồn để LaTeX tự đánh số tài liệu tham khảo. |
| `figures/` | Các hình dùng trong báo cáo, chung cho hai ngôn ngữ. |
| `support/data_acquisition.pdf` | Báo cáo thu thập dữ liệu được dẫn trong tài liệu tham khảo. |
| `build/` | File tạm của quá trình biên dịch; không cần sửa hoặc đưa lên Git. |

Các tên file cần thiết dùng tiếng Anh; phần hướng dẫn và ghi chú đầu mỗi file dùng tiếng Việt.

## Đọc từng phần theo thứ tự

| File trong `sections/vi/` | Nội dung cần hiểu | Câu hỏi bạn nên trả lời được |
|---|---|---|
| `abstract.tex` | Tóm tắt toàn bài. | Bài này làm gì và kết quả chính là gì? |
| `introduction.tex` | Bài toán single-trial và ba câu hỏi của đề. | Vì sao cần phân biệt standard với target? |
| `dataset.tex` | Dataset, file lấy về và mã sự kiện. | Dữ liệu nào là tín hiệu, dữ liệu nào là nhãn? |
| `preprocessing.tex` | Lọc, tham chiếu, ICA, chọn kênh, cắt epoch, chỉnh nền và loại mẫu. | Mỗi bước làm gì và vì sao cần? |
| `participant_split.tex` | Train/test theo người và validation bên trong train. | Vì sao không chia ngẫu nhiên theo từng mẫu? |
| `classical_ml.tex` | Trung bình cửa sổ 50 ms, baseline, LDA, SVM. | 16 kênh tạo ra 320 đặc trưng như thế nào? |
| `deep_learning.tex` | Đầu vào 16 × 129, hai mạng, train và chọn checkpoint. | ML và DL nhận biểu diễn khác nhau ra sao? |
| `model_comparison.tex` | Bảng kết quả và confusion matrix. | Mô hình nào tốt nhất và số lỗi cụ thể là gì? |
| `visualization.tex` | ERP tại Pz, đặc trưng ML, che từng khoảng thời gian. | Các hình minh họa điều gì và chưa cho biết điều gì? |
| `response_time.tex` | Target recall theo thời gian bấm nút trên validation. | Các nhóm nhanh/vừa/chậm khác nhau ra sao? |
| `xdawn.tex` | So sánh 8 và 16 thành phần trên hai CNN. | Khi nào nên giữ đầu vào từ điện cực? |
| `rt_training.tex` | Huấn luyện theo thời gian phản ứng, chọn ngưỡng, đường precision–recall và ma trận nhầm lẫn. | B+C thay đổi số target tìm được như thế nào? |
| `research_questions.tex` | Trả lời ba câu hỏi của đề. | Bằng chứng nào hỗ trợ từng câu trả lời? |
| `conclusion.tex` | Kết quả chính ngắn gọn. | Thông điệp cuối cùng của bài là gì? |
| `contributions.tex` | Năm thành viên, MSV và 20% đóng góp mỗi người. | Phần việc mỗi người là gì? |

## Một số từ cần hiểu

- **Standard / frequent:** kích thích thường gặp; đây là cùng một lớp.
- **Target:** kích thích mục tiêu; lớp còn lại của bài phân loại.
- **Trial / epoch:** một đoạn tín hiệu gắn với một lần xuất hiện kích thích.
- **Single-trial:** phân loại từng lượt riêng, không lấy trung bình nhiều lượt trước khi dự đoán.
- **Channel:** kênh đo tại một vị trí điện cực.
- **Baseline correction:** lấy tín hiệu trước kích thích làm mốc để chỉnh nền cho từng epoch. Khác với mô hình majority baseline.
- **ICA:** tách tín hiệu thành các thành phần để loại thành phần được xác định là nhiễu rồi dựng lại tín hiệu.
- **Feature:** giá trị mô tả đầu vào; ML dùng trung bình tín hiệu trong các cửa sổ 50 ms.
- **Validation:** tập dùng chọn cấu hình/checkpoint, nằm trong nhóm người train.
- **Test:** nhóm người tách riêng để đánh giá kết quả chính.
- **Target recall:** tỷ lệ target thật được dự đoán đúng là target.
- **Macro-F1:** trung bình F1 của hai lớp, mỗi lớp có trọng số bằng nhau.
- **Temporal occlusion:** che từng khoảng tín hiệu rồi đo xem kết quả thay đổi bao nhiêu; không cần train lại.

## Biên dịch trên Overleaf

1. Tải file ZIP bộ nguồn LaTeX lên một project Overleaf mới.
2. Trong cài đặt, chọn compiler **XeLaTeX**.
3. Chọn main document là `main.tex` để tạo bản tiếng Anh, hoặc `main_vi.tex` để tạo bản tiếng Việt.
4. Chọn Recompile, kiểm tra mục lục, hình, bảng và tài liệu tham khảo rồi tải PDF.

Nội dung dùng font Latin Modern có sẵn trong hệ TeX; không cần font riêng của Windows. Overleaf tự chạy BibTeX khi cần.

## Biên dịch trên máy/server đã có TeX

Chạy từ thư mục `docs/report/latex`.

Với Tectonic:

```bash
mkdir -p build
tectonic --outdir build main.tex
tectonic --outdir build main_vi.tex
```

Với latexmk và XeLaTeX:

```bash
latexmk -xelatex -interaction=nonstopmode -outdir=build main.tex
latexmk -xelatex -interaction=nonstopmode -outdir=build main_vi.tex
```

Đầu ra lần lượt là `build/main.pdf` và `build/main_vi.pdf`. Hai bản PDF đã kiểm tra được đặt ở thư mục nguồn với tên `report_latex_en.pdf` và `report_latex_vi.pdf`.

## Chỉnh sửa những gì thường gặp?

- Sửa câu chữ: mở file phần nội dung tương ứng, sửa đoạn văn bình thường.
- Sửa số liệu: kiểm tra file kết quả gốc trước, sửa cả bản Anh và Việt cùng một giá trị.
- Sửa tên/MSV: sửa trang bìa và `contributions.tex` của cả hai ngôn ngữ.
- Đổi hình: thay file trong `figures/` hoặc sửa đường dẫn trong lệnh `\includegraphics{...}`.
- Sửa chú thích hình: sửa nội dung trong `\captionof{figure}{...}`; số hình được LaTeX cập nhật tự động.
- Thêm nguồn: thêm mục vào `references.bib`, sau đó dùng `\citep{ten_nguon}` ở câu cần dẫn.
- Dấu `%` là bắt đầu ghi chú trong LaTeX. Nếu muốn in phần trăm, viết `\%`; dấu gạch dưới trong văn bản thường viết `\_`. Trong `\path{...}` giữ nguyên đường dẫn.

Trước khi nộp, mở PDF kiểm tra đúng tên, lớp, ngày nộp, đủ hình, trích dẫn không có dấu hỏi và tổng đóng góp bằng 100%.
