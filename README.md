# Phân loại EEG theo từng lượt trong tác vụ Oddball

Dự án dùng EEG của bộ Nencki–Symfonia (OpenNeuro `ds004621`) để dự đoán một lượt thuộc **standard** hay **target**. Nhóm chỉ sử dụng tác vụ Oddball. Mỗi kích thích standard/target tạo một mẫu EEG có nhãn, còn distractor được bỏ qua khi tạo mẫu hai lớp.

Quy trình đã chạy dùng 42 người, ICA riêng từng người và 16 kênh đầu vào. Mẫu cuối có kích thước **16 kênh × 129 điểm thời gian**, lấy từ 0 đến 1.000 ms sau kích thích, sau khi chỉnh nền bằng khoảng trước kích thích. Bộ hiện tại có **24.226 mẫu**, chia **34 người train / 8 người test**.

ML dùng 320 đặc trưng trung bình theo cửa sổ 50 ms để chạy baseline, Shrinkage LDA và SVM RBF. DL dùng EEG trực tiếp cho Compact EEG CNN và EEG-Inception. Đánh giá gồm macro-F1 và confusion matrix; balanced accuracy được tính bổ sung trong báo cáo. DL dùng 4 người validation trong nhóm 34 người train, để chọn checkpoint từ 100 epochs.

## Các thư mục và file chính

```text
TTKHTKVUD_26-27/
├── README.md
├── requirements.txt
├── configs/
│   ├── experiment.yaml                  # Cấu hình toàn bộ kênh cho thử nghiệm
│   ├── experiment_16ch.yaml              # Cấu hình 16 kênh đang dùng
│   └── splits.json                      # Người train/test và đường dẫn mẫu trên server
├── scripts/
│   ├── GUIDE.md                         # Vai trò của từng script
│   ├── download_data.py
│   ├── build_data_report.py
│   ├── preprocess.py
│   ├── apply_saved_ica.py
│   ├── create_splits.py
│   ├── extract_features.py
│   ├── train_ml.py
│   ├── train_dl.py
│   ├── visualize.py
│   └── cleanup_intermediate.py
├── data/
│   ├── raw/ds004621/                     # EEG Oddball gốc, trên server
│   └── processed/
│       ├── ica_cleaned_all/              # EEG liên tục sau bước áp dụng ICA
│       └── channels16/
│           ├── after_ica/               # 42 file NPZ cuối để tạo đầu vào model
│           └── features50ms.npz         # 320 đặc trưng cho ML
├── results/
│   ├── channels16/preprocessing_reports/
│   │   └── after_ica/                   # Kiểm kê mẫu cuối, lỗi và trạng thái ICA
│   ├── preprocessing_evidence/          # Bằng chứng thử nghiệm ban đầu sub-01
│   ├── metrics/ml/                      # Kết quả baseline, LDA, SVM
│   ├── metrics/dl/                      # Kết quả DL và lịch sử epoch
│   ├── checkpoints/dl/                  # Trọng số, chuẩn hóa và thông tin chia người
│   └── figures/                         # Hình kết quả và số liệu visualization
└── docs/
    ├── report/
    │   ├── report.md                    # Bản thảo tiếng Anh
    │   ├── report_vi.md                 # Bản tiếng Việt để đối chiếu
    │   ├── report_complete.pdf          # PDF tiếng Anh
    │   ├── report_complete_vi.pdf       # PDF tiếng Việt
    │   ├── data_acquisition.pdf         # Kiểm kê tải dữ liệu, nguồn số liệu báo cáo
    │   └── figures/                     # Ảnh được chèn trong báo cáo
    └── presentation/                    # Vị trí lưu bài thuyết trình
```

`preprocessing_reports` là tên mới của `quality/preprocessing`. Nó chứa nhật ký chất lượng và mô hình ICA, còn tín hiệu để học nằm trong `data/processed/`. Các JSON lịch sử giữ đường dẫn cũ để bảo toàn bản ghi; code đọc báo cáo hỗ trợ ánh xạ sang tên mới. Khi pull trên server, Git chuyển các file được theo dõi sang đường dẫn mới. File chưa được Git theo dõi ở đường dẫn cũ có thể vẫn còn tại đó.

Vai trò từng script được tóm tắt trong [scripts/GUIDE.md](scripts/GUIDE.md). Thư mục `docs/report/figures/` giữ ảnh dùng trong báo cáo; `results/figures/` chứa đầu ra đầy đủ của script vẽ.

## Chuẩn bị trên server

Chạy từ thư mục gốc repo. Dữ liệu, trích đặc trưng và huấn luyện thực hiện trên server.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
```

Nếu venv đã có, chỉ cần kích hoạt. DL và bước occlusion mặc định dùng CUDA. Kiểm tra bằng:

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

## Thứ tự chạy từ đầu

Các bước dưới phục vụ tái lập quy trình. Nếu đã có bộ mẫu cuối và split hợp lệ, bắt đầu ở bước 6.

### 1. Tải riêng Oddball và tạo kiểm kê

```bash
python scripts/download_data.py --dry-run
python scripts/download_data.py --subjects sub-01
python scripts/download_data.py
python scripts/build_data_report.py --manifest data/raw/ds004621/download_manifest.json
```

Dry-run in danh sách và dung lượng. Manifest tải đầy đủ ghi nguồn, hash và số sự kiện theo người. PDF ở bước này là kiểm kê thu thập dữ liệu.

### 2. Fit ICA và tạo nhật ký ban đầu

```bash
python scripts/preprocess.py --config configs/experiment_16ch.yaml
```

Script lọc, tham chiếu, fit ICA trên các kênh khả dụng rồi tạo bản mẫu ban đầu. Khi chưa có quyết định loại thành phần, các thành phần được lưu để xem xét. Nhật ký và mô hình ở `results/channels16/preprocessing_reports/`.

### 3. Áp dụng ICA và lưu EEG liên tục

Quyết định thủ công của sub-01 đã lưu trong `results/channels16/preprocessing_reports/ica_review_sub01.json`. Để tái lập quyết định đã duyệt trong nhật ký, chạy trước:

```bash
python scripts/preprocess.py --config configs/experiment_16ch.yaml --subjects sub-01 --ica-review results/channels16/preprocessing_reports/ica_review_sub01.json
python scripts/apply_saved_ica.py --output-dir data/processed/ica_cleaned_all
```

Mỗi người có EEG FIF, hình trước/sau và nhật ký. Quy tắc tự động yêu cầu một ứng viên chung của Fp1/Fp2 có độ lớn tương quan từ 0,9 ở cả hai kênh. Phiên bản đã chốt loại thành phần ở 29 người và giữ EEG sau lọc ở 13 người còn lại. Đây là quyết định của phiên bản thí nghiệm hiện tại.

Script báo lỗi nếu EEG đầu ra đã tồn tại. Khi thử quy tắc mới, dùng `--output-dir` khác và truyền thư mục tương ứng cho bước tạo mẫu.

### 4. Tạo mẫu cuối từ EEG đã dựng lại

```bash
python scripts/preprocess.py --config configs/experiment_16ch.yaml --cleaned-dir data/processed/ica_cleaned_all
```

Đầu ra là `data/processed/channels16/after_ica/sub-XX.npz`. Mỗi file lưu `X`, `y`, tên kênh, thời gian và mã người. Báo cáo cuối nằm ở `results/channels16/preprocessing_reports/after_ica/`.

### 5. Cố định train/test theo người

```bash
python scripts/create_splits.py
```

Script kiểm tra mẫu và lưu `configs/splits.json`. File hiện tại đã chứa split cố định 34/8 người. Nó dùng đường dẫn tuyệt đối trên server; khi đổi nơi lưu dữ liệu, cần cập nhật kiểm kê. Việc thay file split làm thay hash liên kết với đặc trưng và checkpoint, nên cần giữ đúng phiên bản để tái lập kết quả cũ.

### 6. Trích đặc trưng và chạy ML

```bash
python scripts/extract_features.py
python scripts/train_ml.py
```

Script đọc đường dẫn EEG trong split, tạo đặc trưng 50 ms và train ba mô hình. Kết quả lưu vào `results/metrics/ml/`.

### 7. Chạy hai mạng DL

```bash
python scripts/train_dl.py --epochs 100 --patience 0
```

Hai mạng chạy lần lượt, nhận EEG trực tiếp. Mỗi mạng fit trên 30 người, dùng 4 người validation trong nhóm train, chọn checkpoint có macro-F1 validation cao nhất. Kết quả ở `results/metrics/dl/`, checkpoint ở `results/checkpoints/dl/`.

### 8. Vẽ và giải thích mô hình

```bash
python scripts/visualize.py
```

Script tạo confusion matrix, đường học, so sánh mô hình, ERP Pz, phân bố đặc trưng và occlusion theo khoảng 100 ms. Đầu ra PNG, PDF và JSON ở `results/figures/`.

### 9. Thử nghiệm B với trọng số thời gian phản hồi

Chạy trên server sau khi đã có checkpoint EEG-Inception và kết quả `analyze_responses.py`.

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python scripts/train_rt_weighted.py --epochs 100 --slow-multipliers 1 1.25
```

Script đọc EEG đã xử lý theo `configs/splits.json`, lấy đúng 30 người fit và 4 người validation từ checkpoint EEG-Inception. Hai lượt train mới dùng cùng seed, thứ tự batch, chuẩn hóa và cấu hình optimizer. Lượt hệ số 1 là đối chứng. Lượt hệ số 1,25 tăng trọng số tương đối cho target có RT lớn hơn phân vị 75 của target hợp lệ trong 30 người fit. Trọng số RT của toàn bộ target fit được chuẩn hóa về trung bình 1, gồm cả target thiếu RT. Nhãn phân loại vẫn là standard/target. Ngưỡng dự đoán giữ ở argmax và checkpoint được chọn bằng macro-F1 validation.

Kết quả lưu tại `results/analysis/rt_weighting/eeg_inception/`. `summary.json` chứa ma trận nhầm lẫn, macro-F1, chênh lệch so đối chứng và recall theo RT cho từng người. `predictions.csv` lưu dự đoán từng lượt. Mỗi thư mục `slow_1/` và `slow_1.25/` chứa `history.json` và `validation.json`. Checkpoint mới lưu tại `results/checkpoints/rt_weighting/eeg_inception/`.

Đây là thí nghiệm thăm dò trên bốn người validation đã dùng trước đó. Cần kiểm tra mức tăng qua các lượt chia theo người và seed trước khi chốt đánh giá test. Bước B chỉ dùng dữ liệu của 34 người train.

### 10. Thử nghiệm C với nhiệm vụ phụ dự đoán nhóm RT

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python scripts/train_rt_multitask.py --epochs 100 --rt-lambdas 0 0.1
```

Script chạy tuần tự hai lượt EEG-Inception mới từ đầu, cùng seed 42, 30 người fit, 4 người validation và cấu hình optimizer từ checkpoint gốc. Nhánh chính phân loại standard/target. Một lớp Linear nhận đặc trưng chung trước lớp phân loại cuối và dự đoán ba nhóm RT nhanh, trung bình, chậm. Ngưỡng RT lấy từ phân vị 25/75 của target hợp lệ trong 30 người fit. Standard và target thiếu RT chỉ tham gia loss chính. Loss phụ là cross-entropy trung bình trên target có RT hợp lệ trong từng batch, trả về 0 khi batch thiếu target hợp lệ.

Lượt lambda 0 làm đối chứng. Lượt lambda 0,1 dùng `loss chính + 0,1 × loss RT`. Mỗi lượt chạy đủ 100 epoch, chọn checkpoint bằng macro-F1 standard/target trên toàn validation. Trọng số lớp chính theo cấu hình gốc. B và C có kết quả riêng; thí nghiệm kết hợp được trình bày ở bước 12.

Kết quả C nằm tại `results/analysis/rt_multitask/eeg_inception/`. `summary.json` chứa macro-F1, confusion matrix, recall theo RT và kết quả từng người. `predictions.csv` có thêm điểm target và dự đoán nhóm RT. Hai thư mục `lambda_0/`, `lambda_0.1/` lưu `history.json`, `validation.json`, gồm cả loss chính/phụ và chỉ số nhiệm vụ RT. Checkpoint lưu tại `results/checkpoints/rt_multitask/eeg_inception/`. Để đọc checkpoint C, tạo `RTMultiTask(make_model("eeg_inception", 16, 129))` rồi nạp `state_dict`. RT chỉ được dùng làm nhãn phụ khi huấn luyện; dự đoán standard/target nhận đầu vào EEG.

Đây là thí nghiệm validation trên cùng nhóm người đã dùng trước đó. Khi đọc kết quả, so với lượt lambda 0 trước, đồng thời xem chênh lệch giữa đối chứng này và checkpoint gốc. Mức tăng cần được kiểm tra thêm qua các lượt chia theo người và seed trước khi đánh giá test.

### 11. Chọn ngưỡng dự đoán trên validation, bước A

Sau khi B và C đã chạy xong trên server, dùng các checkpoint đã chọn để tìm ngưỡng.

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python scripts/tune_thresholds.py
```

Mặc định script so ba checkpoint độc lập, gồm mô hình gốc, B hệ số 1,25 và C lambda 0,1. Nó xác nhận cùng split, chuẩn hóa và tái lập macro-F1 validation trong từng checkpoint. Mỗi mô hình được chạy suy luận trên bốn người validation, sau đó xét các cách phân loại khác nhau do ngưỡng điểm target tạo ra. Quy tắc là target khi điểm softmax target lớn hơn ngưỡng, ngược lại là standard. Nếu nhiều ngưỡng cùng macro-F1 cao nhất, chọn ngưỡng gần 0,5 nhất rồi ngưỡng nhỏ hơn. Ngưỡng 0,5 cũng nằm trong tập ứng viên. Khi nhiều mô hình cùng điểm cao nhất, ưu tiên thứ tự checkpoint truyền vào.

Kết quả lưu tại `results/analysis/threshold_tuning/`. `summary.json` chứa macro-F1 và confusion matrix trước/sau, recall từng nhóm RT và kết quả từng người. `selected_config.json` ghi checkpoint, hash và ngưỡng của mô hình có macro-F1 validation cao nhất. `threshold_curves.csv` lưu toàn bộ ngưỡng đã xét; `predictions.csv` lưu điểm target và dự đoán từng lượt. Chuẩn hóa khi dự đoán lấy từ checkpoint được chọn.

Để chọn checkpoint khác, truyền `--checkpoints original=results/checkpoints/dl/eeg_inception.pt B=results/checkpoints/rt_weighting/eeg_inception/slow_1.25.pt C=results/checkpoints/rt_multitask/eeg_inception/lambda_0.1.pt`. Bước này chọn ngưỡng cho từng checkpoint cố định, dùng cùng bốn người validation. Điểm sau tối ưu ngưỡng và chọn mô hình có thể tăng do lựa chọn trên validation đã dùng trước đó; cần xác nhận qua các lượt chia theo người và seed trước khi chốt đánh giá test. B và C tiếp tục là các phương án độc lập trong phép so sánh này.

### 12. Thử nghiệm kết hợp B+C rồi chọn ngưỡng A

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python scripts/train_rt_multitask.py \
  --epochs 100 --slow-multiplier 1.25 --rt-lambdas 0 0.1
```

Script chạy hai lượt 100 epoch với cùng hệ số B là 1,25. Lượt lambda 0 làm đối chứng B trong kiến trúc có nhánh RT. Lượt lambda 0,1 kết hợp B+C, gồm loss chính có trọng số target chậm và loss phụ dự đoán nhóm RT. Các tham số còn lại lấy từ checkpoint gốc, gồm seed 42, AdamW, learning rate 0,001, weight decay 0,01 và batch size 64. Cả hai lượt dùng cùng 30 người fit và 4 người validation. Target thiếu RT vẫn được giữ trong loss chính. Trọng số RT trên toàn bộ target fit có trung bình 1.

Khi hệ số B lớn hơn 1, thư mục mặc định chuyển sang `results/analysis/rt_combined/eeg_inception/` và `results/checkpoints/rt_combined/eeg_inception/`. Kết quả `lambda_0/` và `lambda_0.1/` chứa lịch sử và thống kê từng lượt. Checkpoint kết hợp là `results/checkpoints/rt_combined/eeg_inception/lambda_0.1.pt`. Nhóm kiểm tra lượt đối chứng so với B trước khi diễn giải chênh lệch của B+C.

Sau khi hoàn tất, chọn ngưỡng cho cả bốn phương án.

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python scripts/tune_thresholds.py --include-combined \
  --output-dir results/analysis/threshold_tuning_combined
```

Đầu ra chứa cùng thống kê bước A cho mô hình gốc, B, C và B+C. `results/analysis/threshold_tuning_combined/selected_config.json` ghi cấu hình thắng trên validation. Đây là kết quả lựa chọn trên validation đã dùng trước đó; nhóm cần kiểm tra độ ổn định qua các lượt chia theo người hoặc seed trước khi đánh giá test.

### 13. Đánh giá cấu hình đã chọn trên test

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python scripts/evaluate_selected_test.py
```

Script đọc `results/analysis/threshold_tuning_combined/selected_config.json`, xác nhận hash checkpoint, hash split và danh sách người, rồi chạy suy luận trên tám người test. Chuẩn hóa lấy từ checkpoint. Ngưỡng được áp dụng đúng quy tắc điểm target lớn hơn ngưỡng đã chốt. Kết quả chính là macro-F1 và confusion matrix tại ngưỡng đó; kết quả argmax của cùng checkpoint được lưu thêm để đối chiếu.

Đầu ra nằm tại `results/metrics/selected_test/`, gồm `summary.json`, `predictions.csv` và bản sao `selected_config.json`. Summary có kết quả từng người và cấu hình đã dùng. Đây là lượt đánh giá cấu hình đã chọn từ validation. Việc lựa chọn mô hình trong bước 11–12 dựa trên validation, còn lượt này cung cấp kết quả test để báo cáo.

Để so riêng B và C, chạy từng checkpoint với ngưỡng đã chốt trong `threshold_tuning_combined/summary.json`.

```bash
python scripts/evaluate_selected_test.py --method B
python scripts/evaluate_selected_test.py --method C
```

Báo cáo macro-F1 gộp trên cùng tám người test từ trường `macro_f1` trong `results/metrics/selected_test/B/summary.json` và `results/metrics/selected_test/C/summary.json`. Validation dùng để chọn cấu hình, epoch và ngưỡng trước bước đánh giá này.

### 14. Thử nghiệm xDAWN + EEG-Inception

Chạy trên server trong venv đã cài requirements. Script đọc EEG đã preprocessing qua `configs/splits.json` và dùng danh sách 30 người fit, 4 người validation từ checkpoint EEG-Inception gốc.

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python scripts/train_xdawn.py --stage train --components 2 4 --epochs 100
```

Hai cấu hình dùng 2 và 4 thành phần xDAWN cho mỗi lớp, cho đầu vào CNN lần lượt 4 và 8 chuỗi tín hiệu. MNE xDAWN fit trên 30 người, dùng covariance OAS, tắt overlap correction cho các epoch đã cắt. Mỗi lượt CNN train 100 epoch với AdamW, LR 0,001, weight decay 0,01, batch 64, seed 42. Chuẩn hóa thành phần lấy từ fit. Nhóm chọn checkpoint theo macro-F1 validation tại argmax, sau đó chọn số thành phần và ngưỡng bằng validation. Đây là thí nghiệm xDAWN kết hợp nhiệm vụ phân loại standard/target.

`results/analysis/xdawn/` lưu protocol, lịch sử, điểm validation và `selected_config.json`. `results/checkpoints/xdawn/` lưu ma trận bộ lọc xDAWN, thứ tự lớp, chuẩn hóa và trọng số CNN trong cùng checkpoint. File kế hoạch và nguồn paper ở [xdawn_plan_vi.md](docs/xdawn_plan_vi.md).

Sau khi bước train hoàn tất, chạy test với cấu hình đã chọn.

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python scripts/train_xdawn.py --stage test
```

Script in test macro-F1, lưu confusion matrix, kết quả từng người và dự đoán tại `results/metrics/xdawn/`. Điểm kết quả chính đọc từ trường `macro_f1` trong `summary.json`. Khi báo cáo cải thiện, đối chiếu các phương án có cùng quy trình chọn ngưỡng bằng validation.

### 15. xDAWN với Compact EEG CNN, tổng 8 và 16 thành phần

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python scripts/train_xdawn.py --model compact_eeg_cnn --stage train --components 4 8 --epochs 100
python scripts/train_xdawn.py --model compact_eeg_cnn --stage test --test-components 4
python scripts/train_xdawn.py --model compact_eeg_cnn --stage test --test-components 8
```

K là số thành phần mỗi lớp, nên hai cấu hình có lần lượt tổng 8 và 16 thành phần từ 16 điện cực EEG. Mỗi lượt train 100 epoch, chọn epoch và ngưỡng bằng validation. Hai lệnh test dùng checkpoint tương ứng và ngưỡng đã chọn. Kết quả test lưu tại `results/metrics/xdawn_cnn/k_4/summary.json` và `results/metrics/xdawn_cnn/k_8/summary.json`. Các bộ lọc và checkpoint CNN nằm tại `results/checkpoints/xdawn_cnn/`, lịch sử và cấu hình nằm tại `results/analysis/xdawn_cnn/`. Báo cáo so sánh dùng macro-F1 trên cùng tám người test.

## Kết quả của phiên bản đã chạy

| Mô hình | Macro-F1 test |
|---|---:|
| Baseline | 0,4622 |
| Shrinkage LDA | 0,7103 |
| SVM RBF | 0,7578 |
| Compact EEG CNN | 0,7937 |
| EEG-Inception | 0,8440 |

Tập test chung gồm 4.534 mẫu của 8 người. Các giới hạn, sự khác nhau về validation giữa ML/DL và cách diễn giải occlusion được trình bày trong [báo cáo](docs/report/report.md).

## Lưu trữ và dọn dữ liệu

Giữ code, config, split, kết quả nhỏ và bằng chứng báo cáo trong Git. `.gitignore` bỏ qua EEG gốc, dữ liệu đã xử lý, venv và checkpoint lớn.

`cleanup_intermediate.py` kiểm tra bộ mẫu cuối và liệt kê file trung gian có thể dọn. `--apply` thực hiện xóa theo danh sách đã kiểm tra. Xem [hướng dẫn từng script](scripts/GUIDE.md) trước khi dùng.

Các PDF tổng hiện được biên soạn từ bản thảo và kiểm tra bố cục riêng. `build_data_report.py` chỉ tạo PDF kiểm kê tải dữ liệu.


## Phân tích bổ sung về thời gian phản ứng

Để khảo sát vì sao EEG-Inception nhạy với khoảng 700–800 ms, trước hết kiểm kê độ trễ từ target đến sự kiện bấm nút S1 trên nhóm train.

```bash
python scripts/analyze_responses.py
```

Kết quả ở results/analysis/response_timing/ gồm summary.json, trials.csv và target_response_times.png. Script đọc bảng sự kiện gốc, chưa giới hạn vào những epoch đã giữ. Quy tắc ghép lấy S1 đầu tiên từ 100 ms đến trước 1.000 ms và trước kích thích kế tiếp. Đây là phép kiểm kê theo thời gian; cần kiểm tra tính phù hợp của quy tắc trước khi liên hệ với dự đoán mô hình.


Sau khi kiểm tra kiểm kê thời gian phản ứng, so sánh mô hình trên các lượt validation đã giữ bằng lệnh sau.

```bash
python scripts/analyze_model_responses.py
```

Đầu ra ở results/analysis/response_models/ gồm summary.json, predictions.csv và hình target_recall_by_response_time.png/PDF. Script dùng mốc mẫu sự kiện gốc để ghép đúng epoch. Ngưỡng nhóm nhanh/giữa/chậm lấy từ phân vị 25/75 của target có phản ứng trong 30 người fit. Bốn người validation được lấy từ checkpoint DL. LDA, SVM và baseline được fit lại trên cùng 30 người cho phân tích này; DL dùng lại checkpoint. Chỉ số theo nhóm target là recall, do mỗi nhóm chỉ gồm target. Phân tích có tính mô tả vì validation đã được dùng để chọn checkpoint và thành phần người trong các nhóm có thể khác nhau.
