# Phát hiện va chạm giao thông bằng YOLO

Đồ án chuyên ngành. Fine-tune một mô hình YOLO11 để nhận ra vùng va chạm xe trong video CCTV cố định, rồi báo động khi vùng đó xuất hiện đủ nhiều lần liên tiếp.

```text
Huấn luyện   clip va chạm + clip bình thường → ảnh ghép ba thời điểm → fine-tune YOLO11 → best.pt
Sử dụng      video → ghép ba thời điểm → YOLO11 → vượt ngưỡng ở ít nhất 2/3 mẫu gần nhất → cảnh báo
```

Sơ đồ: [bản đơn giản](docs/SO_DO_PIPELINE_DON_GIAN.pdf), [bản chi tiết](docs/SO_DO_PIPELINE_YOLO.pdf).

## Ý tưởng chính

YOLO thường chỉ nhìn từng ảnh nên không thấy được chuyển động. Ở đây ba kênh màu của ảnh đầu vào được thay bằng ba ảnh xám tại `t`, `t - 0,2 giây` và `t - 0,4 giây`. Vật đứng yên có màu xám, vật đang chạy để lại viền màu. Kiến trúc YOLO giữ nguyên, không cần thêm mô hình thứ hai.

Ảnh dương lấy trong 0,5 giây kể từ lúc va chạm. Ảnh âm lấy từ trước và sau va chạm trong chính clip đó, cộng với clip bình thường.

## Kết quả

Mô hình được chọn là **`motion_s2`** (YOLO11s), vì có Strict F1 cao nhất trên validation. Tiêu chí này chốt trước khi train vòng 2. Ngưỡng và quy tắc k/n cũng chọn trên validation rồi khóa lại trước khi chấm test.

**Strict F1, thước đo chính (%).** Cảnh báo chỉ đúng khi nằm trong 0,5 giây kể từ lúc va chạm. Mọi cảnh báo khác đều là báo nhầm.

| Mô hình | Đầu vào | Validation, 134 clip | new226, 226 clip | Cohort C, 102 clip |
|---|---|---:|---:|---:|
| v126, bản phức tạp cũ | Nhiều mô hình ghép | – | 6,08 | 1,94 |
| `rgb` | Ảnh màu | 22,10 | 19,05 | 6,25 |
| `motion` | Ba thời điểm | 36,36 | **31,15** | 4,35 |
| **`motion_s2`** | Ba thời điểm, thêm ảnh âm | **38,97** | 28,31 | 7,69 |
| `motion_m2` | Như trên, YOLO11m | 32,69 | 20,67 | **11,94** |

**F1 theo cách chấm cũ (%).** Cách này bỏ qua phần lớn báo nhầm trên clip có va chạm, giữ lại chỉ để so với mốc 56,76% của giai đoạn trước. Mỗi mô hình dùng quy tắc chọn riêng cho thước đo này.

| Mô hình | new226 | Số cảnh báo mỗi phút |
|---|---:|---:|
| v126 | 56,76 | 47,7 |
| `motion_s2` | 56,35 | 12,4 |
| `motion` | 54,02 | 13,2 |
| `motion_m2` | 50,78 | 9,4 |
| `rgb` | 39,88 | 11,7 |

Cách đọc hai bảng:

- **Ghép ba thời điểm có ích.** `rgb` và `motion` cùng cấu hình, trừ tăng cường màu phải tắt ở `motion`. Trên new226, `motion` hơn 12,1 điểm Strict F1 (khoảng tin cậy 95%: 4,5 đến 19,5).
- **Mốc 56,76% cũ cao phần lớn nhờ cách chấm.** v126 đạt mức đó khi báo gần 48 lần mỗi phút. Chấm chặt thì còn 6,08%. Chọn lại quy tắc cho v126 theo thước đo chặt cũng không giúp nó vượt 6,46% trên new226.
- **Thêm ảnh âm giảm báo nhầm.** Trên Cohort C, số clip bình thường bị báo giảm từ 39 xuống 13 trên 76 clip. Đổi lại, trên new226 `motion_s2` tìm được ít va chạm hơn `motion`: 21,2% so với 26,3%.
- **`motion_s2` và `motion` chưa khác nhau rõ.** Trên new226 chênh lệch là -2,8 điểm, khoảng tin cậy 95% từ -9,1 đến +3,5.

Với quy tắc đã khóa (ngưỡng 0,45, 2/3 mẫu, nghỉ 30 giây), `motion_s2` trên new226 đạt Precision 42,6%, Recall 21,2%, trễ trung bình 0,21 giây ở các lần báo đúng.

## Giới hạn

- Mô hình vẫn bỏ sót khoảng bốn trên năm vụ va chạm ở thước đo chặt, chưa dùng được cho cảnh báo thực tế.
- Cohort C vẫn rất yếu: đúng 2/26 va chạm. Với 26 va chạm, thứ hạng giữa các mô hình ở tập này không đáng tin.
- new226 và Cohort C đã được mở nhiều lần từ giai đoạn trước. Việc thêm clip bình thường ở vòng 2 cũng một phần do kết quả Cohort C của vòng 1. Cần một tập test mới cho kết luận cuối.
- Nhãn ảnh suy ra từ mốc va chạm và hộp của bộ ACCIDENT, không phải vẽ tay từng ảnh.
- Clip bình thường còn ít: 79 clip train, 10 clip validation, 9 clip trong new226.
- Quy tắc được chọn nghỉ 30 giây sau mỗi lần báo, gần bằng độ dài một clip. Trên video dài, số báo nhầm có thể khác.
- Mỗi cấu hình chỉ train một lần với một seed.

## Cấu trúc

```text
data/clips.csv           danh sách 2.198 clip và cách chia tập
configs/*.yaml           cấu hình của từng lần train
src/prepare_data.py      1. biến clip thành ảnh
src/train.py             2. fine-tune YOLO
src/evaluate.py          3. chọn quy tắc trên validation rồi chấm test
src/predict_video.py     4. demo một video
src/common.py            ghép ảnh, quy tắc cảnh báo, cách chấm
kaggle/prepare/          chạy bước 1 trên Kaggle (CPU)
kaggle/train/            chạy bước 2 và 3 trên Kaggle (GPU T4 x2)
tests/                   kiểm phần logic, không cần GPU
docs/                    sơ đồ và báo cáo PDF
reference/               tài liệu tham khảo và thuật ngữ
outputs/                 kết quả, chỉ nằm trên máy
```

## Cách chạy

Cài đặt trên máy (Windows, Python 3.12) và chạy test:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests
```

**Demo một video ngắn.** Cần có thư mục `outputs/motion_s2` trên máy:

```powershell
.\.venv\Scripts\python.exe -X utf8 src/predict_video.py video.mp4 --run outputs/motion_s2
```

**Chuẩn bị dữ liệu, train và đánh giá** chỉ chạy trên Kaggle bản miễn phí. Script trên Kaggle tự lấy code từ nhánh `yolo-only`, nên phải push code trước:

```powershell
kaggle kernels push -p kaggle/prepare    # xong bước này mới chạy bước sau
kaggle kernels push -p kaggle/train
kaggle kernels output laqun0211/dacn-yolo-train -p <thư mục>
```

**Lần train mới:** sao chép một file trong `configs/`, đổi `name`, rồi sửa `CONFIGS` trong `kaggle/train/train.py`. Vòng 2 dùng khoảng 6,3 giờ GPU, phần lớn cho YOLO11m; riêng YOLO11s cần khoảng 2,3 giờ.

**Tính lại điểm** từ kết quả đã lưu, không cần GPU:

```powershell
.\.venv\Scripts\python.exe -X utf8 src/evaluate.py score --run outputs/motion_s2
```

## Phần đã lưu trữ

Toàn bộ code, tài liệu và nhật ký của giai đoạn trước (B1, B2, T0, B3, Fusion, E0–E5, dashboard, slide) nằm ở nhánh [`archive/full-research-2026-12-28`](https://github.com/leanhquan0211/DACN_TrafficCollision/tree/archive/full-research-2026-12-28). Xem một file cũ mà không cần đổi nhánh:

```powershell
git show archive/full-research-2026-12-28:WORKLOG.md
```

Nhật ký hiện tại: [WORKLOG.md](WORKLOG.md). Quy tắc làm việc: [AGENTS.md](AGENTS.md).
