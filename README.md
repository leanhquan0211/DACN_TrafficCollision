# Phát hiện va chạm giao thông bằng YOLO

Đồ án chuyên ngành. Fine-tune một mô hình YOLOv8s để nhận ra vùng va chạm xe trong video CCTV cố định, rồi báo động khi vùng đó xuất hiện đủ nhiều frame.

```text
Huấn luyện   ảnh va chạm + ảnh bình thường → fine-tune YOLO → best.pt
Sử dụng      video → YOLO từng frame → có hộp "accident" ở ít nhất 3/5 frame gần nhất → cảnh báo
```

## Câu hỏi của đồ án

**Thêm ảnh âm khó cùng cảnh có giúp YOLO giảm báo nhầm không?** Train hai lần với cùng cấu hình, chỉ khác dữ liệu:

| Lần | Dữ liệu | Trạng thái |
|---|---|---|
| A | Bộ ảnh hiện có | Sẵn sàng, chưa train |
| B | Bộ A + ảnh âm khó | Chưa có ảnh âm khó |

Lý do chọn câu hỏi này: trong tập train, toàn bộ 1.122 ảnh va chạm đến từ ACCIDENT, nhưng chỉ 19 ảnh bình thường cũng đến từ ACCIDENT. Phần còn lại lấy từ TAD và UA-DETRAC. Mô hình có thể đang phân biệt nguồn ảnh thay vì phân biệt có va chạm hay không.

Ảnh âm khó cần thêm là frame trước va chạm ít nhất 1 giây trong chính video đó, cảnh kẹt xe, xe che nhau và xe đỗ sát nhau.

## Cấu trúc

```text
configs/baseline.yaml     cấu hình của một lần train
src/check_data.py         1. kiểm bộ ảnh
src/train.py              2. fine-tune YOLO
src/evaluate.py           3. đánh giá trên ảnh và video
src/predict_video.py      4. demo một video
src/common.py             quy tắc cảnh báo và cách chấm điểm
kaggle/train_yolo.ipynb   chạy bước 1 đến 3 trên Kaggle
tests/                    kiểm phần logic, không cần GPU
docs/                     báo cáo PDF
reference/                tài liệu tham khảo và thuật ngữ
data/  data_raw/  data_samples/  outputs/   dữ liệu và kết quả, chỉ nằm trên máy
```

## Cách chạy

Cài đặt trên máy (Windows, Python 3.12):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Kiểm dữ liệu và chạy test** trên máy:

```powershell
.\.venv\Scripts\python.exe -X utf8 src/check_data.py
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests
```

**Train và đánh giá** chỉ chạy trên Kaggle bản miễn phí. Mở `kaggle/train_yolo.ipynb`, bật GPU T4 và Internet, gắn dataset `dacn-b0-full-trainval-v1`, chọn Save & Run All. Notebook tự lấy code từ nhánh `yolo-only`.

**Demo một video ngắn:**

```powershell
.\.venv\Scripts\python.exe -X utf8 src/predict_video.py video.mp4 --weights outputs/training/b0_s960_v1/weights/best.pt
```

**Lần train mới:** sao chép `configs/baseline.yaml`, đổi `name` và `data`. Chương trình từ chối ghi đè kết quả cũ.

## Đánh giá

- **Trên ảnh:** mAP50, Precision, Recall, và số ảnh bình thường bị báo nhầm theo từng nguồn.
- **Trên video:** Precision, Recall, F1, số báo nhầm mỗi giờ và độ trễ. Cảnh báo chỉ đúng khi nằm trong 0,5 giây kể từ lúc va chạm; bật trước va chạm tính là báo nhầm.

Chọn `conf`, `k`, `n` trên tập validation rồi mới chấm tập test. Các tập video của giai đoạn trước đã dùng nhiều lần nên chỉ để tham khảo, cần tập test mới cho kết luận cuối.

## Mốc so sánh từ giai đoạn trước

| Mô hình | Số đo | Kết quả |
|---|---|---|
| YOLOv8s, bốn lần train trên Kaggle (Version 9–12) | mAP50 trên 307 ảnh validation | 67,85–70,64% |
| YOLO cũ, từng frame | F1 sự kiện trên 226 video | 1,63% |
| YOLO cũ + quy tắc 3/5 frame | F1 sự kiện trên 226 video | 13,23% |
| Bản phức tạp nhất (v126) | F1 sự kiện trên 226 video | 56,76% |

Bản đơn giản chưa có kết quả mới. YOLO chỉ nhìn từng ảnh nên có thể không đạt điểm của bản phức tạp.

## Phần đã lưu trữ

Toàn bộ code, tài liệu và nhật ký của giai đoạn trước (B1, B2, T0, B3, Fusion, E0–E5, dashboard, slide) nằm ở nhánh [`archive/full-research-2026-12-28`](https://github.com/leanhquan0211/DACN_TrafficCollision/tree/archive/full-research-2026-12-28). Xem một file cũ mà không cần đổi nhánh:

```powershell
git show archive/full-research-2026-12-28:WORKLOG.md
```

Nhật ký hiện tại: [WORKLOG.md](WORKLOG.md). Quy tắc làm việc: [AGENTS.md](AGENTS.md).
