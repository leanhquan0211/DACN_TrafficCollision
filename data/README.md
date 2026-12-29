# Dữ liệu

Ảnh và video không đưa lên Git. Git chỉ giữ danh sách clip `clips.csv` và nguồn tải `download_catalog.json`.

## Danh sách clip

`clips.csv` có 2.198 dòng, mỗi dòng một clip: `clip_id`, `dataset`, `split`, `impact_frame` (frame va chạm, để trống nếu là clip bình thường).

| Tập | Số clip | Nguồn | Dùng để |
|---|---:|---|---|
| `train` | 1.736 | ACCIDENT 1.650, TAD 86 | Fine-tune YOLO |
| `val` | 134 | ACCIDENT 124, TAD 10 | Chọn mô hình và quy tắc cảnh báo |
| `test_new226` | 226 | ACCIDENT 217, TAD 7, UA-DETRAC 2 | Chấm sau khi khóa quy tắc |
| `test_c` | 102 | UA-DETRAC 57, TAD 25, ACCIDENT 20 | Chấm sau khi khóa quy tắc (Cohort C) |

Các clip cắt từ cùng một video gốc chỉ nằm trong một tập. Khi train vòng 2, 29 clip train có nền gần trùng với clip chấm bị loại, còn 1.707 clip.

## Ảnh train

`src/prepare_data.py` tạo ảnh trên Kaggle, lấy 10 mẫu mỗi giây, cạnh dài 640:

- **Ảnh dương:** 5 ảnh trong 0,5 giây từ lúc va chạm. Hộp lấy từ nhãn ACCIDENT, nới rộng 1,6 lần.
- **Ảnh âm:** 6 ảnh trước va chạm ít nhất 0,5 giây, 5 ảnh sau va chạm ít nhất 1,5 giây, và tối đa 60 ảnh từ mỗi clip bình thường.

Đây là nhãn suy ra từ mốc va chạm, không phải nhãn vẽ tay từng ảnh.

## Trên máy

| Vị trí | Nội dung |
|---|---|
| `../data_raw/` | Dữ liệu gốc ACCIDENT, TAD, UA-DETRAC, CADP, STTAD, SO-TAD |
| `../data_samples/` | Video ngắn để thử |
| `processed/` | Bộ ảnh của giai đoạn trước, pipeline hiện tại không dùng |
