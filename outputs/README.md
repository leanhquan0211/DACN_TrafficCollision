# Kết quả chạy

Chỉ nằm trên máy, không đưa lên Git. Mỗi lần train là một thư mục theo `name` trong config:

| Thư mục | Nội dung |
|---|---|
| `duo/` | **Mô hình được chọn.** Gộp `motion_s2` và `motion_mix`; điểm và quy tắc trên validation |
| `duo_test/` | Kết quả của `duo` trên các tập test, có và không có VLM |
| `motion_s2/` | YOLO11s, ảnh ba thời điểm, thêm ảnh âm |
| `motion_mix/` | Vòng 4, như `motion_s2`, trộn thêm ảnh mô phỏng |
| `motion_pre0/`, `motion_pre/` | Vòng 4, học ảnh mô phỏng trước rồi học ảnh thật |
| `motion_m2/` | Như trên nhưng dùng YOLO11m |
| `motion_960/` | Vòng 3, như `motion_s2` nhưng ảnh 960 |
| `motion_960_near/` | Vòng 3, như `motion_960`, thêm ảnh âm sắp va chạm |
| `motion_s2_so_tad/` | Điểm của `motion_s2` trên tập test SO-TAD, chỉ chấm một lần |
| `motion_s2_vlm/` | Điểm VLM trên validation, hai cách nhìn, dùng để chọn cách dùng VLM |
| `motion_s2_vlm_test/` | So có và không có VLM trên các tập test, quy tắc đã khóa |
| `duo_vlm_2/` | Điểm của 3 cách cắt x 3 câu hỏi VLM trên clip train và validation, dùng để chọn |
| `duo_vlm_2_test/` | **Luồng đầy đủ đang dùng** trên validation và các tập test |
| `demo_duo_vlm_2/` | Demo cả luồng đang dùng: video, clip ngắn, `events.jsonl` |
| `demo_duo/` | Ba demo với cách dùng VLM cũ |
| `demo/` | Ba demo cũ, dùng `motion_s2` |
| `motion/` | Vòng 1, ảnh ba thời điểm |
| `rgb/` | Vòng 1, ảnh màu thường, dùng làm đối chứng |
| `pipeline_diagram/` | Script dựng hai sơ đồ trong `docs/` |

Trong mỗi thư mục train:

```text
config.yaml       cấu hình đã dùng
weights/best.pt   mô hình tốt nhất
results.csv       số đo từng epoch
scores.json       điểm của YOLO tại từng mẫu, trên validation và test
report.json       quy tắc cảnh báo đã chọn và kết quả chấm
train.log         log train
```

Các thư mục khác (`audits/`, `baselines/`, `shared_evaluations/`, `system_evidence/`, `final_evaluation/`, `kaggle/`...) là kết quả của giai đoạn trước. Chúng không có trên Git, cần sao lưu trước khi xóa.
