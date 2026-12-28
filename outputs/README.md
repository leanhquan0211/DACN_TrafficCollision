# Kết quả chạy

Chỉ nằm trên máy, không đưa lên Git. Mỗi lần train mới là một thư mục theo `name` trong config:

```text
outputs/a_baseline/
  config.yaml          cấu hình đã dùng
  weights/best.pt      mô hình tốt nhất
  results.csv          số đo từng epoch
  images_val.json      đánh giá trên ảnh
  videos_*.json        đánh giá trên video
```

Mô hình YOLO cũ dùng để so sánh: `training/b0_s960_v1/weights/best.pt`.

Các thư mục khác (`audits/`, `baselines/`, `shared_evaluations/`, `system_evidence/`, `final_evaluation/`, `kaggle/`...) là kết quả của giai đoạn trước. Chúng không có trên Git, cần sao lưu trước khi xóa.
