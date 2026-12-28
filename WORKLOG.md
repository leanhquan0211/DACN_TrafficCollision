# Nhật ký đồ án

Nhánh `yolo-only`, giờ theo Asia/Bangkok. Nhật ký đầy đủ trước ngày 28/12/2026 nằm ở [nhánh archive](https://github.com/leanhquan0211/DACN_TrafficCollision/blob/archive/full-research-2026-12-28/WORKLOG.md).

## Trạng thái hiện tại

- **Hướng đi:** một mô hình YOLOv8s fine-tune, cộng quy tắc cảnh báo 3/5 frame. Dừng phát triển B2, T0, B3, Fusion và E0–E5.
- **Đã có:** code bốn bước, notebook Kaggle, bộ ảnh đã kiểm.
- **Chưa có:** kết quả train theo cấu trúc mới, ảnh âm khó, tập test video mới.

## Việc tiếp theo

1. Duyệt cấu hình rồi chạy lần A trên Kaggle.
2. Chọn và kiểm ảnh âm khó, tạo bộ dữ liệu cho lần B.
3. Chạy lần B với cùng cấu hình, so hai lần trên cùng validation.
4. Chuẩn bị tập test video mới, có video bình thường đủ dài.

## Quy ước còn hiệu lực

**Quy ước trình bày/slide người dùng chốt 24/12/2026:** Mốc báo cáo trước là bản 14 slide khi B0 V11 đã xong, B1 chẩn đoán và B2 chưa hoàn chỉnh; T0/B3 chưa triển khai. Giải thích B/T/E và train/validation/evaluation trước; mỗi phương pháp trình bày làm gì → dữ liệu/nhãn nào → làm bằng cách nào → kết quả thực và đơn vị/tập chấm → thay đổi so với bước trước, nêu rõ nối tiếp/song song/kết hợp hay cải tiến đã được chứng minh. Slide theo đúng luồng này, bổ sung biểu đồ số liệu có tên tập, metric, đơn vị, ngưỡng và nguồn; không so mAP ảnh/PR-AUC cửa sổ/Strict F1 sự kiện như cùng một số. Giải thích điểm cần rà nhãn thủ công, nguồn phù hợp/không phù hợp theo nhiệm vụ và lý do mở E4. Tạm tập trung new226 theo yêu cầu để giải thích; không đổi protocol hoặc tự chọn model theo test. Chỉ tạo/sửa slide khi người dùng yêu cầu.

## Nhật ký

- **2026-12-28T23:33:38+07:00** — Thu gọn dự án theo yêu cầu người dùng.
  - Lưu toàn bộ mã nguồn, tài liệu và nhật ký cũ lên nhánh archive, commit `2eae74ac`. Clone lại từ GitHub để đối chiếu: 806/806 file, cùng tree hash.
  - Tạo nhánh `yolo-only`: 787 file cũ rời khỏi thư mục làm việc, thay bằng code gọn trong `src/`. `main` giữ nguyên.
  - Đã kiểm: 16 unit test đạt; bộ ảnh trên máy (2.680) và bộ trên Kaggle (2.988) không có lỗi nhãn hay lộ dữ liệu; demo và chấm video chạy đúng với model giả. Chưa chạy notebook trên Kaggle, chưa train.
  - Phát hiện: tập train có 1.122 ảnh dương đều từ ACCIDENT, chỉ 19 ảnh âm cùng nguồn này. Đây là lý do ưu tiên ảnh âm cùng cảnh cho lần B.
  - Dữ liệu, trọng số và `outputs/` không nằm trên Git nên chưa xóa.
