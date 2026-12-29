# Nhật ký đồ án

Nhánh `yolo-only`, giờ theo Asia/Bangkok. Nhật ký đầy đủ trước ngày 28/12/2026 nằm ở [nhánh archive](https://github.com/leanhquan0211/DACN_TrafficCollision/blob/archive/full-research-2026-12-28/WORKLOG.md).

## Trạng thái hiện tại

- **Hướng đi:** một mô hình YOLO11 nhìn ba thời điểm (`t`, `t - 0,2 giây`, `t - 0,4 giây`) trong ba kênh màu, cộng quy tắc cảnh báo k/n. Dừng phát triển B2, T0, B3, Fusion và E0–E5.
- **Mô hình đang dùng:** `outputs/motion_s2`, ngưỡng 0,45, 2/3 mẫu, nghỉ 30 giây. Strict F1: validation 38,97%, new226 28,31%, Cohort C 7,69%.
- **So với v126:** Strict F1 trên new226 là 28,31% so với 6,08%. Theo cách chấm cũ thì gần ngang nhau, 56,35% so với 56,76%.
- **Bảng đầy đủ và giới hạn:** xem [README.md](README.md).

## Việc tiếp theo

1. Chuẩn bị tập test mới chưa từng mở, có video bình thường đủ dài.
2. Tăng Recall: 86/124 va chạm trên validation chưa được báo đúng lúc.
3. Thêm clip bình thường từ nhiều camera, vì Cohort C vẫn yếu.

## Quy ước còn hiệu lực

**Quy ước trình bày/slide người dùng chốt 24/12/2026:** Mốc báo cáo trước là bản 14 slide khi B0 V11 đã xong, B1 chẩn đoán và B2 chưa hoàn chỉnh; T0/B3 chưa triển khai. Giải thích B/T/E và train/validation/evaluation trước; mỗi phương pháp trình bày làm gì → dữ liệu/nhãn nào → làm bằng cách nào → kết quả thực và đơn vị/tập chấm → thay đổi so với bước trước, nêu rõ nối tiếp/song song/kết hợp hay cải tiến đã được chứng minh. Slide theo đúng luồng này, bổ sung biểu đồ số liệu có tên tập, metric, đơn vị, ngưỡng và nguồn; không so mAP ảnh/PR-AUC cửa sổ/Strict F1 sự kiện như cùng một số. Giải thích điểm cần rà nhãn thủ công, nguồn phù hợp/không phù hợp theo nhiệm vụ và lý do mở E4. Tạm tập trung new226 theo yêu cầu để giải thích; không đổi protocol hoặc tự chọn model theo test. Chỉ tạo/sửa slide khi người dùng yêu cầu.

## Nhật ký

- **2026-12-28T23:33:38+07:00** — Thu gọn dự án theo yêu cầu người dùng.
  - Lưu toàn bộ mã nguồn, tài liệu và nhật ký cũ lên nhánh archive, commit `2eae74ac`. Clone lại từ GitHub để đối chiếu: 806/806 file, cùng tree hash.
  - Tạo nhánh `yolo-only`: 787 file cũ rời khỏi thư mục làm việc, thay bằng code gọn trong `src/`. `main` giữ nguyên.
  - Đã kiểm: 16 unit test đạt; bộ ảnh trên máy (2.680) và bộ trên Kaggle (2.988) không có lỗi nhãn hay lộ dữ liệu; demo và chấm video chạy đúng với model giả. Chưa chạy notebook trên Kaggle, chưa train.
  - Phát hiện: tập train có 1.122 ảnh dương đều từ ACCIDENT, chỉ 19 ảnh âm cùng nguồn này. Đây là lý do ưu tiên ảnh âm cùng cảnh cho lần B.
  - Dữ liệu, trọng số và `outputs/` không nằm trên Git nên chưa xóa.
- **2026-12-29** — Chuyển sang YOLO11 với ảnh ghép ba thời điểm, train hai vòng trên Kaggle miễn phí (T4 x2). Ghi lúc 2026-12-29T12:30:00+07:00.
  - Bỏ kế hoạch lần A/B với YOLOv8s ở mục trên. Lý do: ảnh đơn không cho YOLO thấy chuyển động, và ảnh âm cùng cảnh đã có sẵn trong chính clip va chạm.
  - Căn cứ: ghép nhiều frame cho YOLO (arXiv 2506.20550), bộ dữ liệu ACCIDENT (arXiv 2604.09819), lời giải thắng cuộc thi ACCIDENT ở CVPR 2026 (arXiv 2605.29325). Số khung, khoảng cách 0,2 giây, cách lấy ảnh âm và quy tắc cảnh báo là lựa chọn của đồ án, không phải tái lập paper.
  - Thước đo chính là Strict F1. Cách chấm cũ bỏ qua phần lớn báo nhầm trên clip có va chạm: v126 đạt 56,76% khi báo 47,7 lần mỗi phút, chấm chặt còn 6,08%.
  - Vòng 1, 2,29 giờ GPU: Strict F1 validation/new226 là 22,10%/19,05% với `rgb` và 36,36%/31,15% với `motion`.
  - Vòng 2, 6,33 giờ GPU: thêm 69 clip TAD bình thường và lấy tới 60 ảnh âm mỗi clip bình thường. `motion_s2` đạt 38,97%/28,31%, `motion_m2` đạt 32,69%/20,67%.
  - Chọn `motion_s2` theo Strict F1 trên validation, tiêu chí chốt trước khi train vòng 2. Trên new226, `motion` cao hơn 2,8 điểm nhưng khoảng tin cậy 95% của chênh lệch chứa 0 (bootstrap theo video gốc, 5.000 lần). Không đổi lựa chọn theo test.
  - Mỗi lần train đủ 20 epoch, không dừng sớm. `motion_m2` lớn hơn nhưng không tốt hơn.
  - Đã kiểm: 16 unit test đạt; demo trên một clip validation báo tại 2,82 giây, khớp điểm chấm trên Kaggle.
  - Còn 21,38 giờ GPU miễn phí tới 02/01/2027.
