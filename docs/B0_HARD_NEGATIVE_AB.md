# Fine-tune B0 với hard negatives có đối chứng

**Đã tạo release A/B v001 và kiểm VRAM. Lượt train đang chờ validation video.** Hai arm có cùng số ảnh và nguồn bổ sung. Mỗi cặp thay đổi đúng loại ảnh âm, để tách tác dụng của hard-negative mining khỏi tác dụng tăng dữ liệu.

## Dữ liệu đã tạo

| Thành phần | Dương | Âm | Phạm vi |
| --- | ---: | ---: | --- |
| Train gốc | 1.122 | 719 | Release của checkpoint B0 vận hành, dùng chung cho A và B. |
| Arm A bổ sung | 0 | 10 | Âm thường đã rà, không có bbox vượt ngưỡng trong cache B0 gốc. |
| Arm B bổ sung | 0 | 10 | Hard negatives đã rà, có bbox sai trong cache B0 gốc. |
| Validation ảnh gốc | 91 | 126 | Dùng cùng ảnh để đối chiếu metric hộp. |

Đã trích **20 PNG sạch** và 20 file nhãn YOLO âm, chia thành **10 cặp từ 6 clip TAD development đã thuộc nhóm train**. Có 5 hard negatives mới được xác minh bằng ảnh tại mốc và hai ảnh lân cận. Bốn mẫu mới vào Arm B, một mẫu chưa có ảnh đối chứng cùng clip và còn ở shortlist. Sáu frame B còn lại được tái dùng từ review v010. Nguồn nhiễu gồm xe sát mép, đèn đêm, đường ướt và xe tải đi sát hoặc đi bình thường. Lượt này giữ ngoài release các ảnh xa khó quan sát, cảnh che khuất hoặc clip đã dành riêng cho validation. 

Mỗi clip có tối đa 2 ảnh bổ sung mỗi arm, cách nhau ít nhất 2 giây trong shortlist. So trùng theo nguồn/frame và pixel với 1.030 ảnh TAD train/val local. Các ảnh bổ sung đều có SHA pixel và SHA ảnh/nhãn. Phân nhóm camera còn tạm theo bằng chứng ảnh và lịch sử nguồn. Các nhóm bổ sung vẫn thuộc train khi dựng validation video. Release tham chiếu 2.058 ảnh train/val gốc tại chỗ; không sao chép dataset gốc. [Release v001](../data/processed/b0_hardneg_ab_v001/release.json) · [CSV bổ sung](../data/processed/b0_hardneg_ab_v001/supplements.csv) · [Phiếu rà ảnh](../data/reviews/b0_hardneg_ab_visual_v1.json) · [Ảnh rà cùng bbox B0 hiện tại](../outputs/data_audits/v011_b0_hardneg_ab/ab_review_01.jpg)

## Validation video còn thiếu

| Chốt pilot đã khóa | Đủ điều kiện hiện tại | Còn thiếu |
| --- | ---: | ---: |
| 20 sự kiện dương với bbox tại impact | 0 | 20 |
| 5 nhóm camera dương | 0 | 5 |
| 5 nhóm camera âm | 0 | 5 |
| 1.800 giây âm đã rà toàn khoảng | 0 | 1.800 giây |

Có **91 video dương nguồn ACCIDENT** của validation ảnh gốc đang có local. Hồ sơ hiện có xếp cả 91 vào validation và không có vai trò train trong nguồn đã đối chiếu. Đây là hàng đợi ưu tiên, chưa chứng minh camera/sự kiện không giao với train. Trên development v011, 77/78 ca dương có bbox tại impact đều đã dùng train; ca CADP còn lại chưa có bbox vùng B0. Có **7 clip âm ngoài train, tổng 72,36 giây**, chưa xác minh toàn khoảng và chưa được tính vào mẫu số. Ngay cả nếu duyệt toàn bộ bảy clip, vẫn cần thêm **28 phút 47,64 giây**. [Hàng đợi dương](../outputs/data_audits/v011_b0_hardneg_ab/validation_positive_queue.csv) · [Hàng đợi âm](../outputs/data_audits/v011_b0_hardneg_ab/validation_negative_queue.csv)

Mốc 20 sự kiện giúp diễn giải ngưỡng giảm Recall 5 điểm phần trăm theo từng sự kiện. Với 30 phút âm, ngay cả quan sát 0 báo sai cũng chỉ cho cận trên xấp xỉ 6 báo sai/giờ theo Poisson ở mức 95%. Đây là thí nghiệm pilot; cần thêm độ phủ để kết luận về vận hành.

### Quy trình bổ sung validation

1. Chọn video từ hàng đợi dương theo địa điểm và nguồn công khai đã biết. Xác minh SHA media, PTS của frame impact, bbox và cửa sổ sau impact. Gắn camera/site và event ID, kiểm trùng với toàn bộ train chung và dữ liệu mining. Loại hoặc giữ pending khi dấu vết camera/sự kiện chưa đủ.
2. Rà toàn bộ bảy clip âm có sẵn ở độ phân giải gốc. Bổ sung video âm đã được phép dùng cho development/validation, ưu tiên CCTV cao tốc ngày/đêm/mưa tách camera và nguồn train. Lưu phạm vi đã rà, thời lượng theo PTS và bằng chứng. Giữ nguyên trạng thái unknown cho khoảng chưa quan sát đủ. Cohort v009 giữ cách ly.
3. Cố định validation manifest mới với `scope=b0_ab_video_validation`, `status=locked` và `videos`. Mỗi mục có `id`, `dataset`, `path`, `sha256`, `camera_group`, `camera_reviewed`, `status=qualified`, `evidence`, `review_sha256`, `frames`, `fps` và `duration_seconds`. Mục dương ghi `label=point` hoặc `interval`, `event_id`, `impact_verified`, `onset`, `author_bbox_norm` và `end` cho interval. Mục âm cần `label=negative` và `full_interval_negative_reviewed=true`. Lưu phiên bản annotation và nguồn đối chiếu trong hồ sơ evidence.

## Recipe, kết quả và quyết định

Hai arm khởi tạo từ cùng checkpoint vận hành, dùng YOLOv8s một lớp, 960 px, SGD, seed 20261122, 30 epoch cố định và lấy `last.pt`. Dùng cấu hình gốc cho augmentation, giảm learning rate đầu còn 0,0003 để fine-tune từ checkpoint đã học, và khóa ngưỡng suy luận 0,27, NMS 0,70, IoU chấm 0,50. **Probe RTX 3050 Ti 4 GB chạy được backward tổng hợp với batch 2 và FP32**, đỉnh cấp phát 1,64 GiB, đặt trước 1,97 GiB. Probe dùng ảnh/nhãn giả trong RAM và không có optimizer step; full train có thể tốn VRAM hơn. Nếu phát sinh OOM, kiểm lại batch 1 và dùng cùng batch cho hai arm trong version mới. [Recipe khóa](../configs/b0_hardneg_ab_v1.json) · [Probe VRAM](../outputs/data_audits/v011_b0_hardneg_ab/vram_probe.json) · [Ultralytics Train](https://docs.ultralytics.com/modes/train/)

| Mô hình | Precision hộp | Recall hộp | F1 hộp | mAP50 | Validation video |
| --- | ---: | ---: | ---: | ---: | --- |
| B0 hiện tại, validation ảnh lịch sử | 62,14% | 70,33% | 65,98% | 68,60% | Chưa chạy phép đo cặp A/B |
| A âm thường | — | — | — | — | Chưa train |
| B hard negatives | — | — | — | — | Chưa train |

Precision/Recall/F1 của dòng gốc lấy ở 0,27 từ operating point. mAP50 lấy theo evaluator ảnh lịch sử, dùng xếp hạng confidence. Đây là đúng checkpoint vận hành, khác các run Kaggle. Ảnh rà cho thấy dự đoán B0 hiện tại. Chưa có ảnh trước/sau hoặc checkpoint mới vì A/B chưa chạy. Giữ B0 vận hành; quyết định giữ/loại Arm B chỉ có hiệu lực sau khi chạy đối chứng. [Bảng trạng thái](../outputs/data_audits/v011_b0_hardneg_ab/comparison.csv) · [Hồ sơ chặn train](../outputs/data_audits/v011_b0_hardneg_ab/experiment_status.json)

Launcher kiểm SHA dataset, validation, checkpoint và evaluator trước khi gọi YOLO. Khi gate đạt, launcher ghi kết quả ảnh và đánh giá cả ba checkpoint trên cùng video, giữ SceneAlerts B1 3-of-5. Video output gồm FP bbox/frame, FP frame/phút, Recall bbox tại impact, event Precision/Recall/F1, FP/giờ, delay, từng clip/camera/nguồn, leave-one-camera/clip-out và ảnh ba cột cùng frame. Chỉ nhận B nếu FP hộp và FP/giờ thấp hơn cả baseline lẫn A, có ít nhất hai camera cải thiện và hiệu quả giữ được khi lần lượt bỏ một camera âm. Recall tại impact và Recall sự kiện được phép giảm tối đa 5 điểm phần trăm so với đối chứng tốt hơn. Các lỗi sửa được và phát hiện bị mất có thể truy theo CSV từng clip cùng prediction JSONL.

## Chạy lại kiểm kỹ thuật

```powershell
.\.venv\Scripts\python.exe -X utf8 -B scripts/run_b0_hardneg_ab.py --release data/processed/b0_hardneg_ab_v001/release.json --check
```

Khi đã khóa video validation, dùng cùng launcher với `--train --validation <manifest> --validation-sha256 <sha> --vram-audit outputs/data_audits/v011_b0_hardneg_ab/vram_probe.json --version <vNNN_ten_run>`. Launcher ghi run mới qua resolver B0. Công cụ dựng review và release là `scripts/prepare_b0_hardneg_ab.py`; bằng chứng v011 giữ SHA của gallery, cache và hồ sơ nguồn.

Đã chạy đạt 36 unit test liên quan đến evaluator, region và replay. Kiểm lại 20 ảnh theo pixel SHA, nhãn âm, cân cặp A/B và hai hàng đợi validation. Fixture xác nhận chốt từ chối tập validation rỗng và chặn ID cách ly trước khi đọc media. CLI thiếu validation khóa dừng trước khi tạo run. Luồng fine-tune và chấm ba checkpoint sẽ được kiểm trên dữ liệu video đã duyệt khi gate đạt.
