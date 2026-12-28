# B2 – bàn giao baseline kỹ thuật

**Triển khai B2 đã hoàn thành. Hiệu năng phát hiện va chạm của B2 chưa được xác nhận.** Giữ B2 cũ làm baseline vận hành. PTS v1 và v2 là hai thí nghiệm development đã lưu để đối chứng. Cả hai đều có F1 thấp hơn baseline cũ.

## B2 nhận gì, trả gì?

MP4 → YOLOv8n tìm xe → ByteTrack gán ID tạm → chọn cặp và tính dấu hiệu chuyển động → FSM xác nhận từng cặp → gom cạnh cảnh báo toàn cảnh → JSON/CSV, ảnh và clip.

- [Bản khóa v1](../configs/b2_baseline_freeze_v1.json) ghim cấu hình chuyển động và FSM, SHA256 của YOLOv8n, mã nguồn, evaluator, cấu hình ByteTrack đi kèm Ultralytics và phiên bản môi trường. ByteTrack dùng liên kết bbox và track, không có checkpoint riêng trong luồng này. [Paper ByteTrack](https://arxiv.org/abs/2110.06864).
- Bốn dấu hiệu là bbox chồng lấn, hai xe tiến lại, đổi tốc độ và đổi hướng trên ảnh. Mỗi dấu hiệu đóng góp một phần tư điểm. FSM xác nhận cặp dựa trên hai frame đạt ngưỡng 0,75; một cạnh cảnh báo toàn cảnh có thể mang nhiều cặp. `pairs_at_trigger` giữ từng cặp, chính xác hơn danh sách gộp `track_ids`. Điểm luật biểu thị mức nghi vấn.
- Thời điểm cảnh báo dùng PTS tính từ frame đầu MP4. Đặc trưng chuyển động B2 cũ vẫn tính theo frame. Clip bằng chứng phát ở FPS danh định, đánh dấu các bbox thật tại frame mở cảnh báo. FPS nguồn CADP chưa xác minh.

## Chạy từ MP4

Chuẩn bị `yolov8n.pt` tại gốc project và FFmpeg/FFprobe có H.264 theo [GETTING_STARTED](GETTING_STARTED.md). Dùng Python 3.12.10 cùng wheel Torch/torchvision cu128 đã ghi trong bản khóa, kể cả khi chạy `--device cpu`. Bản khóa kiểm phiên bản thay vì tự cập nhật môi trường. FFmpeg/FFprobe đã kiểm bằng bản Windows 9.0.2 full của Gyan.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B scripts/run_b2_collision.py data_samples/ua_detrac/MVI_20011.mp4 --baseline --version v008_b2_frozen_demo --device cpu
```

Đổi MP4 và chọn version chưa tồn tại. Mở `outputs/baselines/03_b2_motion_rules/<version>/`. `frames.jsonl` lưu track, cặp và tín hiệu theo frame; `events.json` và `events.csv` lưu cạnh cảnh báo; `run.json` ghi môi trường và SHA video; `evidence/` chứa ảnh và clip. CLI mặc định render tối đa ba cảnh báo và ghi toàn bộ sự kiện vào JSON/CSV. Dùng `--evidence-limit` để đổi số clip hoặc `--evidence-frame` để chọn cạnh có sẵn. Nếu không có cảnh báo, JSON là mảng rỗng và CSV chỉ có tiêu đề.

## Kết quả và bằng chứng

| 112 video development | TP / FP / FN theo thời gian | Precision | Recall | F1 | Báo sai/giờ âm |
| --- | ---: | ---: | ---: | ---: | ---: |
| B2 cũ | 9 / 37 / 69 | 19,57% | 11,54% | 14,52% | 246,79 |
| PTS v1 | 27 / 753 / 51 | 3,46% | 34,62% | 6,29% | 4.922,52 |
| PTS v2 | 4 / 46 / 74 | 8,00% | 5,13% | 6,25% | 300,15 |

| Chấm riêng 7 ca | Có candidate đúng tại impact | Có cảnh báo trong cửa sổ | TP đúng cặp và đúng giờ | Cảnh báo sai cặp trong cửa sổ | Cạnh lặp đúng cặp |
| --- | ---: | ---: | ---: | ---: | ---: |
| B2 cũ | 7/7 | 0/7 | 0/7 | 0 | 0 |
| PTS v1 | 7/7 | 3/7 | 2/7 | 2 | 0 |
| PTS v2 | 7/7 | 0/7 | 0/7 | 0 | 0 |

Hai cột “sai cặp” và “lặp” đếm cạnh, các cột phân số đếm ca. Phép chấm `b2-pair-aware-v1` dùng cùng cửa sổ với evaluator khóa. Cạnh mới đầu tiên chứa đúng hai ID được xác minh mới là TP đúng cặp. Cạnh cùng cặp sau đó trong cửa sổ là lặp. PTS v1 có hai cạnh sai cặp trong cửa sổ: `video24_00` frame 91 được evaluator thời gian tính TP và CADP frame 112 bị evaluator thời gian tính lặp. [CSV từng ca](../outputs/shared_evaluations/v016_b2_pair_aware/pair_cases.csv) · [CSV từng cạnh](../outputs/shared_evaluations/v016_b2_pair_aware/pair_alerts.csv) · [JSON đầy đủ](../outputs/shared_evaluations/v016_b2_pair_aware/pair_evaluation.json).

```powershell
.\.venv\Scripts\python.exe -X utf8 -B scripts/evaluate_b2_pairs.py --version v017_b2_pair_recheck
```

- **CADP 001407:** PTS v1 bắt đúng cặp 1–26 ở frame 98 trong khoảng đã xác nhận 96–130. Baseline cũ cảnh báo cùng cặp ở frame 79, trước cửa sổ. Lượt chạy trực tiếp baseline cũ đọc đủ 221 frame và tái hiện các cạnh 79, 176, 220. [Clip đúng cặp PTS v1](../outputs/baselines/03_b2_motion_rules/v005_collision_cadp_evidence/evidence/event_0003.mp4) · [JSON B2 cũ](../outputs/baselines/03_b2_motion_rules/v007_b2_frozen_cadp/events.json) · [Clip cảnh báo sớm B2 cũ](../outputs/baselines/03_b2_motion_rules/v007_b2_frozen_cadp/evidence/event_0001.mp4).
- **UA-DETRAC MVI_20011:** B2 cũ đọc đủ 664 frame và báo sai ở frame 3 cho cặp 1–4, điểm luật 0,75. [JSON](../outputs/baselines/03_b2_motion_rules/v006_b2_frozen_detrac/events.json) · [CSV](../outputs/baselines/03_b2_motion_rules/v006_b2_frozen_detrac/events.csv) · [Clip báo sai](../outputs/baselines/03_b2_motion_rules/v006_b2_frozen_detrac/evidence/event_0001.mp4).

## Giới hạn và điều kiện cho learned verifier

Bảy ca được chọn từ nhóm đã có candidate, nên 7/7 chỉ mô tả nhóm được rà. So cặp tại cạnh ngoài frame đã rà dựa vào ID cache, có thể sai nếu tracker đổi danh tính. Đối chứng 112 video là development. Để học theo chuyển động cần nhiều sự kiện độc lập có nhãn cặp và quỹ đạo quanh impact, cặp âm đi sát hoặc che khuất ở nhiều camera, và split tách theo camera/sự kiện. Cần rà cả ca mất detection hoặc mất ID để đo trần của đầu vào classifier. [Phân tích PTS, dữ liệu và giới hạn](B2_COLLISION_VERIFIER.md).

Đã kiểm 41 test liên quan, trong đó có các ca không cảnh báo, mất track, nhiều cặp xe trên một cạnh và cảnh báo đúng giờ nhưng sai cặp. Đọc lại hai ảnh và hai clip. PTS của 885 frame và mốc mở/kết thúc của cả bốn cảnh báo CPU khớp replay v011. Cache v011 chạy GPU. Tín hiệu CADP khớp theo frame, còn DETRAC khác 6 frame bật/tắt và khác danh sách cặp hoặc điểm ở 319 frame. Vì vậy mức tái lập đã kiểm ở hai clip là mốc cảnh báo, còn trace từng cặp DETRAC phụ thuộc lượt inference.
