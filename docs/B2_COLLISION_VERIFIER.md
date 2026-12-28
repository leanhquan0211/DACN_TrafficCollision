# B2 độc lập – phát hiện nghi va chạm theo cặp xe

**Quyết định 22/11/2026.** Đã chạy độc lập từ MP4 sạch và replay trên 112 video development. Giữ luật B2 cũ trong cấu hình vận hành. Hai cấu hình mới đều chưa đạt chất lượng cảnh báo của đối chứng.

## Luồng xử lý

| Bước | B2 cũ | Verifier thử nghiệm |
| --- | --- | --- |
| Xe và track | YOLOv8n COCO, nhóm xe, ảnh 640 px, ByteTrack với trạng thái riêng mỗi video | Dùng cùng checkpoint và đầu vào tracker. Mỗi ID mang ý nghĩa trong video hiện tại. |
| Chọn cặp | Tuổi track, chọn theo hình học và tín hiệu tiếp cận, có giới hạn số candidate | Mọi cặp track quan sát được có bbox đủ gần. Tách cửa chọn cặp khỏi việc xác nhận chuyển động. |
| Đặc trưng | Chuyển động ảnh và điểm luật; audit cửa sổ T0 cũ dùng tám quan sát | Khoảng thời gian 0,75 s. Từ ba quan sát thật trở lên để lấy hai vận tốc tương đối. Ngắt lịch sử khi thiếu quá 0,27 s, lưu số quan sát và khoảng hở PTS. Không điền tọa độ lúc che khuất. |
| Cảnh báo | Cạnh bật mức toàn cảnh từ tín hiệu B2 trong replay v011 | Mỗi cặp có trạng thái riêng và thời gian tái mở 0,60 s. Cần hình học gần tiếp xúc, đã tiến lại và thay đổi chuyển động tương đối. Hai cặp ở hai vùng vẫn có thể phát hai cảnh báo. |

Verifier đo tương đối bằng điểm giữa cạnh dưới bbox, chỉnh tỷ lệ ảnh và chia cho kích thước trung bình hai hộp. Cách đo triệt tiêu dịch chuyển ảnh chung trong fixture, nhưng zoom, phối cảnh, rung bbox, đổi ID hoặc che khuất vẫn ảnh hưởng. Điểm `motion_evidence_index` là độ mạnh của dấu hiệu theo luật. PTS đo thời gian trình chiếu, đặc biệt CADP chỉ xác nhận theo frame. Xem [config v1](../configs/b2_collision_pts_v1.json), [config v2](../configs/b2_collision_pts_v2.json) và [bài báo về phân tích xung đột quỹ đạo](https://arxiv.org/html/2208.06461v1#S2.SS3).

## Độ phủ đúng cặp đã xác minh

| Pha | Frame kiểm | Có cả hai ID | Cặp cũ | Cặp mới, cả hai config |
| --- | ---: | ---: | ---: | ---: |
| Trước khoảng nhãn, tối đa 0,5 s | 76 | 65 | 32 | 53 |
| Frame/khoảng impact đã rà | 41 | 41 | 41 | 41 |
| Sau khoảng nhãn, tối đa 0,5 s | 73 | 52 | 47 | 52 |

- Tại impact, cả hai chọn đúng **7/7 sự kiện** đã có nhãn cặp. Bảy ca vốn được rà từ nhóm có candidate cũ. Độ phủ trước/sau lấy ID lưu trong cache làm dấu hiệu liên tục, chưa có GT cặp cho toàn bộ khung lân cận. Không suy ra độ phủ của toàn bộ 78 ca dương.
- 26 frame lân cận mới thấy cặp mà cũ bỏ qua. Trong đó 3 frame có track chưa đủ tuổi theo luật cũ, 23 frame được quy về nhóm điều kiện hình học hoặc tiếp cận. [Bảng độ phủ](../outputs/shared_evaluations/v014_b2_collision_pts/pair_coverage.csv) · [Trace từng frame](../outputs/shared_evaluations/v014_b2_collision_pts/pair_trace.csv).
- Ở `D2AHpCitweI_0_00`, cache còn cả hai ID ở frame 39, sau đó mất ID 1 của xe trắng. Probe YOLO trước ByteTrack trên sáu frame cho thấy đến frame 40 detector trả một hộp bao phần hai xe thay vì hai hộp riêng. Các khung sau xe trắng bị khuất dần. Lỗi đã xuất hiện ở tầng quan sát; chưa có bằng chứng ID switch là nguyên nhân. Không tự nối ID hay sinh bbox trong đoạn mất quan sát. [Ảnh cache](../outputs/shared_evaluations/v014_b2_collision_pts/verified_track_loss_d2.jpg) · [Ảnh detector](../outputs/shared_evaluations/v014_b2_collision_pts/verified_detector_probe_d2.jpg) · [BBox/confidence probe](../outputs/shared_evaluations/v014_b2_collision_pts/d2_vehicle_detector_probe.json).
- [Hàng đợi](../outputs/shared_evaluations/v014_b2_collision_pts/pair_review_queue.csv) và hai contact sheet [1](../outputs/shared_evaluations/v014_b2_collision_pts/pair_review_01.jpg), [2](../outputs/shared_evaluations/v014_b2_collision_pts/pair_review_02.jpg) đề xuất sáu nhóm sự kiện nguồn ACCIDENT. Cần rà hai xe ở trước/giữa/sau và đối chiếu camera, SHA, ID cache trước khi nhập phiếu `verified`, `uncertain` hoặc `rejected`. Đề xuất gần bbox tác giả chỉ hướng dẫn rà, không đi vào inference hay ground truth.

## Kết quả replay sự kiện

112 video là 78 dương (77 ACCIDENT, 1 CADP) và 34 clip âm (31 TAD, 3 UA-DETRAC), dùng cache đã xác minh SHA từ v011. Evaluator cố định, chấm theo mốc/khoảng thời gian. Precision tính theo FP của protocol, gồm cảnh báo lặp. FP/giờ bên dưới lấy cảnh báo trên **539,72 giây âm**; protocol giữ trạng thái riêng cho các đoạn dương chưa đủ nhãn. Độ trễ là trung vị trên TP. Camera đáng tin cậy chỉ có ở bảy ca được rà; CSV có nhóm camera ở các ca đó và từng video ở toàn bộ tập.

| Cấu hình | TP / FP / FN | Precision | Recall | F1 | FP/giờ âm | Trễ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| B2 cũ | 9 / 37 / 69 | 19,57% | 11,54% | 14,52% | 246,79 | 0,280 s |
| PTS v1, v014 | 27 / 753 / 51 | 3,46% | 34,62% | 6,29% | 4.922,52 | 0,133 s |
| PTS v2, v015 | 4 / 46 / 74 | 8,00% | 5,13% | 6,25% | 300,15 | 0,234 s |

| Nguồn | B2 cũ | PTS v1 | PTS v2 |
| --- | ---: | ---: | ---: |
| ACCIDENT, TP/77 | 9 | 26 | 4 |
| CADP, TP/1 | 0 | 1 | 0 |
| TAD, FP trên 31 clip âm | 34 | 161 | 7 |
| UA-DETRAC, FP trên 3 clip âm | 3 | 577 | 38 |

- **Đúng cặp và đúng thời gian.** PTS v1 có CADP frame 98, cặp 1–26, và `HSDqCUHuz8Q_0_00` frame 69, cặp 1–27. Lượt CPU mới đọc đủ 221 frame CADP và cũng bắt cặp 1–26 ở frame 98; còn ba cảnh báo ở frame 46, 92 và 112. [Clip đúng cặp frame 98](../outputs/baselines/03_b2_motion_rules/v005_collision_cadp_evidence/evidence/event_0003.mp4) · [Ảnh frame 98](../outputs/baselines/03_b2_motion_rules/v005_collision_cadp_evidence/evidence/event_0003.jpg) · [JSON CPU](../outputs/baselines/03_b2_motion_rules/v005_collision_cadp_evidence/events.json).
- **Đúng thời gian, sai cặp.** Ở `video24_00`, v1 báo frame 91 với cặp 10–13 và được chấm TP thời gian. Cặp xác minh ở frame 89 là 10–18. Cảnh báo cặp 10–18 ở frame 88 nằm ngoài cửa sổ chấm. Đây là lý do TP sự kiện và TP đúng cặp cần báo riêng.
- **Có đúng candidate, thiếu bằng chứng để bật.** Ở `D2AHpCitweI_0_00` và `lJvJnAxuX5U_0_00`, v1 giữ được đúng cặp tại impact nhưng không mở alert cho cặp đó. Trên 41 frame verified, v2 có 30 `no_prior_closing`, 5 `no_relative_motion_disruption`, 4 `small_precontact_displacement`, 2 `short_history`. Cả bảy cặp đều không xác nhận bằng v2 tại các khung kiểm.
- **Chuyển động ở clip âm.** V1 báo 577 lần trên ba video DETRAC. V2 yêu cầu thêm dịch chuyển, căn đáy bbox, lọc hộp giống ID trùng và xác nhận liên tiếp 0,08 s. DETRAC còn 38 cảnh báo, trong đó cảnh báo [MVI_20011 frame 413](../outputs/shared_evaluations/v015_b2_collision_pts_confirmed/evidence/event_0002.mp4) đi cùng chuyển động xe trong clip đã xác nhận âm. Hộp có IoU 0,17 tại frame đó. Kết quả gợi ý còn nhiễu từ các tương tác thường, kể cả sau khi lọc hộp trùng cao.

Mở [bảng v014](../outputs/shared_evaluations/v014_b2_collision_pts/comparison.csv) và [bảng v015](../outputs/shared_evaluations/v015_b2_collision_pts_confirmed/comparison.csv), `video_comparison.csv` để xem từng clip/camera và `events.csv/json` để xem cạnh cảnh báo, cặp, bbox, điểm và lý do. Hai cấu hình đã được thử trên development. Kết quả chỉ dùng để chẩn đoán.

## Chạy trên video khác

```powershell
.\.venv\Scripts\python.exe -X utf8 -B scripts/run_b2_collision.py data_samples/cadp/cadp_001407_clean_display20fps.mp4 --version v006_collision_review --device cpu
.\.venv\Scripts\python.exe -X utf8 -B scripts/evaluate_b2_collision.py --version v016_b2_collision_replay --config configs/b2_collision_pts_v1.json
```

Đổi MP4 và dùng version chưa tồn tại. CLI cần YOLOv8n local đúng SHA, FFmpeg/FFprobe, Ultralytics và ByteTrack. `frames.jsonl` có track, candidate và lý do theo frame; `events.json/csv` liệt kê tất cả cảnh báo; ảnh/clip được lưu cho tối đa ba cảnh báo mặc định, có thể chọn bằng `--evidence-frame 98`. Clip preview dùng FPS danh định và chỉ đánh dấu bbox thật ở frame kích hoạt.

Đã chạy 37 kiểm thử liên quan, gồm PTS không đều, track mất, hai cặp độc lập, hình chiếu tịnh tiến cùng nhau và xác nhận theo thời gian. Hai CLI qua `--help`. Kiểm đếm hai replay đủ 112 video, đọc lại clip đúng cặp CADP và clip báo sai DETRAC, kiểm đường dẫn qua registry.

## Dữ liệu cho classifier

Audit hiện có 7 sự kiện verified, 74 uncertain, 1 gợi ý bị loại và chỉ 2 sự kiện có cửa sổ đủ tám quan sát theo chuẩn trước. Việc giảm yêu cầu lịch sử làm verifier chạy được trên nhiều track ngắn, nhưng chưa tạo thêm nhãn cặp. Chưa có split cặp dương/âm được duyệt theo nhóm camera/sự kiện. Giữ verifier luật để rà nhãn, ưu tiên ca detector không tách xe và cặp âm đi gần nhau. Khi có nhãn đa dạng và split đủ hai lớp, ưu tiên classifier nhỏ trên feature chuyển động trước GRU. [Khung readiness](DATA_QUALITY_INDEPENDENT_EVAL.md#4-nhãn-b2-và-readiness-của-t0) · [schema nhãn cặp](../data/b2_pair_review.schema.json).
