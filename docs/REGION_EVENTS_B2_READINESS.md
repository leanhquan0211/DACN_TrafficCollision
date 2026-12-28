# Cảnh báo theo vùng và mức sẵn sàng của nhãn cặp B2

**DACN · 21/11/2026 · Replay v011 và rà cặp v005**

## Cảnh báo theo vùng

SceneAlerts giữ một đợt cho toàn clip. Khi một vùng đã bật và chưa đủ khoảng yên, tín hiệu từ một vùng khác cập nhật đợt cũ. Replay v011 tách trạng thái theo ID vùng nghi va chạm do B0 quan sát. Mỗi hộp vượt confidence 0,27 được ghép tối đa vào một vùng bằng IoU, khoảng cách tâm so với kích thước hộp, tỷ lệ diện tích và PTS. Với gap trên 0,25 giây, phép ghép cần IoU ít nhất 0,30. Hộp mới trùng mạnh với quan sát đã gán cùng frame được ghi nhận rồi gộp.

| Trạng thái | Điều kiện |
| --- | --- |
| Candidate | Có hộp đầu tiên chưa đủ xác nhận. |
| Confirmed | Có quan sát hiện tại và ít nhất 3 quan sát trong 5 frame. Mở một cạnh cảnh báo. |
| Active | Có quan sát phù hợp tiếp theo. K-of-N có thể giữ tín hiệu qua một gián đoạn ngắn. |
| Resolved | Vùng vượt khoảng yên cục bộ, theo số frame danh nghĩa của SceneAlerts. Vùng còn mở khi hết clip giữ trạng thái cuối do chưa quan sát được thời điểm kết thúc. |

Mỗi vùng có một cạnh tối đa trong vòng đời. Các vùng còn lại tiếp tục theo dõi độc lập. Phép ghép tham khảo nguyên tắc liên kết trực tuyến theo hộp của SORT và ByteTrack. v011 dùng ghép tham lam và ngưỡng dự án đã ghi trước replay. Vùng là quỹ đạo hộp nghi vấn của B0, ID vùng không phải định danh xe hoặc mã va chạm thật. [Config](../configs/development_regions_v1.json) · [SORT](https://doi.org/10.1109/ICIP.2016.7533003) · [ByteTrack](https://arxiv.org/abs/2110.06864)

## Kết quả v011

Replay 112 clip v010 với đúng cache, checkpoint và `expanded-dev-pts-v1`. Cửa sổ điểm ACCIDENT vẫn từ impact đến impact + 0,5 giây. CADP dùng frame 96–130. Sáu cạnh lặp trong cửa sổ dương vào FP của Precision. FAR chỉ dùng 539,72 giây phát video âm. Độ trễ tính trên các TP của từng nhánh.

| Phương pháp | TP | FP tổng | FN | Precision | Recall | F1 | FP/giờ | Trễ TB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SceneAlerts B1 3-trong-5 | 6 | 33 | 72 | 15,38% | 7,69% | 10,26% | 220,11 | 0,136 s |
| B1 4-trong-5 trước đây | 9 | 30 | 69 | 23,08% | 11,54% | 15,38% | 200,10 | 0,049 s |
| B1 theo vùng | 21 | 74 | 57 | 22,11% | 26,92% | 24,28% | 453,57 | 0,199 s |

v011 giữ sáu TP cũ và thêm 15 TP thời gian. Cả 15 ca mới đều có đợt SceneAlerts mở từ trước và kéo qua mốc nhãn. 13 ca có thể truy ra ID vùng mới khác ID ở cạnh cũ. Trong nhóm 15 ca, bốn khớp bbox tác giả tại impact, ba lệch bbox và tám thiếu quan sát vùng tại impact. Trong 57 FN còn lại, 55 có ít nhất một vùng bật trong cửa sổ nhưng thiếu cạnh mới, hai ca thiếu tín hiệu vùng trong cửa sổ. TAD tăng từ 33 lên 68 FP, DETRAC vẫn 0. Riêng TAD `20220620_acci-bg5` tăng từ 3 lên 24. Kết quả cho thấy tách vùng có thể mở cạnh bị che, đồng thời biến nhiều vùng sai ở cảnh âm thành các cảnh báo riêng. Giữ SceneAlerts làm baseline vận hành.

### Chẩn đoán vùng riêng với điểm lịch sử

Nguồn ACCIDENT có bbox vùng tại impact. So bbox quan sát ở frame đó của đúng region ID với bbox tác giả theo IoU ≥ 0,5. Với cảnh báo scene-level dùng hộp đã quan sát tại cạnh và gắn region ID để truy lịch sử. Khi thiếu hộp ở cạnh hoặc vùng đã mất tại impact, ghi thiếu đối chiếu. Khác vùng là lệch bbox tại impact theo phép đo hình học. CADP có nhãn đối tượng và khoảng va chạm, không có vùng tai nạn đã duyệt cho phép đo này. Không đổi TP/FP theo kết quả hình học, và mọi cạnh trước impact vẫn nằm ngoài TP detection.

| Nhóm cạnh | Nhánh | Khớp vùng tại impact | Lệch vùng | Không thấy vùng tại impact | Thiếu GT vùng |
| --- | --- | ---: | ---: | ---: | ---: |
| TP thời gian | SceneAlerts | 5 | 0 | 1 | 0 |
| TP thời gian | Theo vùng | 9 | 3 | 9 | 0 |
| Tất cả cạnh trước impact | SceneAlerts | 34 | 5 | 67 | 2 |
| Tất cả cạnh trước impact | Theo vùng | 64 | 10 | 167 | 4 |

Tìm thêm bảy cạnh có hộp IoU ≥ 0,5 với một cạnh trước đó trong 1 giây phát. Đây là dấu hiệu cảnh báo gần vùng cũ, có thể bao gồm hai sự kiện khác nhau. Tracker gộp 100 hộp trùng mạnh cùng frame. Cả hai số được lưu riêng khỏi sáu duplicate của evaluator. Trong evaluator cũ, kiểm cảnh báo sớm dùng trạng thái video tổng hợp ở impact. Với nhánh vùng, việc xác định đúng vùng ở impact dựa vào lịch sử ID và hộp đã quan sát của vùng đó.

- **Khôi phục đúng vùng:** `3p_-1RjvCmw_1_00` có cạnh scene từ frame 13, vùng #5 mở đúng impact frame 70. [Frame 70](http://127.0.0.1:8771/analysis?run=v032_collision_mvp&frame=70&evaluation=v011_development_batch&method=B1%20region-aware)
- **Đúng thời gian nhưng lệch vùng:** `67eBRe-YfEE_2_00` có impact frame 40. Vùng #11 tạo cạnh frame 43 trong cửa sổ, còn hộp của vùng đó tại impact lệch nhãn. [Frame 43](http://127.0.0.1:8771/analysis?run=v036_collision_mvp&frame=43&evaluation=v011_development_batch&method=B1%20region-aware)
- **Âm bị tách thành nhiều cảnh báo:** clip TAD có sáu cạnh theo vùng trong khoảng frame 11–72. [FP frame 33](http://127.0.0.1:8771/analysis?run=v119_collision_mvp&frame=33&evaluation=v011_development_batch&method=B1%20region-aware)

[Dashboard v011](http://127.0.0.1:8771/evaluation) · [CSV tổng và theo nguồn](../outputs/shared_evaluations/v011_development_batch/comparison.csv) · [CSV cảnh báo và đối chiếu vùng](../outputs/shared_evaluations/v011_development_batch/region_cases.csv) · [Các ca thay đổi](../outputs/shared_evaluations/v011_development_batch/video_changes.csv) · [Lịch sử hộp, confidence, PTS và trạng thái](../outputs/shared_evaluations/v011_development_batch/region_tracks.jsonl) · [JSON báo cáo](../outputs/shared_evaluations/v011_development_batch/development_report.json)

## Rà nhãn cặp B2

Hàng đợi gồm 78 ca dương có mốc/cache từ v010 và bốn chuỗi STTAD có annotation một phần. Nguồn ACCIDENT còn các bản cắt cùng nhóm, bản giao split, holdout và ca thiếu rà hình. Giữ nguyên danh mục nguồn của v003. Năm asset CADP trong manifest gộp về đúng một sự kiện. TAD và UA-DETRAC local dùng nhãn âm trong phạm vi clip đã biết. Ba video mẫu chưa rõ nguồn/nhãn vẫn đứng ngoài hàng đợi dương. [Manifest development](../outputs/data_audits/v003_expanded_development/manifest.json) · [Audit nguyên nhân và cửa sổ âm](PHAN_TICH_NGUYEN_NHAN_EVENT_DACN.md)

| Phân loại | Số ca |
| --- | ---: |
| Có candidate tại mốc từ cache đánh giá | 46 |
| Dưới hai track tại mốc | 16 |
| Có ít nhất hai track, lịch sử chưa đủ | 1 |
| Có ít nhất hai track đủ tuổi, gate không tạo cặp | 15 |
| STTAD thiếu mốc đã xác minh và cache đủ điều kiện | 4 |

16 ca thiếu track nằm ở đầu ra detector/tracker. Cache hiện không có log detection xe trước liên kết để quy riêng cho từng tầng. 15 ca còn track đủ tuổi là lỗi độ phủ candidate. Với ACCIDENT, hộp vùng tác giả đủ để gợi ý cặp, chưa cho tên hai xe hoặc khoảng va chạm. Mỗi nhóm có lý do và link frame trong hàng đợi.

### Kết quả rà hình trên video thực

| Ca | Quyết định | Phạm vi |
| --- | --- | --- |
| [CADP 001407](http://127.0.0.1:8771/analysis?run=v002_collision_mvp&frame=96&evaluation=v011_development_batch) | **verified** · GT bus 0 → track 1, GT car 2 → track 26 | Nhìn và đối chiếu đủ frame 96–130. |
| [HSDqCUHuz8Q](http://127.0.0.1:8771/analysis?run=v059_collision_mvp&frame=67&evaluation=v011_development_batch) | **verified** · track 1 / 27 | Xác minh danh tính quan sát ở impact frame 67, xem thêm ba frame lân cận. |
| [video24](http://127.0.0.1:8771/analysis?run=v093_collision_mvp&frame=89&evaluation=v011_development_batch) | **verified** · track 10 / 18 | Xác minh ở impact frame 89, xem thêm ba frame lân cận. |
| [ALFF5620ljk](http://127.0.0.1:8771/analysis?run=v043_collision_mvp&frame=159&evaluation=v011_development_batch) | **rejected** · đề xuất track 1 / 89 | Cặp đề xuất ở bên trái, vùng impact tác giả ở bên phải. Giữ nhãn sự kiện của clip. |

Kết quả gồm **3 sự kiện verified, 78 uncertain và 1 rejected proposal**. Đây là một lượt rà trực quan, có SHA của clip, cache và ảnh minh họa. CADP có ID tác giả để đối chiếu. Hai ca ACCIDENT chỉ được xác minh tại endpoint impact. Tổng cộng có 37 cửa sổ dương gắn được với cặp verified, trong đó 31 cửa sổ đủ tám quan sát đều đến từ CADP. Ba ca có nhóm nguồn/sự kiện khác nhau và hình ảnh camera khác nhau trong phạm vi đã xem. Hai ca ACCIDENT trùng frame train B0, và chưa kiểm toàn bộ near-duplicate/camera ngoài mẫu. **Số nhóm dương đã duyệt cho train/validation/test là 0 / 0 / 0**. Với số nhóm ít, nhiều cửa sổ chồng lặp và mỗi miền có ít sự kiện, T0 chưa sẵn sàng.

### Workflow cho ca tiếp theo

1. Mở link video từ JSON/CSV, xem trước, đúng và sau mốc. Kiểm màu sắc/vị trí/đường đi và đoạn che. Dùng bbox IoU để gợi ý, dùng hình ảnh xe thực để quyết định cặp.
2. Ghi `verified` nếu định danh hai xe và hai track rõ ở phạm vi muốn dùng. Ghi `uncertain` khi che khuất, ID đổi khó phân giải hoặc thiếu nhãn. Ghi `rejected` nếu cặp gợi ý sai xe. Giữ ghi chú, SHA và bằng chứng. Với ACCIDENT giữ endpoint tác giả đã có. Chỉ mở rộng khoảng sau khi có annotation đủ độ phủ.
3. Gộp mọi bản cắt cùng camera/nguồn/sự kiện vào chung nhóm. Nhóm `visual-local` là dấu vết reviewer, còn cần rà near-duplicate và footage re-upload trước khi tách split. Ghi số sự kiện độc lập và số giờ âm mỗi split. Với release dùng cùng B0, giữ các clip của B0 train bên ngoài phép đo độc lập.
4. Chạy CLI kiểm hồ sơ và SHA, với version audit mới. Hai lớp nhãn cần đủ nhóm trước khi bật điều kiện huấn luyện T0.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B scripts/prepare_b2_pair_review.py --version vNNN_b2_pair_readiness --decisions data/reviews/b2_pair_visual_review_v1.json
```

[Schema](../data/b2_pair_review.schema.json) · [Hồ sơ quyết định](../data/reviews/b2_pair_visual_review_v1.json) · [Hàng đợi JSON](../outputs/data_audits/v005_b2_pair_readiness/pair_review.json) · [Hàng đợi CSV](../outputs/data_audits/v005_b2_pair_readiness/pair_review.csv) · [Ảnh CADP 35 frame](../outputs/data_audits/v005_b2_pair_readiness/cadp_pair_review.jpg) · [Ảnh ACCIDENT](../outputs/data_audits/v005_b2_pair_readiness/accident_pair_review.jpg)

## Việc tiếp theo

Ưu tiên xem track vùng bị phân mảnh trên TAD và so chất lượng liên kết trên các ca đã xác minh. Giữ riêng độ đúng vị trí tại impact và FAR theo cửa sổ đã khóa. Mở rộng nhãn cặp sang nhiều camera và sự kiện, duyệt lại các trường hợp che khuất, rồi cấp release cho T0 khi đạt điều kiện nhóm.

## Kiểm chứng và chạy lại

64 kiểm thử unit/API đạt. Frontend lint và build đạt. Edge ở 1.440 px và 390 px mở đúng vùng #5 trên frame 70 của video ACCIDENT và track 26 trên frame 96 của CADP. Kiểm SHA xác nhận baseline v010, snapshot lịch sử và hồ sơ quyết định đã dùng. Thử nghiệm vận hành ở chế độ replay từ cache.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B scripts/evaluate_region_events.py --version vNNN_development_batch
.\.venv-dashboard\Scripts\python.exe -X utf8 -B scripts/serve_dashboard.py --port 8771
```

Thay `vNNN` bằng version chưa dùng. Tại dashboard, bảng v011 gắn vùng tại các cạnh đã xuất. Timeline và clip evidence của lượt inference gốc giữ ngữ nghĩa của cấu hình đã chạy.
