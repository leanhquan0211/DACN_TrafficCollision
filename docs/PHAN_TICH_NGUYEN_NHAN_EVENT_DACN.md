# Vì sao hệ thống bỏ sót sự kiện va chạm?

**DACN Traffic Collision · 21/11/2026 · Audit chỉ đọc v008–v010**

## 1. Kết luận

- **Nút thắt lớn nhất trên tập này là cách tạo mốc cảnh báo.** B1 gốc có tín hiệu trong cửa sổ chấm ở **76/78** ca, nhưng chỉ mở cạnh cảnh báo đúng cửa sổ ở **6/78**. Trong 72 FN, 70 ca đã có đợt mở trước và hai ca không có tín hiệu B1 trong cửa sổ. Replay tái tạo đúng kết quả. Đây là giới hạn của thiết kế gom đợt và mục tiêu chấm mốc impact.
- **Độ đúng của cảnh báo mở sớm tùy ca.** Có ca hộp B0 đã bám đúng vùng xe ngay trước impact, có ca hộp ban đầu nằm lệch hẳn khỏi vùng va chạm về sau. ACCIDENT chỉ cho vùng tại impact, vì vậy nhiều cảnh báo sớm chưa đủ nhãn để phân biệt báo sai, tín hiệu hợp lý và sát thời điểm tác động.
- **B0 chưa có bằng chứng tổng quát hóa trên video dương.** Cả **77/77 frame impact ACCIDENT** của cohort xuất hiện ở đúng ID clip và chỉ số frame trong split train của checkpoint B0 đang dùng. Trên chính các frame đó, 74 hộp khớp nhãn tại ngưỡng IoU 0,5. Giá trị này hữu ích để truy nguyên lỗi downstream.
- **T0 và B3 chưa đủ nhãn để huấn luyện verifier theo cặp.** CADP 001407 là ca duy nhất trong cohort có nhãn đối tượng tham gia theo khoảng frame. Ghép hiện tại bằng IoU là một đối chiếu hình học. Hướng ưu tiên là xây dữ liệu kiểm được và giữ B2 luật làm đối chứng chẩn đoán. Khi đủ điều kiện, thử T0 MLP trước và chỉ chuyển sang B3 khi cần học trình tự.

[Audit JSON](../outputs/data_audits/v004_event_root_causes/audit.json) · [CSV theo sự kiện](../outputs/data_audits/v004_event_root_causes/event_layers.csv) · [Ảnh đối chiếu](../outputs/data_audits/v004_event_root_causes/review_frames.jpg)

## 2. Phân rã tín hiệu, sinh cảnh báo và matching

Chấm 112 clip như v010, gồm 77 ca ACCIDENT, một CADP, 31 clip âm TAD và ba clip âm UA-DETRAC. Kiểm SHA các báo cáo v008–v010 và từng cache. Các dòng đối chứng chung có cùng số liệu trong ba phiên bản. Chạy lại năm nhánh gốc từ tín hiệu đã lưu và đối chiếu cả frame của mỗi cạnh, match, FN và trường hợp loại khỏi recall. B0 và B1 dùng cùng checkpoint `b0_s960_v1`; B2 dùng YOLO xe và ByteTrack.

| Nhánh gốc | Tín hiệu bật đúng frame nhãn | Bật ở ít nhất một frame trong cửa sổ | Bật trong cửa sổ nhưng thiếu cạnh mới | Không bật trong cửa sổ | TP / FN | FP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 theo score | 77 | 78 | 77 | 0 | 1 / 77 | 48 |
| B1 3-trong-5 | 70 | 76 | 70 | 2 | 6 / 72 | 33 |
| B2 | 25 | 48 | 39 | 30 | 9 / 69 | 37 |
| OR | 74 | 77 | 74 | 1 | 3 / 75 | 51 |
| AND | 21 | 45 | 34 | 33 | 11 / 67 | 16 |

| Nguồn âm | B0 frame bật / FP | B1 frame bật / FP | B2 frame bật / FP | OR frame bật / FP | AND frame bật / FP |
| --- | ---: | ---: | ---: | ---: | ---: |
| TAD · 31 clip, 458,24 giây phát | 1.001 / 48 | 909 / 33 | 788 / 34 | 1.466 / 48 | 231 / 16 |
| UA-DETRAC · 3 clip, 81,48 giây phát | 0 / 0 | 0 / 0 | 1.602 / 3 | 1.602 / 3 | 0 / 0 |

### 2.1 Các đợt B1 mở trước nhãn

70 ca đều có cạnh trước nhãn và có tín hiệu B1 trong cửa sổ được gom vào đợt đó. Trong số này, **22** cạnh nằm trong 0,5 giây trước nhãn và B1 vẫn bật ở mốc nhãn, **47** cạnh mở sớm hơn 0,5 giây và B1 vẫn bật ở mốc, **1** cạnh có B1 tắt tại chính mốc rồi bật lại trong cùng đợt. Cạnh mở trước nhãn từ 0,033 đến 7,733 giây phát, trung vị 0,909 giây.

Rà trực quan sáu ca dương đã chọn theo kiểu lỗi và một âm điển hình. Ảnh chỉ cho thấy các thời điểm lấy mẫu. Màu đỏ là tối đa ba hộp dự đoán vượt ngưỡng. Màu xanh là vùng tác giả tại frame impact ACCIDENT. Ảnh CADP dùng nhãn xe theo frame trong hồ sơ riêng.

- `mg6PLF8sHWw_0_00` mở ở frame 95, impact 96. Hộp đỏ gần như trùng vùng hai xe ở frame kế tiếp. Đây là ví dụ tín hiệu thị giác hợp lý rất sát mốc, trong khi detection theo cạnh vẫn là FN. [Frame 95](http://127.0.0.1:8770/analysis?run=v067_collision_mvp&frame=95)
- `k932VZGqE6c_0_00` mở ở frame 4, impact 216. Hộp đỏ từ cạnh mở nằm phía trái ở ảnh đầu, còn vùng tác giả tại impact nằm bên phải. Đợt B1 trên toàn cảnh không chứng minh vùng ban đầu thuộc ca va chạm về sau. `dmwcqNAuZcM_1_00` cũng có hộp mở lệch vùng về sau. Hai trường hợp là nghi vấn sai liên hệ không gian. Thiếu nhãn liên tục để kết luận toàn bộ đoạn trước impact là FP. [Frame 4](http://127.0.0.1:8770/analysis?run=v063_collision_mvp&frame=4)
- `7YEUfIVVk9Y_0_00` có cảnh đêm và vùng xa. `_FjROQyb1C8_1_00` tắt B1 tại impact dù đã có cạnh sớm. Cả hai cho thấy tên nhóm thời gian không xác nhận vị trí hay nguyên nhân. CADP có cảnh báo mở từ frame 81, trước khoảng đã rà 96–130. Ảnh cho thấy hai xe đã ở gần nhau, còn định nghĩa chấm detection bắt đầu ở frame 96.
- TAD `20220620_acci-bg5` là clip âm theo nhãn tác giả, do đó những cạnh B1 trên đoạn này được tính FP. Hình thấy dòng xe nhiều làn và đèn chớp. Bằng chứng hiện có chưa cô lập đèn, phương tiện hay nền là nguyên nhân khiến YOLO bật. [Frame 10](http://127.0.0.1:8770/analysis?run=v119_collision_mvp&frame=10)

### 2.2 Kiểm onset, rearm và mẫu số

1. **Tín hiệu.** B0 lấy max confidence vùng sau NMS. B1 cần đủ cửa sổ năm frame và ít nhất ba frame vượt 0,27, dựa trên điểm cao nhất toàn cảnh. Một hộp sai vị trí cũng có thể bật hai nhánh. OR và AND kết hợp trạng thái ở cùng frame, trước bước tạo sự kiện.
2. **Sinh sự kiện.** `SceneAlerts` mở một cạnh tại frame đầu bật, ghi lần bật cuối, và đóng đợt sau `round(FPS)` frame tắt liên tiếp. Một đoạn tắt ngắn hơn vẫn chung đợt. Khoảng nghỉ xấp xỉ một giây phát và dùng số frame danh nghĩa, nên trên video VFR thời lượng PTS có thể lệch. Đợt được gom theo toàn cảnh dù vật thể hoặc vị trí gây tín hiệu thay đổi. Đây là hành vi hiện tại đã tái lập, có thể che một cạnh đúng impact.
3. **Matching.** Dùng PTS tương đối của MP4. ACCIDENT ghép cạnh mới từ impact đến impact + 0,5 giây. CADP ghép cạnh trên các frame 96–130, gồm hai đầu. FP gồm cạnh ở clip âm và cạnh thừa trong cửa sổ đã ghép. Cảnh báo ngoài cửa sổ ở clip dương thiếu nhãn nền nên ghi riêng. Số cạnh lặp trong cửa sổ bằng 0 ở các đối chứng. Cửa sổ ACCIDENT ngắn hơn khoảng nghỉ scene danh nghĩa, nên kết quả đó có giới hạn cấu trúc. Không có ca dương thiếu độ phủ cửa sổ trong 78 ca chấm. FPS camera CADP chưa xác minh.
4. **Phạm vi metric.** Precision dùng tập cảnh báo có thể chấm theo quy ước trên, còn Recall đo cạnh cảnh báo tại mốc. Báo sớm có lý có thể vẫn là FN detection. Không thể suy Precision triển khai từ 539,72 giây video âm và các khoảng dương chưa có nhãn nền. Không phát hiện lỗi cộng đếm trong replay hiện tại. Cần tiêu chí riêng cho cảnh báo theo dõi liên tục và nhận diện đúng mốc, với quy ước khóa trước khi đo.

**Vì sao 4-trong-5 có thêm TP.** Năm ca mới đều có cạnh 3-trong-5 được xếp sớm. 4-trong-5 dịch cạnh vào cửa sổ, ví dụ `mg6PLF8sHWw` từ 95 sang 96 và `HSDqCUHuz8Q` từ 62 sang 68 với impact 67. Hai ca mất TP do cạnh mới vượt biên cuối. `4gFiGGeTp5w` chuyển 29 sang 42, biên cuối 33. `651RQwxB3WA` chuyển 20 sang 21, biên cuối 20. Cùng prediction B0, vì vậy mức tăng TP chủ yếu phản ánh cách đặt cạnh theo thời gian.

**Vì sao AND có nhiều TP hơn OR.** Có 10 ca chỉ AND bắt, hai ca chỉ OR bắt và một ca cả hai bắt. Cả 10 ca chỉ AND bắt đều có một đợt OR mở từ trước và kéo qua mốc. Với `dmwcqNAuZcM`, OR mở từ 302 còn AND mở tại 325, đúng impact. Phép liên hợp thắt hẹp thời gian bật nên cạnh có thể dịch vào cửa sổ. Số TP cao hơn ở AND không tự xác nhận hai nhánh cùng nhận đúng cặp xe, vì AND không kiểm vị trí. Thử nghiệm v009 và v010 cho thấy tạo thêm cạnh cũng có chi phí. AND history tái xác nhận tăng 13 lên 17 TP và 16 lên 24 FP.

## 3. Điều B0 cho thấy ở ảnh và video

Checkpoint đang phục vụ audit là `b0_s960_v1` đã xác minh SHA, YOLOv8s ảnh đầu vào 960. Báo cáo chọn ngưỡng lưu **217 ảnh validation, 91 hộp dương và 126 ảnh âm**. Dự đoán có cache từ confidence 0,01. Dùng NMS IoU 0,7, tối đa 100 hộp, đối chiếu hộp một-một với nhãn ở IoU 0,5. P = TP/(TP+FP), R = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN). Đây là phép đo hộp ở ngưỡng cố định.

| Ngưỡng | TP / FP / FN hộp | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| 0,25 trong phép validation gốc | 64 / 43 / 27 | 59,81% | 70,33% | 64,65% |
| 0,27 đã khóa để inference | 64 / 39 / 27 | 62,14% | 70,33% | 65,98% |

Ngưỡng 0,27 được chọn trước holdout âm dưới điều kiện Recall ảnh tối thiểu 0,70. mAP50 ảnh của run là 68,60% theo lần đánh giá lại đã ghi. Mốc 70,64% mAP50 của Kaggle V11 thuộc run khác. [Hồ sơ ngưỡng](../outputs/training/b0_s960_v1/operating_point_v1/selection.json) · [Báo cáo validation gốc](evidence/2026-10-28-b0-s960-validation.json)

**Đúng frame impact ACCIDENT.** Trong 77 ca, 74 ca có ít nhất một hộp vượt 0,27 khớp bbox tác giả tại IoU ≥ 0,5, hai ca có hộp vượt ngưỡng mà không hộp nào đạt IoU này, một ca thiếu hộp vượt ngưỡng. CADP có nhãn các xe, cần protocol vùng riêng trước khi đưa vào phép đo IoU vùng B0. Trong 78 ca, B0 có score bật ở ít nhất một frame của cửa sổ, nhưng 77 ca thiếu cạnh B0 mới trong cửa sổ. B1 gốc giữ được TP duy nhất theo cạnh của B0. Hai ca B1 hoàn toàn không bật trong cửa sổ đều có B0 bật ít nhất một frame. Ảnh lệch vị trí chỉ chấm tại frame tác giả đã có bbox, thời điểm khác cần nhãn bổ sung.

**Phân phối và trùng nguồn.** Đối chiếu đúng release train của checkpoint cho thấy 77/77 ca ACCIDENT khớp cả ID nguồn và chỉ số frame impact với mẫu train. Đây là trùng frame nguồn theo provenance, JPEG có thể khác byte với frame giải mã. Trong clip âm, 10 TAD thuộc nguồn train, bốn thuộc validation, 17 không có tên trong split cụ thể này. Cả ba DETRAC thuộc nguồn train. So tên và nhóm YouTube phát hiện phần đã biết, chưa chứng minh camera và sự kiện khác nhau ở mọi nguồn. Audit v008 từng tìm hai cặp cùng sự kiện dù SHA và tên khác. Tác giả ACCIDENT cũng ghi nhận giao với CADP và TAD. Validation ảnh lấy một mốc impact, chọn mẫu âm rời và tính từng hộp; video giữ trước/sau impact, mật độ khung âm, chuỗi lặp và khoảng gián đoạn. Đây là hai phân phối quan sát và đơn vị chấm khác nhau. Chưa có cohort độc lập để lượng hóa tác động của từng nguồn hoặc của việc trùng frame. [Split đã dùng](../data/registries/b0_normal_expanded_v1_split.csv) · [Manifest development](../outputs/data_audits/v003_expanded_development/manifest.json) · [ACCIDENT, mục 3](https://arxiv.org/html/2604.09819v1#S3)

Hồ sơ holdout âm đã chấm trong lịch sử cho thêm một dấu hiệu lệch phân phối. Cùng checkpoint và ngưỡng 0,27, validation có **7/126** ảnh âm ra hộp, holdout TAD có **34/120** ảnh âm ra hộp, trong đó **24 ảnh** thuộc một cảnh. Đây là ảnh lấy mẫu từ bốn clip, chưa chứng minh độc lập camera. Đọc kết quả đã có, không mở lại dữ liệu holdout để chọn ngưỡng hoặc quy tỷ lệ ảnh thành FAR/giờ. [Hồ sơ holdout âm](../outputs/training/b0_s960_v1/operating_point_v1/holdout_report.json)

## 4. B2 độc lập và giới hạn theo cặp

B2 dùng YOLOv8n phát hiện phương tiện, ByteTrack nối quan sát, sau đó chọn cặp theo khoảng cách tâm, chồng hộp và hướng tiến gần. Điểm luật là tỷ lệ bốn điều kiện nhị phân, gồm chồng hộp, tiếp cận, thay đổi độ lớn vận tốc và đổi hướng. Các đại lượng gốc chuẩn hóa theo ảnh mỗi frame, phụ thuộc góc nhìn, phối cảnh, nhịp PTS và nhiễu bbox. ByteTrack cho ID theo clip. ID quan sát khác ID đối tượng gốc.

- **FP B2 gốc:** 37 cạnh, gồm 34 TAD và 3 DETRAC. Trong các cạnh có thể chồng nhóm, 37 có đổi tốc hoặc hướng, 30 có chồng hộp, 31 có tiếp cận, 17 có ít nhất một track không quá bốn quan sát và 4 có đoạn mất quan sát gần mốc. Trên clip âm, các dấu hiệu đó có thể đến từ xe đi sát, chiếu chồng theo góc camera, giao thông cắt ngang và nhảy hộp. Log hỗ trợ nhận biết những dấu hiệu này. Số ID switch thật và attribution từng FP cần GT danh tính và rà chuỗi.
- **FN B2 gốc:** 39 do đợt mở trước, 18 thiếu candidate, 7 có candidate chưa đạt điểm và 5 có điểm nhưng cặp chưa qua trạng thái. Trong 18 ca thiếu candidate, 10 ca có dưới hai track đồng thời và 8 ca từng có hai track đủ tuổi nhưng không sinh cặp. Dữ liệu ACCIDENT chỉ có vùng impact, vì vậy chưa thể nói hai track quan sát đó là hai xe va chạm.
- **FSM cặp:** ngưỡng cao 0,75, hai hit để xác nhận, ngưỡng thấp 0,25, rearm sau hai score thấp có quan sát. Track mất quan sát được xử lý riêng và trạng thái cặp có thể còn sống tới giới hạn expire. `B2.active` cần một cặp hiện có điểm cao trong trạng thái cooldown. Một đợt cao dài có thể tạo nhiều frame bật với ít cạnh scene. DETRAC đo được 1.602 frame bật và ba cạnh B2 trên ba clip âm.
- **Đối chứng hiện có:** B2 history tăng 9 lên 11 TP và giảm 37 xuống 35 FP. Đổi vận tốc sang nhịp PTS với cùng gate lịch sử giảm về 10 TP, giữ 35 FP. Điều kiện tiến gần rồi chồng hộp giảm tổng còn 28 FP nhưng tăng DETRAC từ 3 lên 4. Fusion theo vùng trong v010 giảm nhầm cặp khác vị trí theo fixture, vẫn có FP đúng vùng như TAD frame 220. Giữ B2 ở vai trò chẩn đoán và đối chứng.

[Log B2 v008](../outputs/shared_evaluations/v008_development_batch/false_alert_details.json) · [Đối chứng theo nguồn v010](../outputs/shared_evaluations/v010_development_batch/comparison.csv) · [Cặp B2 trùng vùng nhưng báo sai](http://127.0.0.1:8770/analysis?run=v119_collision_mvp&frame=220&evaluation=v010_development_batch&method=Fusion%20spatial%20additive)

## 5. Nền tảng nghiên cứu

Đã đọc lại workbook và nguồn sơ cấp. Các công trình giải những bài toán và dùng nhãn khác nhau. Kết quả anticipation, bất thường tổng quát, tracking, định vị thời gian và phát hiện cảnh báo được diễn giải theo protocol riêng của từng bài. Bảng đối chiếu đầy đủ trong [Literature review · Điều tra nguyên nhân và học theo cặp](../reference/LITERATURE_REVIEW.md#điều-tra-nguyên-nhân-và-học-theo-cặp-21112026).

| Vấn đề của DACN | Kết luận áp dụng |
| --- | --- |
| Định vị mốc và vùng CCTV | ACCIDENT tách mốc/interval và vùng. STTAD học đặc trưng không gian–thời gian với nhãn dày hơn. Dùng cấu trúc nhãn để thiết kế audit, giữ protocol cảnh báo khóa của DACN. |
| Xác minh xe tham gia | CADP cung cấp dạng nhãn đối tượng theo thời gian phù hợp để thử nối GT ID với tracker. Các bài quỹ đạo dùng vận tốc, hướng và khoảng cách để nhận biết xung đột, trong đó có near miss. Ghép quỹ đạo là bước xác minh thêm. |
| Học với nhãn thưa | MIL có thể học bất thường từ nhãn clip như nghiên cứu UCF-Crime. Mô hình đó trả điểm clip/đoạn và cần đánh giá riêng. Mốc impact và bbox vùng chưa đủ nhãn verifier cho từng cặp xe. |
| Mô hình chuỗi và quyết định cảnh báo | GRU/LSTM là kiến trúc học theo chuỗi. ActivityNet minh họa matching một-một với temporal IoU. EWMA từ NIST là đối chứng lọc điểm và cung cấp ngữ cảnh báo sai. Mỗi nguồn hỗ trợ một phần thiết kế. |

## 6. Sẵn sàng dữ liệu T0/B3

| Nguồn đã kiểm | Có thể dùng để làm gì ngay | Nhãn và điều kiện còn thiếu |
| --- | --- | --- |
| 77 ACCIDENT development | Có cache, bbox vùng, impact và loại va chạm. Dùng để rà candidate quanh impact. | Thiếu hai GT ID của xe và interval liên quan. Tất cả 77 frame impact đã dùng train B0. Không lấy cặp chồng vùng làm nhãn dương mặc định. |
| CADP 001407, một sự kiện | Nhãn đối tượng GT 0 và 2, Colliding 96–130. Ghép hình học cùng cache đạt 35/35 frame có candidate. | Kết quả vẫn là proxy IoU ≥ 0,5 để người rà kiểm danh tính. Cần nhiều sự kiện/camera để chia dương độc lập. |
| 31 TAD âm và ba DETRAC âm | Nhãn bình thường cấp clip, có thể gán negative cho cửa sổ ứng viên chỉ bên trong đoạn đã có nhãn âm. | Tập development đã được dùng để so cấu hình nhiều lần. Độ phủ âm dài và nhóm camera giới hạn. |
| Bốn chuỗi STTAD local | Có hộp ở một phần frame, dùng làm đối chiếu loại nhãn không gian. | Chưa có mốc/interval và cặp đã kiểm trên media đầy đủ. |
| Raw và holdout ngoài cohort | Manifest ghi 1.377 MP4 ACCIDENT đã có và lịch sử role/split. | Lượt này giữ test/holdout nguyên trạng. Các clip cùng nguồn và video chưa kiểm quyền/nhãn chưa phải dữ liệu verifier được duyệt. |

**Đếm cửa sổ trên cache thật.** Dùng `CausalWindows(8)` hiện có, giữ cặp liên tục và padding trái khi vừa xuất hiện, mất candidate thì làm lại lịch sử. Mỗi cửa sổ kết thúc ở một frame của một cặp. Các cửa sổ kề nhau chia sẻ nhiều frame.

| Nhóm | Cửa sổ ứng viên có thể tạo | Đủ 8 quan sát | Mức nhãn |
| --- | ---: | ---: | --- |
| Âm TAD | 8.265 | 2.690 | 24/31 clip có candidate. Nhãn âm cấp clip. |
| Âm DETRAC | 26.422 | 16.070 | 3/3 clip có candidate. Nhãn âm cấp clip đã rà. |
| 78 clip dương, toàn clip | 36.899 | 23.780 | 72/78 clip có candidate. Không quy nhãn cho mọi cặp. |
| 78 ca, giới hạn cửa sổ chấm | 2.232 | 1.218 | Cửa sổ chấm định vị mốc dùng để rà, không suy interval GT. |
| 77 frame impact ACCIDENT đúng mốc | 156 | 92 | 45/77 ca có candidate, 35/77 ca có ít nhất một cửa sổ đủ 8 quan sát. Thiếu danh tính xe tham gia. |
| Riêng cặp CADP được ghép IoU trong đoạn nhãn | 35 | 31 | Một sự kiện, cần kiểm map GT ID ↔ tracker ID. |

Hiện có **34.687 cửa sổ âm tiềm năng**, trong đó **18.760 đủ 8 quan sát**. **35 cửa sổ dương ứng viên** cùng từ một ca CADP. Số cửa sổ dương đã duyệt đầy đủ theo định danh cặp và sẵn sàng cấp release là 0. Vì chỉ có một nhóm sự kiện dương có nhãn đối tượng, chưa thể chia train, validation và test cho verifier mà cả ba tập đều có lớp dương từ nhóm độc lập. Số cửa sổ lớn không thay cho số camera hoặc sự kiện. Khoảng 85,7% cửa sổ âm đầy đủ đến từ ba DETRAC. Cần kiểm mất cân đối nguồn khi xây release. Gate `training_enabled=false` vẫn đúng. [Schema và gate](../src/temporal_training.py) · [Cửa sổ và kiến trúc](../src/temporal_verifiers.py)

**Tài nguyên.** `nvidia-smi` nhận diện GeForce RTX 3050 Ti Laptop, VRAM 4.096 MiB. Theo kích thước config, 20 đặc trưng và một mask, hidden 32, T0 có khoảng 737 tham số và GRU một tầng có khoảng 5.313. Batch 32 × 8 × 21 FP32 chiếm 21 KiB cho tensor đầu vào thô. Bộ nhớ thật còn có activation, optimizer và ngữ cảnh CUDA. Tái dùng feature offline thì CPU hoặc GPU này có khả năng đủ cho verifier nhỏ. Mức sử dụng VRAM cùng YOLO/ByteTrack và peak trong huấn luyện chưa được đo. Thiếu release đủ nhãn là nút thắt trước tiên. [Config](../configs/temporal_supervised_v1.json) · [Tài liệu GRU](https://docs.pytorch.org/docs/2.15/generated/torch.nn.GRU.html)

## 7. Quyết định và thứ tự triển khai

| Lựa chọn | Giá trị và rủi ro | Quyết định |
| --- | --- | --- |
| **A · B2 luật có căn cứ** | Dò được mất candidate, track và hiệu ứng FSM, không cần huấn luyện. Luật chuyển động chung dễ bắt near miss hoặc chồng ảnh. | Ưu tiên hiện tại là giữ làm đối chứng và rà lỗi theo cặp. Tạm dừng chỉnh ngưỡng liên tục. |
| **B · T0 MLP** | Baseline nhỏ, phù hợp so với luật trên cùng vector. Không dùng trực tiếp thứ tự nhiều frame, có thể học theo nguồn nếu mỏ âm lệch camera. | Ưu tiên thử nghiệm học máy khi có release nhãn cặp và mỗi split có cả hai lớp từ các nhóm tách biệt. |
| **C · B3/T1 GRU** | Có thể học diễn biến tiếp cận, tác động và phản ứng qua nhiều frame. Nguy cơ overfit các cửa sổ chồng nhau, sensitivity với gap và thay đổi FPS. | Chỉ thử khi T0 và luật dùng cùng candidate/feature đã được đánh giá, và lỗi còn lại cần thông tin chuỗi. |

1. **Khóa hai câu hỏi đo.** Giữ Event Precision, Recall, FAR và delay theo protocol hiện tại. Bổ sung báo cáo chẩn đoán riêng cho vùng đúng ở impact, xác nhận đúng cặp, cảnh báo sớm, tín hiệu bật qua mốc và đợt mở lại. Kiểm fixture biên PTS, rearm và cùng cảnh có hai cặp. Hoàn thành khi mỗi FN có cột tín hiệu, cạnh và matching cùng provenance. Rủi ro chính là đánh đồng cảnh báo sớm hợp lý với TP detection.
2. **Rà nhãn cặp trước khi chọn model.** Dùng CADP kiểm workflow nối GT ID với track ID trước, sau đó tìm nguồn công khai có thời điểm và các xe tham gia. Trên vài ca ACCIDENT có nhãn impact, rà xe tham gia và trạng thái nhìn thấy từ đoạn causal. Cặp không chắc chắn giữ `unknown`. Đếm số nhóm đủ nhãn, số ca thiếu candidate, tỷ lệ map hộp khớp và sai lệch giữa người rà. Các ngưỡng chấp nhận về độ phủ, độ nhất quán và số giờ âm cần khóa trước khi chạy thí nghiệm tiếp.
3. **Kiểm tổng quát hóa trước khi huấn luyện.** Khóa grouping theo camera/nguồn/sự kiện và rà trùng hình, kể cả giao CADP/TAD/ACCIDENT. Dùng đầy đủ thời lượng âm có nhãn để đo FAR. Giữ test độc lập, có cả ca dương và âm ở nhiều nguồn, chốt ngưỡng trên validation. Thành công là cải thiện FAR ở Recall tương đương hoặc tốt hơn trên cùng protocol, với số ca và giờ âm theo nguồn, hạn chế suy giảm nguồn và báo độ trễ. Báo mẫu số và độ bất định, đặc biệt khi nguồn có ít cảnh.
4. **T0 trước, B3 sau nếu cần.** So B2 luật → T0 → B3 với candidate, split, nhãn, mốc đánh giá và ngân sách xử lý chung. Báo cận trên Recall do candidate thiếu, sử dụng CPU/GPU và độ trễ thực. B3 chỉ đáng giữ nếu cải thiện độ chính xác theo sự kiện so với T0 trên kiểm tra khóa, trong giới hạn phần cứng.

Audit đọc cache và tạo CSV/JSON chẩn đoán theo resolver. Cả 53 kiểm thử liên quan tới evaluator, FSM, motion và gate temporal đều đạt. Các kết quả v008–v010 giữ nguyên.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B scripts/audit_event_root_causes.py --version vNNN_event_root_causes
```

Dùng số version audit chưa có nếu tái lập. Phát hiện chính được kiểm bằng dữ liệu từng frame, còn việc xác nhận độ đúng của từng cảnh báo sớm cần annotation theo vùng/xe liên tục.
