# Chất lượng dữ liệu, nguồn báo sai và cohort độc lập

**DACN · 21/11/2026 · Audit sau v011**

Ưu tiên hoàn thiện cohort độc lập và nhãn. B0 đã phát hộp sai trước khi qua FSM. Tracker vùng làm tăng số cảnh báo từ một số nguồn nhiễu. Cần đo B0 trên dữ liệu độc lập trước khi quyết định fine-tune. T0 có thêm bốn sự kiện được xác minh cặp, nhưng chưa đủ nhóm để huấn luyện.

## 1. Truy nguyên 24 FP trên TAD

Ở clip âm 20220620_acci-bg5, cả 24 cạnh đều có hộp B0 tại frame mà region FSM chuyển sang Confirmed. Hồ sơ từng cạnh lưu bbox, confidence, PTS, region ID, lịch sử chuyển trạng thái, track giao bbox và trạng thái FSM cặp B2. B2 bật toàn cảnh ở 20/24 frame. Cấu hình v011 theo vùng phát cạnh từ B0 và dùng B2 chỉ để đối chiếu trong audit này.

| Dấu hiệu quan sát | Số cạnh | Frame | Bằng chứng |
| --- | ---: | --- | --- |
| Nguồn đèn chớp bên lề phải | 12 | 42, 53, 143, 175, 208, 265, 290, 348 × 2, 384, 408, 435 | Tâm hộp nằm trong vùng đường kính 42 px trên ảnh 1.920 × 1.080. Không cạnh nào giao track xe ở IoU ≥ 0,30. Confidence trung vị 0,377. |
| Xe đi qua phần gần camera ở góc trái | 8 | 33, 67, 96, 123, 202, 217, 281, 443 | Bảy cạnh giao track xe ở IoU ≥ 0,30. Có xe chỉ hiện một phần sát mép ảnh. Confidence trung vị 0,612. |
| Xe ở làn gần khu vực đèn | 4 | 11, 72, 247, 268 | Cạnh 247 và 268 cùng track 326 với cạnh 217. Hai cạnh còn lại thiếu liên kết chắc chắn tới cùng xe. Confidence trung vị 0,480. |

**Ít nhất 13 cạnh lặp theo nguồn đã rà.** Nhóm đèn chớp có 11 cạnh lặp sau lần báo đầu. Với track 326, sáu ảnh đối chiếu và 52 quan sát liên tiếp từ frame 217 đến 268 cho thấy cùng chiếc xe, IoU liên tiếp thấp nhất 0,735. Các cạnh ở 217, 247 và 268 lần lượt mang region ID 16, 18 và 19, thêm hai cạnh lặp. Theo cách gom bảo thủ, còn tối đa 11 đợt giả phân biệt được, gồm nguồn đèn, một xe theo track 326 và mười cạnh chưa có đủ bằng chứng để nối thêm. Cách đếm này phục vụ audit. Evaluator lịch sử vẫn ghi 24 FP.

**Phân mảnh đã được xác minh, còn lỗi ID switch ByteTrack chưa được chứng minh.** Tại frame 348, hai vùng 22 và 24 cùng phát cạnh với IoU 0,639. Cơ chế gộp hiện xét hộp chưa gán, còn hai hộp đã gán vào hai vùng có thể cùng xác nhận. IoU liên tiếp của hộp, lấy trung vị theo từng region rồi gộp nhóm, khoảng 0,819 ở nguồn đèn và 0,903 ở hai nhóm xe. Hộp khá ổn định trong từng đoạn vẫn có thể bị tách qua pha chớp hoặc khi chiếc xe di chuyển giữa các vùng. Ảnh chỉ xác nhận hộp nằm ở đâu. Chưa thể cô lập đặc trưng ảnh nào làm mạng phát ra hộp.

[CSV 24 cạnh](../outputs/data_audits/v006_data_quality/tad_attribution.csv) · [JSON bbox, track và FSM](../outputs/data_audits/v006_data_quality/data_quality.json) · [Ảnh cạnh 01–12](../outputs/data_audits/v006_data_quality/tad_alerts_01_12.jpg) · [Ảnh cạnh 13–24](../outputs/data_audits/v006_data_quality/tad_alerts_13_24.jpg) · [Track 326](../outputs/data_audits/v006_data_quality/tad_track_326_identity.jpg)

Trên dashboard local, mở video từ [frame 217 · Track 326](http://127.0.0.1:8771/analysis?run=v119_collision_mvp&frame=217) hoặc [frame 348 · Hai vùng báo cùng lúc](http://127.0.0.1:8771/analysis?run=v119_collision_mvp&frame=348). Bảng audit lưu riêng các cạnh region-aware của v011.

## 2. B0 trước khi qua FSM

Đọc hộp B0 vượt ngưỡng vận hành 0,27. Với clip dương ACCIDENT, đối chiếu bbox tại đúng impact bằng IoU ≥ 0,5. Với clip âm, đếm ảnh và hộp sai trong phạm vi có nhãn.

| Mẫu | Mẫu số | Kết quả |
| --- | ---: | --- |
| Impact ACCIDENT development | 77 frame có bbox | 74 có hộp khớp, 2 có hộp vượt ngưỡng nhưng lệch theo IoU, 1 thiếu hộp vượt ngưỡng. Cả 77 frame nguồn đã có trong train B0. |
| CADP | 1 onset | Có nhãn xe tham gia. Thiếu bbox vùng B0 được duyệt để chấm IoU vùng. |
| TAD âm development | 31 clip, 11.457 frame | 19 clip có hộp sai, 1.001 frame ra 1.134 hộp. Clip điều tra đóng góp 236 frame và 290 hộp. |
| DETRAC âm development | 3 clip, 2.037 frame | 0 hộp vượt ngưỡng. Ba clip thuộc nguồn train B0. |
| Validation ảnh | 217 ảnh, 126 ảnh âm | F1 hộp 65,98% tại 0,27. Có 7/126 ảnh âm ra hộp. |
| Probe ảnh TAD âm đã chấm trong lịch sử | 120 ảnh từ 4 clip | 34/120 ảnh ra hộp. Mẫu này đo hộp theo ảnh, không có FAR theo giờ. |

Hai ca lệch vị trí tại impact có confidence tối đa 0,60 và 0,70. Ca thiếu hộp có điểm 0,17. Sáu ví dụ từ sáu clip TAD khác có hộp sai trên 0,91, bám vùng đèn mạnh, xe tải đi sát, xe trong mưa hoặc xe đang lưu thông bình thường. Mẫu minh họa được chọn theo điểm cao để nhìn dạng lỗi. Hộp sai thuộc tầng nhận diện ảnh. Số cạnh lặp thuộc tầng sinh sự kiện. Những frame impact trùng train chỉ có giá trị chẩn đoán.

[CSV lỗi tại impact](../outputs/data_audits/v006_data_quality/b0_impact_errors.csv) · [CSV hộp B0 trên âm](../outputs/data_audits/v006_data_quality/b0_negative_boxes.csv) · [Ảnh B0](../outputs/data_audits/v006_data_quality/b0_frame_examples.jpg)

## 3. Cohort độc lập và provenance

Đối chiếu registry split B0, provenance release local, CSV trong bundle Kaggle local, registry temporal, các hồ sơ holdout/probe và SHA của inference lịch sử. Kiểm tên nguồn, nhóm bản cắt, frame trong release, SHA MP4 và dấu vết ảnh đã trích.

| Nguồn | Kiểm kê | Tình trạng |
| --- | --- | --- |
| ACCIDENT | 1.377 MP4 local | 1.328 có dấu vết sử dụng hoặc bảo lưu theo nhóm. 9 không có SHA trong download receipt hiện tại, giữ cách ly. 40 qua lọc provenance ban đầu. |
| ACCIDENT · sàng ảnh mù | 40 ứng viên, 1.671 frame tham chiếu | Phát hiện 9 clip từng trích ảnh, 7 trong số đó có frame trùng pixel. Bốn clip có cờ giống ứng viên khác nằm trong nhóm chín clip trên. Còn 31 ứng viên chưa có cờ ở phép sàng. |
| TAD normal | 49 MP4, gồm 44 author-train và 5 author-test | Đều có vai trò cũ, đã dùng hoặc đã bảo lưu. Chưa có âm mới qua lọc. |
| UA-DETRAC | 100 chuỗi, 140.131 JPG trong ZIP local | Ba chuỗi đã dùng. Còn 97 chuỗi dự trữ khoảng 92,1 phút theo 25 FPS, nhãn va chạm chưa xác minh. Có một cặp cảnh tương đồng ở phép sàng mù. |
| CADP, STTAD | Một sự kiện CADP đã dùng, bốn chuỗi STTAD local | CADP hiện có ở development. STTAD thiếu độ phủ media/annotation temporal đã đối chiếu. |

Phép sàng mù dùng tương quan ảnh xám 64×40, có bản lật, ngưỡng rà 0,93. Tiến trình chỉ lưu fingerprint và điểm, không chạy detector hay xuất hình của shortlist. Phép kiểm có thể bỏ sót bản cắt, watermark mới, cùng camera khác ánh sáng hoặc góc nhìn. **31 clip dương là shortlist**, gồm 21 author-test ở cả hai split và 10 thuộc test của một split. **Cohort đã duyệt là 0 dương / 0 âm.** Đặc biệt, nhãn tracking của DETRAC không xác nhận video âm toàn đoạn.

[CSV provenance](../outputs/data_audits/v006_data_quality/video_provenance.csv) · [Shortlist dương](../outputs/data_audits/v006_data_quality/independent_cohort_draft.json) · [Kiểm trùng ACCIDENT](../outputs/data_audits/v006_data_quality/blind_similarity.json) · [Dự trữ UA-DETRAC](../outputs/data_audits/v006_data_quality/detrac_reserve.csv)

### Cách khóa cohort

1. Tách bốn vai trò theo nhóm camera, nguồn và sự kiện. Train học trọng số. Validation chọn checkpoint/ngưỡng. Development điều tra lỗi. Independent test dùng để kiểm lựa chọn đã khóa.
2. Rà danh tính nguồn từ mốc/tài liệu tác giả, SHA, fingerprint, vị trí camera và các bản cắt. Giữ toàn bộ bản cắt hoặc re-upload cùng sự kiện trong một nhóm. Ưu tiên rà nhóm ACCIDENT test/test, kiểm mốc và bbox. Clip chưa phân giải trùng giữ cách ly.
3. Rà toàn bộ clip âm được chọn từ ZIP local. Bổ sung âm CCTV đêm/mưa và cao tốc tương đồng với nguồn dương. Ghi thời lượng đã rà, camera, timestamp, nhãn uncertain, điều kiện dùng media và fingerprint. Khóa manifest trước khi chạy model.
4. Giữ evaluator hiện tại. Báo hộp B0 tại impact, Event Precision/Recall, FAR, delay và candidate coverage theo nguồn. Dùng tổng giờ âm đã rà để tính FAR và ước lượng sai số theo nhóm camera/clip. Chọn ngưỡng trên validation/development tài liệu đã định, giữ điểm test cho lần kiểm đã khóa.

| Nguồn nếu cần bổ sung | Giá trị và điều kiện dùng |
| --- | --- |
| [ACCIDENT · paper tác giả](https://arxiv.org/html/2604.09819v1) | Có mốc và bbox vùng thực. Điều khoản annotation/mã khác quyền media nguồn. Tác giả báo giao với CADP/TAD. Rà quyền từng media và khử trùng trước khi cấp cohort. |
| [UA-DETRAC · paper tác giả](https://www.albany.edu/faculty/mchang2/files/2020_01_CVIU_DETRAC.pdf) | CCTV đa camera, bbox và track. Ưu tiên ZIP local, bổ sung nhãn âm toàn clip. Giấy phép cụ thể của bản ZIP local chưa xác minh để chia sẻ. |
| [TADBench](https://github.com/UnicomAI/UnicomBenchmark/tree/main/TADBench) | Có video normal/collision. Kiểm archive, điều khoản media và phạm vi nhãn phát hành trước khi dùng. |
| [STTAD · repo tác giả](https://github.com/ZTR02/STTAD) | Dạng nhãn bbox theo thời gian. Kiểm media, độ phủ nhãn và quyền của phần phát hành. |
| [AI City 2021 · Track 4](https://www.aicitychallenge.org/2021-data-and-evaluation/) | Tham chiếu CCTV dài và protocol anomaly. Kiểm loại anomaly cụ thể, quyền truy cập và annotation. Bỏ qua nguồn chỉ cấp riêng nếu không có bản đủ điều kiện. |

## 4. Nhãn B2 và readiness của T0

Rà thêm tám ca ACCIDENT development trên ảnh trước, tại và sau impact. Bốn ca được xác minh cặp tại endpoint tác giả. Bốn ca còn lại giữ uncertain do xe nhỏ, che khuất hoặc thiếu bằng chứng phân biệt hai xe. Hai clip N6zJ2inqJn0 và L334aqEJxys có cùng bố cục đường, biển và góc máy nên được ghi chung nhóm camera. Ca V0iWmOFca7w giữ dấu vết cùng sự kiện với bản cắt đã loại ở v008.

| Chỉ số | Kết quả |
| --- | ---: |
| Hàng đợi | 82 mục |
| Sự kiện verified | 7 · một CADP, sáu ACCIDENT development |
| Uncertain / đề xuất bị loại | 74 / 1 |
| Endpoint dương verified / đủ 8 quan sát | 41 / 32 |
| Sự kiện có cửa sổ đủ 8 quan sát | 2 · CADP có 31 cửa sổ, một ACCIDENT có 1 |
| Có bất kỳ candidate tại onset | 46/78 = 58,97% |
| Sự kiện duyệt vào train / validation / test | 0 / 0 / 0 |

Trong 32 ca thiếu candidate, 16 dưới hai track, một có track nhưng thiếu lịch sử, 15 có đủ track tuổi tối thiểu mà selector không tạo cặp. 46/78 là coverage của *bất kỳ* candidate nào. Bảy ca được xác minh tập trung vào gợi ý dễ rà và đã có candidate. Cần rà cả ca thiếu candidate mới ước lượng được độ phủ cặp thật.

**Quy mô đề xuất cho pilot T0** là ít nhất 60 sự kiện dương theo nhóm, khoảng 30 train, 15 validation, 15 test. Phủ ít nhất 10 góc camera và nhiều tình huống, gồm đâm đuôi, cắt ngang, đêm/mưa, che khuất, xe dừng hoặc đi sát trong âm. Mỗi split có hai lớp và có âm ghép miền. Đây là mốc thực dụng để tìm lỗi pilot. Test 15 sự kiện còn ít, nên cần mở rộng sự kiện và vài giờ âm đã rà trước khi tuyên bố hiệu quả triển khai. So cùng candidate và protocol với B2 luật, đếm theo sự kiện thay vì cửa sổ tương quan.

[Quyết định rà v2](../data/reviews/b2_pair_visual_review_v2.json) · [Hàng đợi v007](../outputs/data_audits/v007_b2_pair_readiness/pair_review.json) · [Ảnh rà phần 1](../outputs/data_audits/v007_b2_pair_readiness/accident_pair_review_1.jpg) · [Ảnh rà phần 2](../outputs/data_audits/v007_b2_pair_readiness/accident_pair_review_2.jpg)

## 5. So sánh bốn hướng

| Hướng | Căn cứ và dữ liệu cần | Chi phí và rủi ro | Tiêu chí giữ |
| --- | --- | --- | --- |
| **A · Cải thiện dữ liệu B0 rồi cân nhắc fine-tune** | B0 có hộp sai điểm cao trên nhiều clip. Cần cohort độc lập và hard negatives được duyệt, cùng bbox impact tách nguồn. | Audit và gán nhãn chủ yếu CPU/thời gian rà. Fine-tune detector cần GPU nhiều hơn các hướng còn lại. Rò frame và lệch camera làm điểm sai lệch. | Sau phép đo B0 khóa, giữ mô hình mới nếu giảm hộp sai và FAR ở Recall tương đương, có kết quả theo nguồn. |
| **B · Region tracking chống trùng** | v011 khôi phục 15 TP thời gian, bốn khớp bbox impact. Clip điều tra có ít nhất 13 cạnh lặp. Cần nhãn nguồn nhiễu/định danh vùng để thử chống trùng. | Có thể replay hộp trên CPU. Gom quá mạnh có thể che sự kiện thật liền kề. | Giảm cạnh lặp và FAR, bảo toàn hai sự kiện thật ở vùng riêng trên cohort khóa. |
| **C · T0** | Có 7 ca cặp verified. Cần thêm sự kiện và đo đúng coverage cặp thật trước verifier. | MLP nhỏ có thể chạy CPU từ cache. Sinh tracking và rà nhãn tốn nhiều hơn. Nhiều cửa sổ cùng camera dễ gây overfit. | Vượt B2 luật ở cùng nhóm và candidate, cùng Recall tối thiểu đã chốt. |
| **D · Fusion sau khi kiểm từng nhánh** | v010 tăng FAR so với B1. Một cặp đúng vùng vẫn có thể báo sai. Cần nhãn vùng, cặp và mốc trên cùng video. | Hai detector tăng chi phí GPU và độ trễ. Lỗi hai nhánh có thể cùng củng cố một vùng sai. | Có thêm ca đúng vùng/cặp và đạt giới hạn FAR. Kiểm các ca thiếu track và sai vùng. |

**Ưu tiên A ở phần dữ liệu và đo độc lập, rồi B ở các mẫu lặp đã xác minh.** Mở rộng nhãn cặp song song để chuẩn bị C. Giữ D làm đối chứng trong khi còn thiếu kiểm chứng cho từng nhánh. [Literature review](../reference/LITERATURE_REVIEW.md)

## 6. Tái lập và kiểm tra

- Cấp version audit mới qua storage resolver. Chạy `scripts/audit_development_data_quality.py --version <version>` để đọc cache và xuất bảng TAD, B0, provenance. Tiếp đó chạy `scripts/screen_independent_video_duplicates.py --audit <version>`, rồi thêm `--write-draft` để nối metadata tác giả hoặc `--detrac-only` để kiểm ZIP âm. Các lệnh từ chối ghi đè đầu ra tương ứng.
- Dùng `scripts/prepare_b2_pair_review.py --version <version-khác> --decisions data/reviews/b2_pair_visual_review_v2.json` để kiểm cặp đã rà bằng hash media/cache/ảnh đối chiếu và xác nhận cặp thực sự có trong cache từng frame.
- Đã chạy 32 unit test cho evaluator, region events, precision replay và temporal inventory. Đã đối chiếu hash v011, số lượng ở CSV/JSON, tái tạo cùng nội dung cohort nháp, kiểm từ chối ghi đè và xác minh ảnh bằng chứng cùng cặp đã duyệt.
