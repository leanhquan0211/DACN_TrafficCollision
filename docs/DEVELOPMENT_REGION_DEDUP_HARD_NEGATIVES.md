# Đối chứng chống báo lặp và rà hard negatives

## Quyết định

**Bác bỏ cả hai cấu hình dedup đã thử.** Cả hai giảm báo sai trên tập âm nhưng toàn bộ mức giảm đến từ một clip TAD. Cả hai loại nhầm một cảnh báo đã khớp vùng impact. Giữ kết quả này làm chẩn đoán development. **Ưu tiên hoàn thiện tập hard negatives và validation tách camera trước một thử nghiệm B0.**

## Protocol khóa trước replay

Replay đúng 112 video v011, gồm 78 ca dương và 34 clip âm. Kiểm SHA của từng signal cache, checkpoint B0 và evaluator. Ngưỡng B0 giữ 0,27. Tái tạo cảnh báo SceneAlerts B1 và dữ liệu từng region rồi đối chiếu với snapshot v011 trước khi áp một trong hai cấu hình dưới đây. Đầu vào cho dedup chỉ gồm bbox, PTS và lịch sử track đã quan sát tới cạnh mới; nhãn impact chỉ dùng lúc chấm. [Protocol khóa](../configs/development_region_dedup_v1.json)

- **Theo vùng.** Bỏ cạnh mới khi IoU đạt 0,50 với cả vùng đầu và cuối của nhóm, trong 4 giây kể từ cạnh gần nhất. Hai tập track quan sát được mà loại trừ nhau thì giữ cả hai cạnh. Mốc 4 giây có căn cứ từ nhịp báo lặp quanh đèn bên lề ở v006; kiểm ảnh hưởng của clip này bằng leave-one-out.
- **Theo vùng và track.** Giữ luật trên và thử thêm một liên kết khi cùng đúng một track quan sát được ở hai đầu, IoU giữa vùng và track đạt 0,30, track có box ở mọi frame giữa hai mốc và IoU giữa các box liên tiếp ≥ 0,20. Nối tối đa 2,25 giây để bao phủ ví dụ xe có track 326 bị tách region qua 52 frame. ID chỉ là bằng chứng bổ trợ. [ByteTrack](https://arxiv.org/abs/2110.06864)
- Cả hai chỉ bỏ cạnh thông báo; giữ trạng thái region và điểm kết thúc gốc. Điều kiện nhận gồm giảm báo lặp, giảm FP/giờ trên âm, cải thiện ít nhất hai clip âm, vẫn cải thiện sau khi bỏ từng clip âm, giữ TP thời gian và đúng vùng, qua fixture hai vùng độc lập. Bác bỏ nếu trượt một điều kiện; lượt này dừng sau đúng hai cấu hình. V012 dừng trước chấm vì kiểm baseline nhầm trường giải thích của báo cáo với trường evaluator; v013 sửa kiểm schema và chạy cùng protocol, thông số giữ nguyên.

## Kết quả v013

| Cấu hình | TP / FP / FN | Precision | Recall | F1 | FP âm | FP/giờ âm | Cạnh lặp trong khoảng dương | Khớp vùng | Delay trung vị |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SceneAlerts B1 | 6 / 33 / 72 | 15,38% | 7,69% | 10,26% | 33 | 220,11 | 0 | 5 | 54 ms |
| Region-aware v011 | 21 / 74 / 57 | 22,11% | 26,92% | 24,28% | 68 | 453,57 | 6 | 9 | 100 ms |
| Dedup theo vùng | 20 / 65 / 58 | 23,53% | 25,64% | 24,54% | 60 | 400,20 | 5 | 8 | 150 ms |
| Dedup theo vùng và track | 19 / 63 / 59 | 23,17% | 24,36% | 23,75% | 58 | 386,86 | 5 | 8 | 100 ms |

FP chung bằng FP trên clip âm cộng cảnh báo lặp trong cửa sổ dương. FP/giờ dùng **539,72 giây âm theo PTS**. Delay chỉ tính trên TP. Tập development có giao với dữ liệu đã dùng cho B0. Kết quả chỉ dùng so sánh có kiểm soát trên cache. [Bảng từng dataset](../outputs/shared_evaluations/v013_region_dedup/comparison.csv) · [Kết quả từng ca và điều kiện đạt](../outputs/shared_evaluations/v013_region_dedup/development_report.json)

- **FP âm.** Bỏ 8 hoặc 10 cảnh báo, tương đương 11,8% hoặc 14,7% của 68 FP. Cả hai chỉ cải thiện `20220620_acci-bg5` (24 → 16 hoặc 14). Cả hai giảm trong 33/34 lượt leave-one-out. Bỏ clip này thì mọi cấu hình region đều còn 44 FP, cùng **304,75 FP/giờ**. Không xác nhận được tác dụng trên nhiều camera. [Leave-one-out](../outputs/shared_evaluations/v013_region_dedup/negative_leave_one_out.csv)
- **Bỏ cạnh và vùng thật.** Hai cấu hình bỏ lần lượt 39 và 60 cạnh trên toàn bộ clip. Cạnh đúng vùng ở frame 74 của `_FjROQyb1C8_1_00` có IoU 0,815 tại impact nhưng bị gộp vào nhóm khởi phát từ frame 4. Cạnh frame 84 vốn là cảnh báo lặp lên thành TP thời gian; region đó thiếu quan sát tại impact. Vì vậy số cạnh lặp giảm 6 → 5 dù không suppress trực tiếp cạnh nào mang nhãn duplicate trước replay. Cả hai mất TP thời gian của `4gFiGGeTp5w_0_00`. Cấu hình có track mất thêm TP của `CkI203kbHQ8_11_00` khi nối frame 17 về frame 7 qua track 2. [Cạnh bị bỏ và bằng chứng](../outputs/shared_evaluations/v013_region_dedup/suppressed_edges.csv)
- **Truy nguyên.** Ở clip TAD trên, nối bằng bbox loại tám lần báo từ khu vực đèn. Gắn track nối thêm frame 247 và 268 qua track 326 với cạnh đầu ở 217. Đèn và xe là hai nguồn nhiễu khác nhau theo ảnh và lịch sử track. Trace có lịch sử bbox, ID, score, gap, IoU và lý do giữ/bỏ. Các cạnh còn lại đều có box B0 vượt ngưỡng ở lúc xác nhận region; vì vậy B0 phát tín hiệu sai và FSM có thể nhân thêm cạnh. Chưa đủ căn cứ gán mọi cạnh còn lại cho một trong hai tầng hay coi chúng là những nguồn nhiễu độc lập. [Trace đầy đủ](../outputs/shared_evaluations/v013_region_dedup/edge_trace.jsonl) · [Rà hình ảnh v006](DATA_QUALITY_INDEPENDENT_EVAL.md#1-truy-nguyên-24-fp-trên-tad)
- **Fixture.** Kiểm hai sự kiện gần nhau theo thời gian nhưng khác vùng, trường hợp đồng thời, track liên tục nối region phân mảnh, track mất quan sát và track khác ID. Mỗi clip dương của cohort này chỉ có một sự kiện được gắn nhãn. Bằng chứng giữ nhiều sự kiện cùng clip hiện chỉ đến từ fixture.

## Hard negatives TAD · v010

Kiểm kê **1.134 bbox, 1.001 frame, 19/31 clip** âm TAD. Profile lưu confidence theo ba khoảng, thời điểm đầu/cuối và đợt cách nhau trên 0,5 giây theo từng clip. Nhóm camera và kiểu nhiễu được gắn ở frame đã xem, chưa áp nhãn đó cho mọi bbox cùng clip. Hai clip tạo 561/1.134 bbox. Để giới hạn mẫu gần trùng và nguồn quá tập trung, chỉ giữ frame điểm cao nhất còn hợp lệ của mỗi clip. [Profile tất cả clip có FP](../outputs/data_audits/v010_tad_hard_negatives/box_profile.csv)

Đối chiếu source-frame với các split, provenance release local và metadata bundle Kaggle. Một clip có vai trò validation được giữ lại ngoài review; hai frame trùng source-frame bị bỏ ở bước chọn. Đối chiếu thêm pixel đã giải mã với **1.030 ảnh TAD train/val local**; 17 frame chọn không trùng pixel trong phạm vi ảnh đó. Tương quan ảnh xám với validation dùng để ghi ứng viên gần nhất, chưa chứng minh độc lập camera.

Đã xem đủ 17 ảnh cùng hai frame lân cận. **12 frame được xác nhận âm trong phạm vi quan sát**, gồm 3 xe đi sát, 3 đường ướt, 3 xe sát mép/mờ, 2 chói đèn và 1 xe tải lưu thông. Còn 5 uncertain vì che khuất, sương/chói hoặc bối cảnh sự cố bên lề. Trong 12 frame đã rà, 10 thuộc clip đã có ảnh train lịch sử; toàn bộ đều đến từ development. Hồ sơ giữ vị trí nguồn, PTS, SHA video/pixel, score, bbox, note và nhóm camera tạm theo hình ảnh. `training_rows=0`. [Manifest](../outputs/data_audits/v010_tad_hard_negatives/hard_negatives_manifest.json) · [CSV](../outputs/data_audits/v010_tad_hard_negatives/hard_negatives.csv) · [Ảnh có ngữ cảnh](../outputs/data_audits/v010_tad_hard_negatives/review_01.jpg)

## Thử nghiệm B0 có đối chứng khi đủ điều kiện

1. Dùng pool 12 frame để lập mẫu quy trình và xác định kiểu lỗi. Mở rộng trong tập được phép, rà toàn ảnh và gom theo camera/sự kiện trước khi chia. Các mẫu đã mining và nhóm camera của chúng nằm ngoài validation mới. Kiểm lại trace nguồn, frame gần trùng, bao phủ ngày/đêm/mưa và nhóm đường. Giữ cohort cách ly ngoài bước này.
2. Chốt hai arm cùng checkpoint khởi điểm, data gốc, cơ cấu dương/âm, số ảnh thêm, seed và recipe. Arm A thêm âm đã rà lấy mẫu phân tầng; arm B thêm hard negatives đã rà, giới hạn theo camera. Giữ B0 hiện tại ở 0,27 làm đối chứng. Đây là mining offline dựa trên lỗi quan sát, mượn ý tưởng ưu tiên mẫu khó từ OHEM. [OHEM, CVPR 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/Shrivastava_Training_Region-Based_Object_CVPR_2016_paper.html)
3. Chốt validation video tách camera/sự kiện có impact bbox và đủ phút âm đã rà. Đo FP bbox/phút tại 0,27 và Recall bbox tại IoU 0,50. Đi tiếp khi FP giảm trên nhiều camera, kết quả không phụ thuộc một clip và Recall không giảm trên cùng validation. Dừng nếu tăng FN, thiếu nhóm đối chứng hoặc không đủ thời lượng âm để diễn giải kết quả. Theo dõi event metrics riêng, cùng evaluator hiện hành. Mới chuẩn bị review pool; chưa đủ điều kiện chạy thử nghiệm này.

## Tái lập

Chạy fixture bằng `python -m unittest discover -s tests -p 'test_region_dedup.py'`. Cấp version artifact mới trước khi chạy `scripts/evaluate_region_dedup.py --version <version>`. Chạy `scripts/prepare_tad_hard_negatives.py --version <version-audit>` để dựng gallery, rồi dùng `--finalize data/reviews/tad_hard_negative_visual_v1.json` khi candidate SHA khớp và `--profile` để lập bảng thời gian/confidence. Việc chọn ảnh dùng cache có sẵn; checkpoint và evaluator giữ nguyên.

Đã chạy đạt 36 unit test của dedup, region events, evaluator và precision replay. Đã kiểm hash nguồn v011, checkpoint, evaluator, trace và bằng chứng ảnh. Kiểm lại cả 68 cặp so sánh leave-one-out và trạng thái `training_rows=0` của manifest.
