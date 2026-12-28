# Kịch bản báo cáo/demo: từ B1/B2 đến E3, E4 và hướng scene-level

**Trạng thái: DỰ THẢO CHỜ NGƯỜI DÙNG DUYỆT.** Đây là kịch bản nội dung và lời trình bày, chưa phải bộ slide/PDF mới.

- Mốc đầu: bản báo cáo 14 slide khi **B0 V11 đã train/đo, B1 đã chẩn đoán, B2 chưa hoàn chỉnh, T0/B3 chưa triển khai**.
- Cấu trúc đề xuất: **30 slide chính + 5 phụ lục**. Thời lượng tham khảo 25–35 phút, chưa phải thời lượng đã diễn tập.
- Phần kể chuyện chính tập trung **new226** theo yêu cầu hiện tại. Không thay protocol, split, nhãn hoặc phạm vi mục tiêu đánh giá đã khóa.
- Mỗi phương pháp được giải thích theo: **làm gì → dữ liệu/nhãn → làm bằng cách nào → kết quả → khác gì và quan hệ với phương án trước**.
- Biểu đồ thực nghiệm phải ghi tập dữ liệu, chỉ số, đơn vị, ngưỡng/phạm vi và nguồn. Đồ thị minh họa nguyên lý phải được đánh dấu là minh họa.
- Demo chỉ phát ảnh/clip bằng chứng đã có. Không mở train, inference hoặc decode hàng loạt trên laptop để trình bày.
- Số liệu thí nghiệm mới nhất dùng trong bản nháp: 10/12/2026. Biên soạn kịch bản: 24/12/2026.

## Hai điểm phải thống nhất trước khi dựng sơ đồ

1. **Không cộng trực tiếp điểm luật B2 vào hai Fusion E3 đã khóa.** Primary dùng B1 + B3-GRU; Secondary dùng tín hiệu ngoại hình B0/B1 + T0-last. Không phải lấy T0 và T1 ghép với nhau. Phần detector xe, tracker, candidate và các đặc trưng chuyển động vẫn cung cấp đầu vào cho T0/GRU. Nhiều đặc trưng liên quan đến cùng bốn dấu hiệu B2, nhưng điểm cộng bốn luật không phải một thành phần cộng thêm của hai Fusion này. Mã generic có thể chạy cấu hình khác; phát biểu này áp dụng cho hai lựa chọn E3 đã khóa.
2. **Scene-level không phải E4d đổi tên.** E4d kết hợp E4a/b/c trong pipeline cặp xe. Scene-level là hướng nghiên cứu tiếp nối sau E4 ban đầu; v126 đánh giá nhánh mới, v127 thử kết hợp spatial/context. Fusion v127 khác Fusion ngoại hình/chuyển động của E3 và không dùng project B0 làm đầu vào.

## Mạch trình bày

| Cụm slide | Nội dung |
|---|---|
| 01–03 | Tên đề tài, tiến độ trước/hiện tại, sơ đồ và cách đọc B/T/E |
| 04–06 | B1, nguyên lý k-of-N/EMA và kết quả chẩn đoán |
| 07–09 | B2, căn cứ đặt luật, kết quả và demo bằng chứng cũ |
| 10–16 | Nhãn/dữ liệu cặp xe, từng model T0/B3, kết quả và E0–E3 |
| 17–19 | Fusion E3, evaluator, new226 và kết quả sự kiện |
| 20–25 | Lý do mở E4, dữ liệu, E4a/b/c/d và B0 retrain riêng |
| 26–30 | Hướng scene-level, train/kiểm chứng, v126/v127 và kết luận |
| 31–35 | Phụ lục: nguồn dữ liệu, bảng số, Fusion, benchmark và asset demo |

---

## Slide 01 — Tên đề tài

**Mục tiêu:** giới thiệu bài toán và giới hạn nội dung buổi báo cáo.

**Nội dung lên slide:**

- Phát hiện và cảnh báo va chạm giao thông từ video CCTV.
- Báo cáo công việc sau mốc B0 V11 và chẩn đoán B1/B2 ban đầu.
- Từ lọc tín hiệu, phân tích cặp xe đến E4 và hướng scene-level.

**Hình/biểu đồ:** ảnh CCTV nguồn đã có, chú thích rõ là ảnh minh họa; không dùng ảnh tạo sinh làm bằng chứng dự đoán đúng.

**Lời trình bày:**

> Đề tài hướng đến phát cảnh báo đúng thời điểm va chạm trong video CCTV. Lần báo cáo trước mới có B0 ảnh và chẩn đoán ban đầu của B1, còn B2 chưa hoàn chỉnh. Hôm nay em trình bày các công việc từ mốc đó: hoàn thiện chuyển động, học cặp xe, đánh giá sự kiện, các thử nghiệm E4 và hướng nghiên cứu tiếp nối.

**Quan hệ/câu chuyển:** mở đầu; không lấy E3 cuối làm mốc báo cáo trước. “Trước hết, ta đã đi từ đâu đến đâu?”

**Nguồn:** [bản báo cáo trước](SLIDE_TIEN_DO_DACN.pdf), [nhật ký](../WORKLOG.md).

---

## Slide 02 — Tiến độ trước và hiện tại

**Mục tiêu:** cho thấy phần công việc mới trước khi đi vào thuật toán.

**Nội dung lên slide:**

| Thành phần | Lần báo cáo trước | Hiện tại |
|---|---|---|
| B0 | Đã train/đo ảnh | Giữ baseline; có đối chứng retrain riêng |
| B1 | Chẩn đoán tín hiệu | Có tích hợp vào pipeline/Fusion |
| B2 | Chưa hoàn chỉnh | Có baseline, dữ liệu và đánh giá lỗi |
| T0/B3 | Chưa triển khai | Có bốn phương án, huấn luyện và ablation |
| Đánh giá | Thiếu benchmark sự kiện đầy đủ | Có evaluator, Fusion, các bộ đối chứng và kết quả |
| Nghiên cứu tiếp | Chưa có | E4a–d, scene-level v126/v127 |

**Số cần nhắc:** B0 V11 cũ đạt 70,64% mAP50 ảnh validation. Không dùng nó để so trực tiếp với F1 sự kiện hiện tại.

**Hình/biểu đồ:** bảng “trước/hiện tại”; không tạo phần trăm hoàn thành tùy ý.

**Lời trình bày:**

> Thay đổi lớn không chỉ là thêm một model. Chúng ta đã xây dữ liệu có nhãn cặp xe, cách chấm cảnh báo theo thời điểm, mô hình học chuyển động và các đối chứng. Sau đó còn phát hiện giới hạn ở track/candidate và thử một nhánh nhìn cảnh. Những trang sau sẽ chỉ rõ phần nào nối tiếp và phần nào là phương án song song.

**Quan hệ/câu chuyển:** tổng quan tiến độ. “Các khối này liên hệ với nhau như thế nào?”

**Nguồn:** [báo cáo cũ](SLIDE_TIEN_DO_DACN.pdf), [E4 ban đầu](../outputs/shared_evaluations/v053_e4_locked_context_final/final_comparison_report.json), [kết quả v126](../outputs/shared_evaluations/v126_feature_clock_repair_and_evaluation/kaggle_outputs/results/study/final/final_report.json).

---

## Slide 03 — Sơ đồ hoạt động và cách đọc B/T/E

**Mục tiêu:** tránh hiểu B0 → B1 → B2 → T0 → B3 là một chuỗi bắt buộc.

**Sơ đồ đề xuất:**

~~~mermaid
flowchart LR
    V[Video CCTV] --> A[B0: detector accident]
    A --> B[B1: lọc theo thời gian]
    V --> D[Detector xe + ByteTrack]
    D --> X[Candidate và đặc trưng cặp xe]
    X --> R[B2: điểm luật đối chứng]
    X --> M[T0-last: điểm MLP]
    X --> G[B3 / T1: điểm GRU]
    B --> F0[Primary E3: B1 + GRU]
    G --> F0
    A --> APP[Tín hiệu ngoại hình B0/B1]
    B --> APP
    APP --> F3[Secondary E3: ngoại hình + T0-last]
    M --> F3
~~~

**Chú giải:** B là baseline; T là nhóm temporal; B3/T1 là hai tên lịch sử của họ GRU; E là đợt thí nghiệm. T0-agg/TimeAware là các lựa chọn chuyển động khác, không nhét tất cả vào sơ đồ chính. Nhánh scene-level để trong khung “nghiên cứu tiếp nối”, giải thích ở slide 26.

**Lời trình bày:**

> Có hai nhánh: ngoại hình và chuyển động. B1 đứng sau B0. Trong chuyển động, luật B2, MLP và GRU là các lựa chọn ở bước ra điểm. Hai Fusion được chọn kết hợp ngoại hình với một model chuyển động. Chúng không lấy T0 cộng với GRU, cũng không cộng thêm điểm bốn luật B2.

**Quan hệ/câu chuyển:** đây là sơ đồ song song/kết hợp. “Ta bắt đầu bằng B1, phần còn dở từ lần trước.”

**Nguồn:** [config Fusion](../configs/final_fusion_system_v1.json), [worker chọn nguồn điểm](../scripts/kaggle_final_eval_worker.py), [đặc trưng/model](../src/temporal_verifiers.py).

---

## Slide 04 — B1: làm tín hiệu B0 ổn định hơn

**Làm gì/cách làm:** lọc chuỗi điểm B0 để giảm bật/tắt thoáng qua; không train một mạng mới.

**Dữ liệu/nhãn:** chẩn đoán B1 cũ có 12 chuỗi/4.845 frame từ CADP, UA-DETRAC và TAD normal. Dùng B0 s960 đã khóa, không mặc nhiên là checkpoint V11. Đoạn ON là tín hiệu, chưa phải sự kiện được xác nhận.

**Nội dung lên slide:**

- Một frame giống tai nạn chưa đủ tin.
- B1 kiểm sự ổn định qua nhiều frame bằng k-of-N hoặc EMA.
- Nếu B0 nhận sai liên tục, B1 vẫn có thể nhận sai.

**Hình:** chuỗi điểm nhấp nháy → hộp B1. Nếu tự dựng trace phải ghi “minh họa nguyên lý”.

**Lời trình bày:**

> B0 xử lý từng ảnh nên điểm có thể tăng đột ngột vì ánh sáng hoặc xe chồng lên nhau. B1 hỏi thêm rằng tín hiệu đó có bền không. Đây là bước xử lý sau B0, không có huấn luyện trọng số mới. Ta thử hai cách lọc, rồi kiểm kết quả bằng dữ liệu chẩn đoán.

**Quan hệ/câu chuyển:** nối tiếp B0. “Hai bộ lọc ra quyết định khác nhau thế nào?”

**Nguồn:** [cấu hình B1](../configs/b1_causal_diagnostics_v1.json), [bản báo cáo trước](SLIDE_TIEN_DO_DACN.pdf).

---

## Slide 05 — B1: k-of-N và EMA

**Nội dung/cách làm:**

- **3-of-5:** ít nhất 3/5 frame gần nhất vượt ngưỡng; không bắt buộc liên tiếp.
- Ví dụ 0–1–0–1–1 có ba phiếu → bật. Cấu hình chẩn đoán đợi đủ 5 frame.
- **EMA:** s(t) = α × p(t) + (1−α) × s(t−1).
- α lớn phản ứng nhanh; α nhỏ mượt hơn nhưng có thể chậm.

**Dữ liệu minh họa:** α=0,3, s(0)=0. Nếu p(1)=0,8 thì s(1)=0,24. Nếu p(2)=0,8 thì s(2)=0,408; nếu p(2)=0 thì s(2)=0,168. Ngưỡng 0,27 thuộc cấu hình chẩn đoán đang nói, không áp cho mọi lượt lịch sử.

**Biểu đồ:** hai panel: cửa sổ 5 phiếu và đồ thị điểm thô/EMA minh họa. Không nhận ví dụ này là trace thực nghiệm.

**Lời trình bày:**

> K-of-N đếm phiếu có hoặc không, còn EMA giữ mức mạnh/yếu của điểm rồi trộn với lịch sử. Một điểm cao đơn lẻ có thể bị giảm ảnh hưởng; điểm cao kéo dài sẽ làm EMA tăng. Hai cách đều có đánh đổi giữa ổn định và phản ứng nhanh. Năm frame cũng không tương đương cùng số giây trên mọi FPS.

**Quan hệ/câu chuyển:** hai lựa chọn lọc, không bắt buộc nối cả hai. “Dữ liệu thật cho thấy điều gì?”

**Nguồn:** [B1 diagnostics](../configs/b1_causal_diagnostics_v1.json), [NIST EWMA](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc314.htm).

---

## Slide 06 — B1: kết quả chẩn đoán

**Kết quả cần hiển thị:**

| Phương án | Số đoạn ON trên cùng 1.296 frame âm |
|---|---:|
| B0 thô | 31 |
| B1 3-of-5 | 11 |
| B1 EMA | 13 |

**Biểu đồ:** cột bắt đầu từ 0; trục Y ghi “số đoạn ON”; tiêu đề ghi subset 1.296 frame âm. Không đổi tên trục thành TP/FP hoặc F1.

**Lời trình bày:**

> Bộ lọc làm tín hiệu bớt chớp trên subset âm. Nhưng từ biểu đồ này chưa thể kết luận giảm báo sai sự kiện ở Recall tương đương: ta còn phải đo bỏ sót và độ trễ. Nếu tín hiệu sai tồn tại lâu, lọc thời gian đơn giản chưa đủ. Vì vậy ta kiểm thêm thông tin chuyển động.

**Quan hệ/câu chuyển:** bổ sung sau B0; chưa chứng minh thắng tổng thể. “Thay vì chỉ nhìn giống tai nạn, ta xem xe chuyển động thế nào.”

**Nguồn:** [slide trước](SLIDE_TIEN_DO_DACN.pdf), [phạm vi chẩn đoán](../configs/b1_causal_diagnostics_v1.json).

---

## Slide 07 — B2: detector xe, tracking và cặp phương tiện

**Làm gì/cách làm:** YOLO tìm phương tiện → ByteTrack gán ID tạm → tạo cặp → tính khoảng cách, overlap, tiếp cận, đổi tốc và đổi hướng → áp luật.

**Dữ liệu:** development B2 cũ có 112 video: 77 ACCIDENT, 1 CADP, 31 TAD âm, 3 UA âm. Đây không phải new226. Detector xe dùng pretrained COCO, khác detector accident của B0.

**Hình:** minh họa hai ID A/B qua ba thời điểm hoặc ảnh track đã có; không ghi km/h vì chưa hiệu chuẩn camera.

**Lời trình bày:**

> B2 dùng một detector khác vai trò với B0: nó tìm xe để theo dõi. Từ vị trí qua các frame, ta tạo bộ số mô tả tương tác của cặp xe. Luật dùng các dấu hiệu này để phát nghi vấn. Về kiến trúc, đây là nhánh song song với B0/B1; phần theo dõi và đặc trưng sẽ được dùng lại khi thử MLP và GRU.

**Quan hệ/câu chuyển:** nhánh chuyển động song song. “Các luật do chúng ta đặt cụ thể là gì?”

**Nguồn:** [báo cáo B2](B2_BASELINE_FINAL.md), [config](../configs/b2_motion_v2.json), [code đặc trưng](../src/motion_features.py).

---

## Slide 08 — B2: bốn dấu hiệu và điểm luật

**Cách làm:**

| Dấu hiệu | Điều kiện trong cấu hình cũ | Điểm |
|---|---|---:|
| Overlap | IoU > 0 | 0,25 |
| Tiếp cận | Mức tiếp cận ≥ 0,001/frame chuẩn hóa | 0,25 |
| Đổi tốc độ | Độ lớn biến đổi ≥ 0,002 | 0,25 |
| Đổi hướng | Góc đổi ≥ 0,35 rad, khoảng 20° | 0,25 |

**Gate đầu vào:** track đủ tuổi; cặp gần theo khoảng cách chuẩn hóa 0,12 hoặc có overlap; có tiếp cận hoặc overlap.

**Baseline FSM cũ:** high=0,75, xác nhận 2 frame. Không gán ngưỡng này cho mọi worker hoặc bảng chấm cửa sổ khác.

**Biểu đồ:** 3/4 dấu hiệu đúng → điểm 0,75. Ghi “điểm nghi vấn”, không ghi “75% xác suất va chạm”.

**Lời trình bày:**

> Ý tưởng dựa trên phân tích xung đột quỹ đạo. Nhưng các ngưỡng và trọng số bằng nhau là heuristic cụ thể của đồ án, chưa phải ngưỡng vật lý hoặc tối ưu được chứng minh. Điểm 0,75 chỉ là ba dấu hiệu đúng. Xe rẽ hoặc đi sát bình thường cũng có thể thỏa nhiều dấu hiệu, nên phải kiểm bằng dữ liệu.

**Quan hệ/câu chuyển:** B2 đặt luật trước; T0/B3 sẽ học cách phối hợp đặc trưng. “B2 chạy video thật tốt đến đâu?”

**Nguồn:** [config chuyển động](../configs/b2_motion_v2.json), [FSM](../configs/alert_fsm_v2.json), [code](../src/motion_features.py), [nghiên cứu quỹ đạo tham khảo](https://arxiv.org/abs/2208.06461).

---

## Slide 09 — B2: kết quả và demo lỗi

**Kết quả trên 112 video development:**

| Biến thể | TP | FP | FN | F1 % |
|---|---:|---:|---:|---:|
| B2 cũ | 9 | 37 | 69 | 14,52 |
| PTS v1 | 27 | 753 | 51 | 6,29 |
| PTS v2 | 4 | 46 | 74 | 6,25 |

**Biểu đồ:** bảng số và cột F1 cùng tập; không chỉ trình bày Recall tăng ở PTS v1 mà bỏ 753 FP.

**Lời trình bày:**

> B2 đã chạy được về kỹ thuật, nhưng chất lượng cảnh báo còn thấp. Một biến thể bắt được thêm nhưng cũng làm báo sai tăng mạnh. Có cặp đúng tại impact chưa bảo đảm phát đúng cảnh báo. Điều đó dẫn đến câu hỏi: nếu giữ đầu vào chuyển động nhưng thay luật bằng mô hình học, kết quả sẽ ra sao?

**Demo tùy chọn:** phát clip B2 frozen DETRAC báo sai hoặc clip PTS v1 CADP đã xuất. Giới thiệu đúng phiên bản, không gọi là kết quả v126/v127. Asset ở phụ lục 35.

**Quan hệ/câu chuyển:** chuyển sang learned verifier, chưa bỏ detector/tracker. “Muốn học, trước hết phải có đáp án đúng.”

**Nguồn:** [B2 baseline](B2_BASELINE_FINAL.md).

---

## Slide 10 — Dữ liệu cặp xe và phần rà nhãn thủ công

**Làm gì:** tạo một mẫu gồm lịch sử ngắn của đúng một cặp xe và nhãn ở mốc đang xét.

**Dữ liệu E3 dùng chung:**

- 461 cửa sổ train từ 115 video: 97 ACCIDENT, 14 TAD normal, 3 UA, 1 CADP.
- 135 cửa sổ validation từ 44 video: 33 ACCIDENT, 11 TAD normal.
- Có nhãn tác giả, pseudo-label và review; không gom tất cả thành human gold.

**Vì sao cần rà:** vùng accident không tự cho track ID đúng. Phải kiểm cặp, mốc impact và âm khó. Mẫu 28 cặp đã rà có 19 khớp, 8 cần sửa cặp, 1 không hợp lệ.

**Hình:** video → nhãn mốc/vùng → đề xuất cặp → rà/sửa → cửa sổ đặc trưng.

**Lời trình bày:**

> Nhãn vùng tai nạn chỉ giúp khoanh vùng, còn tracker có thể chọn nhầm hai xe. Vì vậy cần rà các ca khó và sửa cặp hoặc mốc sai. Ta tận dụng nhãn công khai, không vẽ lại toàn bộ từ đầu, nhưng cũng không xem nhãn tự sinh là luôn đúng. Bốn model sau dùng chung release này.

**Quan hệ/câu chuyển:** dữ liệu chung cho các đối chứng song song. “Phương án đơn giản nhất chỉ đọc trạng thái cuối.”

**Nguồn:** [dữ liệu E3](../outputs/data_audits/v026_hardneg_release/temporal_data.json), [audit nhãn](../outputs/data_audits/v022_human_review_audit/human_review_audit_report.json).

---

## Slide 11 — T0-last: MLP đọc trạng thái cuối

**Làm gì/cách làm:** đưa vector 21 giá trị ở bước cuối vào MLP; mạng học cách phối hợp đặc trưng thay cho cộng đều bốn luật.

**Dữ liệu:** cùng E3 461 train/135 validation windows. Vector cuối có chuyển động đã tính từ quá khứ; không phải ảnh đơn lẻ như B0.

**Kết quả cần hiển thị:** trung bình 3 seed trên validation cửa sổ: P=52,36%, R=60,21%, F1 tại ngưỡng điểm 0,5 là 56,00%, PR-AUC=57,00%.

**Hình:** vector 21 ô → MLP → điểm cặp; ghi rõ metric cửa sổ.

**Lời trình bày:**

> T0-last kiểm xem có thật sự cần một mạng nhớ cả chuỗi không. Nó chỉ nhận bộ số ở bước cuối, nhưng các số như tốc độ đã được tính từ frame trước. Model học trọng số quyết định, thay cho luật bằng tay. Điểm validation này chấm mẫu cặp đã chuẩn bị, chưa phải chạy toàn video.

**Quan hệ/câu chuyển:** thay thế luật ở bước ra điểm; không nhận kết luận luật B2 làm đáp án. “Nếu thêm bản tóm tắt quá khứ thì sao?”

**Nguồn:** [model/feature](../src/temporal_verifiers.py), [kết quả E3](../outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/experiment.json).

---

## Slide 12 — T0-agg: MLP đọc bản tóm tắt quá khứ

**Làm gì/cách làm:** 13 biến × 5 thống kê gồm giá trị cuối, mean, min, max, delta đầu–cuối; thêm tỷ lệ quan sát hợp lệ và thời lượng → 67 giá trị → MLP.

**Khác T0-last:** dùng nhiều thông tin quá khứ hơn. Không đưa nguyên chuỗi từng bước vào mạng, nhưng vẫn giữ một phần thông tin đầu–cuối; không gọi là bỏ hoàn toàn thứ tự.

**Dữ liệu/kết quả:** cùng E3; mean 3 seed: P=66,93%, R=78,49%, F1=72,23%, PR-AUC=74,84%.

**Biểu đồ:** F1 T0-last 56,00% và T0-agg 72,23%, cùng validation cửa sổ, trục 0–100%.

**Lời trình bày:**

> T0-agg thêm lịch sử mà chưa dùng mạng hồi tiếp. Kết quả tốt hơn T0-last trên phép đo này cho thấy thông tin tổng hợp có ích. Nhưng bản tóm tắt vẫn không thể hiện toàn bộ diễn biến từng bước như chuỗi nguyên. Đây là đối chứng cần giữ để biết GRU có thực sự cần thiết không.

**Quan hệ/câu chuyển:** biến thể cùng họ MLP, đổi cách biểu diễn đầu vào. “Để mạng đọc cả diễn biến, ta dùng GRU.”

**Nguồn:** [cách tổng hợp thực tế](../src/pair_temporal_dataset.py), [kết quả E3](../outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/experiment.json).

---

## Slide 13 — B3-GRU / T1: đọc chuỗi có thứ tự

**Làm gì/cách làm:** đưa chuỗi 8 bước × 21 giá trị vào GRU một chiều, chỉ đọc hiện tại/quá khứ; trạng thái nhớ được xây trong cửa sổ đang xét.

**Khác T0-agg:** nhận từng bước thay vì bản tóm tắt. Vẫn phụ thuộc đủ track/candidate và đúng cặp.

**Dữ liệu/kết quả:** cùng E3; mean 3 seed: P=72,42%, R=73,12%, F1=72,70%, PR-AUC=78,27%. PR-AUC khi shuffle thứ tự là 74,23%.

**Biểu đồ:** chuỗi → GRU → điểm; cột ordered/shuffled trên cùng validation, trục 0–100%.

**Lời trình bày:**

> GRU có thể học trình tự tiến gần rồi biến đổi chuyển động, thay vì chỉ nhận cực trị và trung bình. Thí nghiệm xáo thứ tự làm PR-AUC giảm, ủng hộ vai trò thứ tự trên validation này. Nhưng F1 chỉ nhỉnh hơn T0-agg, không phải thắng lớn mọi chỉ số. Mất track thì GRU vẫn có thể thiếu đầu vào.

**Quan hệ/câu chuyển:** đối chứng song song với MLP. “Khoảng thời gian giữa các bước có luôn giống nhau không?”

**Nguồn:** [GRU một chiều](../src/temporal_verifiers.py), [kết quả E3](../outputs/baselines/05_b3_gru/v003_hardneg_nearmiss/experiment.json).

---

## Slide 14 — B3-TimeAware: xét khoảng thời gian thực

**Làm gì/cách làm:** bổ sung dt và chuyển động theo thời gian trình chiếu; cửa sổ mặc định khoảng 0,40 giây, tối đa 16 bước × 14 giá trị. Gap dài phải xử lý thiếu lịch sử, không giả quan sát.

**Khác GRU thường:** số frame như nhau nhưng cách nhau ít/nhiều thời gian có thể mang ý nghĩa khác. Không báo chuyển vị ảnh/giây thành m/s ngoài đường.

**Dữ liệu/kết quả:** cùng E3; mean 3 seed: P=77,70%, R=70,97%, F1=73,84%, PR-AUC=76,73%.

**Hình:** hai timeline cùng số mẫu nhưng độ dài thời gian khác nhau; ghi đây là minh họa.

**Lời trình bày:**

> Tám frame ở 5 FPS khác tám frame ở 25 FPS. TimeAware đưa thời gian giữa quan sát vào đặc trưng. Kết quả ở ngưỡng đang xét có Precision và F1 cao hơn GRU thường, nhưng Recall thấp hơn và PR-AUC cũng thấp hơn. Vì vậy tên TimeAware không mặc nhiên có nghĩa luôn tốt hơn.

**Quan hệ/câu chuyển:** biến thể GRU, không là khối bắt buộc chạy sau GRU thường. “Đặt bốn model lên cùng bảng.”

**Nguồn:** [cửa sổ thời gian](../src/time_aware_windows.py), [kết quả E3](../outputs/baselines/05_b3_gru/v003_hardneg_nearmiss/experiment.json).

---

## Slide 15 — So sánh T0/B3 trên cùng validation E3

**Dữ liệu:** 135 validation windows. Các tỷ lệ là trung bình 3 seed; P/R/F1 tại ngưỡng điểm 0,5, không phải ngưỡng mục tiêu F1=50%.

| Phương án | P % | R % | F1 cửa sổ % | PR-AUC % |
|---|---:|---:|---:|---:|
| T0-last | 52,36 | 60,21 | 56,00 | 57,00 |
| T0-agg | 66,93 | 78,49 | 72,23 | 74,84 |
| B3-GRU | 72,42 | 73,12 | 72,70 | 78,27 |
| B3-TimeAware | 77,70 | 70,97 | 73,84 | 76,73 |

**Biểu đồ:** cột nhóm P/R/F1, PR-AUC ở panel riêng; trục 0–100%, chú thích mean 3 seed. Không lẫn cửa sổ với new226.

**Lời trình bày:**

> T0-agg là đối chứng quan trọng: thêm tổng hợp quá khứ đã giúp nhiều. GRU có PR-AUC cao nhất; TimeAware có F1 cao hơn tại ngưỡng 0,5. Không có một model thắng mọi tiêu chí. Việc các model này được train qua dữ liệu và nhãn khác nhau theo thời gian chính là nội dung các mốc E0–E3.

**Quan hệ/câu chuyển:** so các lựa chọn song song. “E là các đợt thí nghiệm, không phải model đứng sau B3.”

**Nguồn:** [kết quả E3](../outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/experiment.json).

---

## Slide 16 — E0 → E3: thay dữ liệu và nhãn để kiểm giả thuyết

| Đợt | Thay đổi chính | Train/val windows | Tổng |
|---|---|---:|---:|
| E0 | Pilot ban đầu | 315/99 | 414 |
| E1 | Nhãn đã rà/sửa cặp và mốc | 320/101 | 421 |
| E2 | Thêm âm trước impact | 345/108 | 453 |
| E3 | Thêm âm khó/near-miss | 461/135 | 596 |

**Biểu đồ:** cột chồng train/val theo E0–E3; trục Y là số cửa sổ. Không nối điểm F1 khác nhãn/split thành đường tăng trưởng một biến.

**Lời trình bày:**

> Chữ E chỉ đợt thực nghiệm trên các phương pháp đã giới thiệu. Mẫu âm trước impact giúp tránh báo mọi chuyển động chuẩn bị thành tai nạn. Âm gần va chạm giúp kiểm trường hợp giống nhưng không phải va chạm. Những mẫu mining vẫn có thể là nhãn yếu; tăng số cửa sổ không tương đương tăng cùng số sự kiện độc lập.

**Quan hệ/câu chuyển:** thay thiết lập thí nghiệm, không nối thêm mạng. “Sau khi có điểm hai nhánh, ta kết hợp thế nào?”

**Nguồn:** [nhật ký](../WORKLOG.md), [chỉ mục số liệu cũ](../dacn-slidev-presentation/data/slides_metrics.json).

---

## Slide 17 — Fusion E3 và vai trò còn lại của B2

**Nội dung lên slide:**

- **Primary:** B1 bật → giữ điểm B3-GRU → ngưỡng 0,60 → confirmation/dedup.
- **Secondary:** tín hiệu ngoại hình B0/B1 + điểm T0-last → logistic → ngưỡng 0,70 → quyết định sự kiện.
- Không cộng điểm bốn luật B2 vào hai công thức đã chọn.
- Track/candidate/feature vẫn nuôi nhánh chuyển động.

**Hình:** hai công thức riêng; không vẽ T0 và GRU là hai đầu vào bắt buộc của cùng một Fusion. Phân biệt khối “B2 rule_score đối chứng” với nền theo dõi/chọn cặp dùng chung.

**Lời trình bày:**

> Điểm luật B2 không đi vào hai Fusion E3 đã khóa. Tuy nhiên, phần phát hiện và theo dõi vẫn được dùng để tạo đầu vào MLP hoặc GRU. Primary chọn GRU đi với B1; Secondary chọn T0-last đi với ngoại hình. Vì vậy câu “chỉ lấy T0 và T1” còn thiếu nhánh B0/B1 và dễ bị hiểu nhầm là ghép hai model chuyển động với nhau.

**Quan hệ/câu chuyển:** kết hợp nhánh theo cấu hình; không có chuỗi B2 score → T0 → GRU. “Đầu ra phải được chấm theo sự kiện.”

**Nguồn:** [config đã khóa](../configs/final_fusion_system_v1.json), [nguồn điểm trong worker](../scripts/kaggle_final_eval_worker.py), [công thức](../src/fusion_verifier.py).

---

## Slide 18 — Tập new226 và cách chấm sự kiện

**Dữ liệu:** bộ đánh giá do dự án ghép, gồm 217 ACCIDENT dương + 7 TAD normal + 2 UA-DETRAC. Không phải một dataset nguồn công khai mới hoặc tập validation.

**Cách chấm:** cảnh báo khớp đầu trong [impact, impact+0,50s] là TP; sự kiện không được khớp là FN. FP gồm cảnh báo sai trên video âm và lặp bị tính phạt. Ngoài vùng nhãn clip dương có thể unknown/preexisting, không mặc định mọi cảnh báo ngoài cửa sổ là FP.

**Biểu đồ:** thành phần 217/7/2, timeline +0,50s và sơ đồ “train học → validation chọn → khóa → evaluation chấm”.

**Lời trình bày:**

> New226 là một đề kiểm tra được tập hợp từ nhiều nguồn, không phải dữ liệu dùng để cập nhật trọng số. F1 ở đây chấm cả quá trình phát cảnh báo, khác phân loại một cửa sổ đã có sẵn cặp. FP/giờ dùng 237,24 giây video âm của bộ này. Bộ đã được mở qua nhiều vòng, nên không gọi lại là test mới chưa từng xem.

**Quan hệ/câu chuyển:** evaluator chung, không phải model. “Mang E3 sang bộ này cho kết quả gì?”

**Nguồn:** [kết quả và phạm vi v053](../outputs/shared_evaluations/v053_e4_locked_context_final/final_comparison_report.json), [evaluator](../src/expanded_event_evaluator.py).

---

## Slide 19 — E3 trên new226: khoảng cách với phát triển

| Profile E3 đóng băng chạy lại | TP | FP | FN | P % | R % | Strict F1 % |
|---|---:|---:|---:|---:|---:|---:|
| Primary | 37 | 64 | 180 | 36,63 | 17,05 | 23,27 |
| Secondary | 47 | 62 | 170 | 43,12 | 21,66 | 28,83 |

**Biểu đồ:** hai cột F1 trên new226, trục 0–100%. Nếu nhắc development 43,59%/42,11% thì đặt panel khác, ghi rõ tập 75 video dùng hiệu chuẩn.

**Lời trình bày:**

> Model đã học được dấu hiệu trên cửa sổ, nhưng chạy toàn video vẫn bỏ sót nhiều. Một phần lỗi ở track/candidate trước classifier; một phần ở ngưỡng và cách mở cảnh báo. Vì thế F1 cửa sổ trên 70% không chuyển thành F1 sự kiện trên 70%. Đây là căn cứ mở E4 để kiểm các yếu tố, thay vì chỉ train lâu hơn.

**Quan hệ/câu chuyển:** kết quả toàn pipeline, khác metric cửa sổ. “E4 đặt ra các câu hỏi gì?”

**Nguồn:** [E3 replay/new226](../outputs/shared_evaluations/v053_e4_locked_context_final/final_comparison_report.json), [development E3](../outputs/shared_evaluations/v025_e3_event_calibration_fusion/e3_event_calibration_fusion_report.json).

---

## Slide 20 — Vì sao chuyển sang E4?

**Nội dung lên slide:**

- Temporal data còn nhỏ; nhiều cửa sổ cùng nguồn, âm khó còn hạn chế.
- Trước đó loại nhiều ACCIDENT từng dùng train B0 khỏi temporal training.
- Train chung giữa các phương pháp được phép nếu ranh giới train/validation/test và nguồn được quản lý đúng.
- Cần kiểm riêng dữ liệu, candidate và quyết định sự kiện.

**Hình:** ba nguyên nhân “dữ liệu/candidate/decision” → E4a/E4b/E4c → kết hợp E4d. Không vẽ E4 như một mạng sau GRU.

**Lời trình bày:**

> E4 được mở vì cả dữ liệu lẫn các khâu chạy toàn hệ thống còn giới hạn. Dùng cùng nguồn train cho B0 và GRU không tự là leakage; vấn đề là đưa nguồn đánh giá vào học hoặc tinh chỉnh. E4 tận dụng train hợp lệ rộng hơn, rồi tách thử lọc cặp và cách phát cảnh báo. Những thay đổi phải có control, không sửa kết quả E3 cũ.

**Quan hệ/câu chuyển:** chương thí nghiệm có kiểm soát yếu tố. “Dữ liệu E4 thực sự có bao nhiêu?”

**Nguồn:** [thiết kế/thực thi E4](../outputs/shared_evaluations/v053_e4_locked_context_final/final_comparison_report.json), [quyết định trong nhật ký](../WORKLOG.md).

---

## Slide 21 — E4: dữ liệu mở rộng và quyết định về UA-DETRAC

**Dữ liệu cần hiển thị:**

- Manifest ban đầu: 731 train = 720 ACCIDENT + 10 TAD + 1 CADP; 139 validation = 129 ACCIDENT + 10 TAD.
- Release temporal: 1.184 train/268 validation windows, 556 video có record.
- Đã xem 1.024 frame mẫu từ 8 chuỗi UA mới; không thấy va chạm/hậu va chạm trong mẫu.
- Không chứng nhận được camera development độc lập → 0 UA train/validation; giữ 2 chuỗi new226, 6 chuỗi còn lại không dùng development; 32 chuỗi bảo vệ giữ loại trừ.

**Hình:** video và windows ở hai tầng riêng; screening mẫu → audit camera → quyết định không dùng UA development.

**Lời trình bày:**

> Tìm được video bình thường chưa có nghĩa được phép đưa ngay vào train. Cần xét camera và nguồn đã dùng ở đâu. Đồng thời số video không bằng số cửa sổ. Đây là release E4 temporal ban đầu, không phải dữ liệu 726/134 của nhánh scene-level giới thiệu sau.

**Quan hệ/câu chuyển:** dữ liệu chung cho E4 ban đầu. “Giữ họ model, chỉ mở dữ liệu: E4a.”

**Nguồn:** [v053](../outputs/shared_evaluations/v053_e4_locked_context_final/final_comparison_report.json), [scope và screening](../outputs/shared_evaluations/v126_feature_clock_repair_and_evaluation/dataset_and_screening_scope_summary.json).

---

## Slide 22 — E4a: mở dữ liệu, giữ họ kiến trúc

**Làm gì/cách làm:** train lại T0-last, T0-agg, GRU, TimeAware trên release mở rộng với recipe đối chứng. Có control sửa nguồn riêng, không gộp mọi chênh lệch với E3 cũ vào tác dụng dữ liệu.

| Primary trên new226 | TP | FP | FN | F1 % |
|---|---:|---:|---:|---:|
| E3 source-repaired control | 31 | 65 | 186 | 19,81 |
| E4a | 32 | 71 | 185 | 20,00 |

**Biểu đồ:** F1 control/E4a trên trục 0–100% kèm TP/FP/FN. Không cắt trục 19–20% để tạo cảm giác bứt phá.

**Lời trình bày:**

> E4a kiểm tác động mở dữ liệu trên cùng họ phương pháp. Control sửa nguồn giúp tránh gán nhầm lợi ích nguồn cho số lượng dữ liệu. Kết quả thay đổi nhỏ, chưa có bước nhảy chất lượng. Ta tiếp tục kiểm xem có phải nhiều candidate nhiễu đang đi vào temporal scoring hay không.

**Quan hệ/câu chuyển:** đề xuất cải tiến ở dữ liệu; mức hiệu quả phải đọc từ phép đo. “Tiếp theo là E4b.”

**Nguồn:** [bảng kết quả E4](../outputs/shared_evaluations/v053_e4_locked_context_final/final_comparison_report.json).

---

## Slide 23 — E4b: lọc cặp trước temporal scoring

**Làm gì/cách làm:** thử persistence, độ gần và approach-rate trên nền model E4a; chọn cấu hình bằng validation. Không nói mọi điều kiện persistence thử đều được chọn hoặc đều mạnh hơn.

| Primary trên new226 | TP | FP | FN | F1 % |
|---|---:|---:|---:|---:|
| E4a | 32 | 71 | 185 | 20,00 |
| E4b | 31 | 60 | 186 | 20,13 |

**Biểu đồ:** TP/FP/FN của hai cấu hình, cùng metric và tập; không chỉ vẽ FP.

**Lời trình bày:**

> Lọc chặt có thể bỏ cặp nhiễu nhưng cũng làm mất cặp thật khi xe nhỏ hoặc bị che. Phép đo này giảm 11 FP và mất 1 TP, F1 chỉ tăng nhẹ. Đây là một đánh đổi, chưa thể gọi là đã giải quyết báo sai.

**Quan hệ/câu chuyển:** kiểm riêng candidate trên nền E4a. “Còn cơ chế xác nhận và chống lặp?”

**Nguồn:** [v053](../outputs/shared_evaluations/v053_e4_locked_context_final/final_comparison_report.json).

---

## Slide 24 — E4c/E4d: quyết định sự kiện và kết hợp

**Làm gì/cách làm:** E4c kiểm xác nhận, persistence, dedup/cooldown trên nền E4a; E4d kết hợp E4a+b+c.

| Kết quả new226 | TP | FP | FN | F1 % |
|---|---:|---:|---:|---:|
| E4c, Primary cố định | 32 | 71 | 185 | 20,00 |
| E4d, Primary cố định | 31 | 60 | 186 | 20,13 |
| Final Primary v053, hiệu chuẩn Fusion riêng | 39 | 73 | 178 | 23,71 |
| Final Secondary v053, hiệu chuẩn Fusion riêng | 47 | 63 | 170 | 28,75 |

**Hình:** E4a → hai nhánh kiểm E4b/E4c → E4d; dòng calibration Final tách riêng.

**Lời trình bày:**

> Ở cấu hình được chọn, E4c không đổi số đếm so E4a, còn E4d có cùng số đếm với E4b. Báo cáo v053 còn các dòng Final đã hiệu chuẩn Fusion riêng, nên không gọi chúng là cùng dòng E4d hoặc quy cả phần thay đổi cho train. Đây là kết thúc chuỗi E4 ban đầu; scene-level chưa nằm trong E4d.

**Quan hệ/câu chuyển:** kết hợp các yếu tố, rồi calibration riêng. “Một factor khác được kiểm cho B0.”

**Nguồn:** [v053](../outputs/shared_evaluations/v053_e4_locked_context_final/final_comparison_report.json).

---

## Slide 25 — B0 hard-negative retrain: factor riêng

**Dữ liệu/cách làm:** matched control và nhánh bổ sung âm khó, giữ run B0 lịch sử. Nguồn đi qua governance của thí nghiệm; không nhận mọi nguồn đã sàng lọc là camera độc lập tuyệt đối.

| Nhánh trên new226 | TP | FP | FN | F1 sự kiện % |
|---|---:|---:|---:|---:|
| B0 control | 7 | 17 | 210 | 5,81 |
| B0 hard-negative | 7 | 20 | 210 | 5,74 |

**Biểu đồ:** hai cột F1 event và bảng số đếm. Không so 5,74% F1 event với 70,64% mAP ảnh như cùng chỉ số.

**Lời trình bày:**

> Thêm âm khó chưa cải thiện kết quả sự kiện của B0 trong đối chứng này. Đây là thí nghiệm riêng, không phải thay T0 hay GRU. Các fit lịch sử này đã chạy local và phải giữ đúng provenance đó; các lượt train mới sau chỉ dẫn chuyển nền tảng phải chạy trên Kaggle.

**Quan hệ/câu chuyển:** factor song song với E4 temporal, không sửa run B0 cũ. “Nếu không tạo được cặp xe thì model học có cứu được không?”

**Nguồn:** [kết quả và nền tảng lịch sử](../outputs/shared_evaluations/v053_e4_locked_context_final/final_comparison_report.json).

---

## Slide 26 — Scene-level: hướng nghiên cứu sau E4d

**Làm gì:** khai thác đặc trưng cảnh và sự thay đổi từ hiện tại/quá khứ, giảm yêu cầu phải có đủ hai track.

**Khác biệt cần nhấn:**

- E4d vẫn thuộc pipeline cặp xe với MLP/GRU và bộ lọc/quyết định.
- Scene-level đổi biểu diễn và supervision; không phải GRU đổi tên.
- v126 là đánh giá nhánh mới; v127 là phép thử kết hợp spatial/context.
- Không có phép cô lập một biến để quy mọi mức tăng cho một thao tác.

**Hình:** hai panel “pair-level cần track A/B” và “scene-level đọc feature cảnh”; không nối scene-level sau score GRU.

**Lời trình bày:**

> Nhiều lỗi xuất hiện trước classifier: thiếu xe, mất track hoặc không có candidate. Vì vậy nghiên cứu tiếp theo thử đọc diễn biến của cảnh mà không bắt buộc có hai track. Đây là hướng tiếp nối sau E4 ban đầu, không phải E4d đổi tên. Nó vẫn phải giữ tính nhân quả, không nhìn frame tương lai.

**Quan hệ/câu chuyển:** nhánh phương pháp mới. “Nó học từ dữ liệu và nhãn nào?”

**Nguồn:** [scope](../outputs/shared_evaluations/v126_feature_clock_repair_and_evaluation/dataset_and_screening_scope_summary.json), [mô tả phương pháp v126](../outputs/shared_evaluations/v126_feature_clock_repair_and_evaluation/kaggle_outputs/results/study/final/final_report.json).

---

## Slide 27 — Scene-level: dữ liệu và huấn luyện

**Dữ liệu:**

| Vai trò | ACCIDENT dương | TAD normal | Tổng video |
|---|---:|---:|---:|
| Train | 709 | 17 | 726 |
| Validation | 124 | 10 | 134 |

Không có UA development. Dùng vùng/điểm tác giả và điểm nền đã rà; không gán mọi frame thiếu nhãn là âm.

**Cách làm:** encoder COCO đóng băng → đặc trưng hiện tại và biến đổi so quá khứ → head 129 tham số/seed. Không dùng project B0 hoặc GT crop khi inference.

**Kết quả train:** 3 seed 42/123/2026 đã train 37/21/30 epoch, tổng 88 epoch trên Kaggle T4; best epoch 27/10/20. Early stopping bắt đầu epoch 21.

**Biểu đồ:** cột epoch thực theo seed; train/val/evaluation ở ba vùng tách biệt. Không nhận 129 tham số là chi phí cả encoder/pipeline.

**Lời trình bày:**

> Đây là release scene-level mới, khác các windows E4 trước đó. Ta chỉ dùng đúng loại nhãn đang có và không cắt ảnh theo đáp án khi chạy đánh giá. Ba model đã train thực 88 epoch trên Kaggle; đó là số kiểm từ log, không phải cấu hình tối đa.

**Quan hệ/câu chuyển:** biểu diễn và cách học mới. “Trước khi chấm, làm sao biết train và inference nhất quán?”

**Nguồn:** [dữ liệu](../outputs/shared_evaluations/v126_feature_clock_repair_and_evaluation/dataset_and_screening_scope_summary.json), [audit epoch](../outputs/shared_evaluations/v122_linear_spatial_cached_continuation/actual_epoch_and_checkpoint_audit.json).

---

## Slide 28 — V126: kiểm runtime và khóa validation

**Cách làm/kiểm chứng:**

- Cô lập pixel → tensor → score, sửa feature clock để khớp training cache.
- Không đổi timestamp GT/sự kiện, cửa sổ +0,50s hoặc nới tolerance.
- 702 phép so sánh = 234 điểm validation × 3 seed; max delta score 2,98 × 10⁻⁷.
- Chọn profile/ngưỡng trên validation 134 video, khóa trước Final.

**Kết quả validation:** Primary 83 TP/81 FP/41 FN, F1=57,64%; Secondary 53/41/71, F1=48,62%. V125 đã dừng trước Final khi guard chưa đạt.

**Hình:** checklist pixel/tensor/score/lock và sơ đồ train học → val chọn → khóa → new226 chấm. Không thêm phần trăm “độ tin cậy” giả.

**Lời trình bày:**

> Sai khác giữa môi trường train và chấm phải được kiểm trước khi gọi là thay đổi chất lượng. Sau khi sửa và kiểm đạt, cấu hình được chọn bằng validation. Số 57,64% ở đây là validation, còn 56,76% trang sau là new226. Không quy mức tăng của cả pipeline cho riêng sửa clock.

**Quan hệ/câu chuyển:** kiểm kỹ thuật và chọn cấu hình, không phải train mới trong evaluation. “Đây là kết quả trên new226.”

**Nguồn:** [guard và lock](../outputs/shared_evaluations/v126_feature_clock_repair_and_evaluation/verified_full_validation_and_lock.json).

---

## Slide 29 — V126/v127 trên new226

| Cấu hình | TP | FP | FN | P % | R % | Strict F1 % |
|---|---:|---:|---:|---:|---:|---:|
| v126 Primary | 147 | 154 | 70 | 48,84 | 67,74 | 56,76 |
| v126 Secondary | 95 | 62 | 122 | 60,51 | 43,78 | 50,80 |
| v127 Primary | 158 | 216 | 59 | 42,25 | 72,81 | 53,47 |
| v127 Secondary | 86 | 88 | 131 | 49,43 | 39,63 | 43,99 |

**Cách làm v127:** kết hợp score spatial với context; không phải Fusion B0/B1 + T0/GRU của E3. Không có fit mới trong bước Fusion này.

**Biểu đồ:** cột nhóm Primary/Secondary cho v126/v127, trục 0–100%; kèm TP/FP/FN. Tiêu đề ghi Strict Event F1 trên new226, 226 video.

**Lời trình bày:**

> V126 Primary đạt F1 56,76%, không có nghĩa 56,76% video được phân loại đúng. V127 bắt thêm ở Primary, nhưng FP tăng từ 154 lên 216 nên F1 giảm. Việc kết hợp tốt hơn trên validation chưa bảo đảm tốt hơn trên tập đánh giá. Cũng không được chọn mỗi tập một profile để tạo kết quả chung.

**Quan hệ/câu chuyển:** v127 là thử kết hợp tiếp nối; khác Final Fusion v053. “Ta đã làm được gì và phần nào còn thiếu?”

**Nguồn:** [v126](../outputs/shared_evaluations/v126_feature_clock_repair_and_evaluation/kaggle_outputs/results/study/final/final_report.json), [v127](../outputs/shared_evaluations/v127_temporal_spatial_context_fusion/kaggle_outputs/results/study/final/final_report.json), [provenance v127](../outputs/shared_evaluations/v127_temporal_spatial_context_fusion/report_provenance_addendum.json).

---

## Slide 30 — Tổng kết công việc và giới hạn

**Nội dung lên slide:**

- Đã hoàn thiện B1/B2, dữ liệu cặp, T0/B3, evaluator/Fusion và E4a–d.
- Đã thử scene-level, train Kaggle, kiểm runtime và chấm v126/v127.
- Có tăng F1 trên new226 ở nhánh mới, nhưng vẫn còn FP/FN và thiếu benchmark E2E tương đương cho nhánh này.
- Normal exposure ngắn; nhãn chưa đồng nhất gold; camera/pretraining độc lập chưa được chứng nhận toàn bộ; các bộ đối chứng đã được mở.

**Hình:** ba cột “đã làm / đã đo / còn thiếu”. Không để một số đẹp nhất thay cho phạm vi đánh giá đầy đủ.

**Lời trình bày:**

> Từ B0 ảnh và chẩn đoán ban đầu, dự án đã có các phương án, dữ liệu có provenance và phép chấm sự kiện. Nhánh mới tăng điểm trên new226 nhưng chưa cho phép kết luận hoạt động tốt trên mọi tình huống hoặc camera. Điều cần giữ là biết phần nào có ích trong phép đo nào, và phần nào đã thử nhưng không thành công như kỳ vọng.

**Quan hệ/câu chuyển:** kết thúc phần chính; mở phụ lục khi có câu hỏi. Không suy phần trình bày tạm tập trung new226 thành đã đạt mọi mục tiêu benchmark.

**Nguồn:** [kết quả tổng hợp](../outputs/shared_evaluations/v127_temporal_spatial_context_fusion/comparison_with_previous_runs.json), [nhật ký](../WORKLOG.md).

---

## Phụ lục 31 — Dataset nào phù hợp cho bước nào?

| Nguồn | Vai trò | Quyết định/giới hạn |
|---|---|---|
| ACCIDENT Real | B0 dương; T0/B3; E4; scene-level; new226 | Chọn đúng xe–xe; nhãn vùng/điểm không thành nhãn mọi frame |
| TAD normal | B0 âm; B1/B2; T0/B3; scene-level; 7 clip new226 | Giữ nhãn normal tác giả và review có provenance |
| TAD accident | Đánh giá khi quan sát được va chạm | Aftermath-only không phải positive onset |
| UA-DETRAC | Âm B0/E3 lịch sử, chẩn đoán; 2 clip new226 | Audit camera khiến E4/scene development không dùng UA |
| CADP 001407 | Debug/interval/cặp; 1 video E3 train | Một chuỗi không đủ đại diện; FPS camera chưa xác minh |
| STTAD examples | Tham khảo vùng sự kiện/pool | 4 chuỗi/31 frame bbox đã kiểm còn thưa, không là nguồn chính các run đang báo |
| TU-DAT | Đối chiếu annotation | Hộp moving_object không phải accident |
| SO-TAD | Nghiên cứu/probe | Có keyframe theo parser tác giả; chưa tự là first-contact GT |
| TAT | Tham khảo recipe B0 | Tại mốc chọn chưa tải/kiểm được |
| DoTA/DAD/CCD | Tham khảo phương pháp | Khác góc nhìn CCTV hoặc khác nhiệm vụ, chưa chọn làm nguồn chính |

**Lời nói:** “Phù hợp là phù hợp với nhiệm vụ và loại nhãn nào. Nguồn chưa dùng không có nghĩa kém; có thể thiếu loại nhãn cần hoặc chưa kiểm được.”

**Hình:** ma trận dataset × nhãn ảnh/cặp/timing/normal, có trạng thái có/thiếu/chưa kiểm. Không nhận phần paper mô tả là dữ liệu đã tải.

**Nguồn:** [literature review](../reference/LITERATURE_REVIEW.md), [các đính chính](../WORKLOG.md).

---

## Phụ lục 32 — Bảng tra cứu kết quả new226

P/R/F1 là %. FP/giờ chuẩn hóa theo 237,24 giây video âm. Không ép toàn bộ bảng vào một trang chiếu; nếu cần trình bày thì tách E3/E4 và scene-level.

| Phương án | TP | FP | FN | P % | R % | F1 % | FP/giờ âm |
|---|---:|---:|---:|---:|---:|---:|---:|
| E3 Primary replay | 37 | 64 | 180 | 36,63 | 17,05 | 23,27 | 910,47 |
| E3 Secondary replay | 47 | 62 | 170 | 43,12 | 21,66 | 28,83 | 667,68 |
| E3 repaired control | 31 | 65 | 186 | 32,29 | 14,29 | 19,81 | 955,99 |
| E4a | 32 | 71 | 185 | 31,07 | 14,75 | 20,00 | 1.031,87 |
| E4b | 31 | 60 | 186 | 34,07 | 14,29 | 20,13 | 864,95 |
| E4c | 32 | 71 | 185 | 31,07 | 14,75 | 20,00 | 1.031,87 |
| E4d | 31 | 60 | 186 | 34,07 | 14,29 | 20,13 | 864,95 |
| E4 Final Primary calibrated | 39 | 73 | 178 | 34,82 | 17,97 | 23,71 | 986,34 |
| E4 Final Secondary calibrated | 47 | 63 | 170 | 42,73 | 21,66 | 28,75 | 682,85 |
| B0 control | 7 | 17 | 210 | 29,17 | 3,23 | 5,81 | 257,97 |
| B0 hard-negative | 7 | 20 | 210 | 25,93 | 3,23 | 5,74 | 303,49 |
| v126 Primary | 147 | 154 | 70 | 48,84 | 67,74 | 56,76 | 1.729,89 |
| v126 Secondary | 95 | 62 | 122 | 60,51 | 43,78 | 50,80 | 698,03 |
| v127 Primary | 158 | 216 | 59 | 42,25 | 72,81 | 53,47 | 2.579,67 |
| v127 Secondary | 86 | 88 | 131 | 49,43 | 39,63 | 43,99 | 1.183,61 |

**Giới hạn:** E3/E4 ban đầu là replay đã lưu; scene-level đổi biểu diễn/supervision/pipeline, không phải ablation một biến. Dòng Final calibrated khác E4d cố định. Giữ provenance local lịch sử và Kaggle mới.

**Nguồn:** [v053](../outputs/shared_evaluations/v053_e4_locked_context_final/final_comparison_report.json), [v126](../outputs/shared_evaluations/v126_feature_clock_repair_and_evaluation/kaggle_outputs/results/study/final/final_report.json), [v127](../outputs/shared_evaluations/v127_temporal_spatial_context_fusion/kaggle_outputs/results/study/final/final_report.json).

---

## Phụ lục 33 — Đọc công thức Fusion và chỗ còn dùng của B2

**Primary E3:** B1 bật thì giữ điểm GRU; B1 tắt thì gate về 0. Sau đó mới có ngưỡng 0,60, confirmation và dedup.

**Secondary E3:**

- Điểm ngoại hình lấy từ EMA, trạng thái B1 và confidence B0 theo code đã khóa.
- Logistic kết hợp điểm đó với điểm T0-last; không phải T0 + GRU.
- Không dùng rule_score B2 trong công thức.

**Phần được tái sử dụng:** detector xe, ByteTrack, candidate và các số khoảng cách, IoU, vận tốc, chất lượng track. Chúng quyết định coverage và đầu vào của MLP/GRU.

**Cần tránh:**

- Vẽ B2 score → T0 score → GRU score → Fusion.
- Vẽ T0 và GRU đều là đầu vào bắt buộc của Primary E3.
- Gọi scene-level là E4d.
- Gọi Fusion v127 là B0/B1 + GRU.

Mã generic có thể hỗ trợ các thử nghiệm khác; nói “không dùng điểm luật B2” phải gắn với hai Fusion E3 đã khóa, không tuyên bố mọi Fusion đều cấm dùng B2.

**Nguồn:** [config](../configs/final_fusion_system_v1.json), [worker](../scripts/kaggle_final_eval_worker.py), [Fusion generic](../src/fusion_verifier.py), [operator v127](../src/score_level_fusion.py).

---

## Phụ lục 34 — Benchmark lịch sử và phần chưa đo

**Phạm vi:** E3 trên RTX 3050 Ti, 755 frame/5 video. Không chạy lại model trên laptop để chuẩn bị slide.

| Cấu hình | FPS E2E | p50 ms | p95 ms | VRAM process MB |
|---|---:|---:|---:|---:|
| B0 | 41,43 | 21,46 | 28,46 | 955,8 |
| B1 | 42,39 | 21,45 | 28,37 | 997,8 |
| B2 | 33,67 | 24,40 | 31,83 | 997,8 |
| T0-last E3 | 36,09 | 25,15 | 32,94 | 1.007,8 |
| B3-GRU E3 | 31,81 | 24,66 | 45,75 | 1.019,8 |
| Primary Fusion E3 | 20,65 | 44,41 | 60,07 | 1.057,8 |

**Lời nói:** “Đây là số của pipeline và môi trường cũ. Không dùng kích thước head 129 tham số hoặc tốc độ cache trên T4 để thay benchmark E2E nhánh mới. Chưa có phép đo tương đương thì để NA. Event delay cũng khác processing latency.”

**Biểu đồ:** FPS theo phương án và bảng p50/p95/VRAM, ghi phần cứng và phạm vi 5 video.

**Nguồn:** [benchmark gốc](../outputs/shared_evaluations/v026_formal_system_benchmark/formal_system_benchmark.json).

---

## Phụ lục 35 — Asset demo và checklist dựng slide

**Asset đã kiểm tra tồn tại; lượt soạn kịch bản này không mở/phân tích video mới:**

| Asset | Slide gợi ý | Cách giới thiệu |
|---|---|---|
| [Clip B2 frozen DETRAC](../outputs/baselines/03_b2_motion_rules/v006_b2_frozen_detrac/evidence/event_0001.mp4) | 09 | Bằng chứng báo sai lịch sử của B2 cũ, không phải v126/v127 |
| [Clip PTS v1 CADP](../outputs/baselines/03_b2_motion_rules/v005_collision_cadp_evidence/evidence/event_0003.mp4) | 09 | Ví dụ đúng cặp theo nhãn frame đã đối chiếu; không suy FPS nguồn từ clip |
| [Ảnh rà cặp](../dacn-slidev-presentation/assets/images/pair_spot_check.jpg) | 07/10 | Minh họa pipeline/review đã có, không gán tên model mới |

**Thao tác demo:** mở slide → phát file bằng chứng sẵn → dừng ở chi tiết có căn cứ → đọc đúng tên phiên bản → quay lại slide. Nếu chưa xác minh được frame cần chỉ, dùng ảnh/số đã lưu; không tự nhận một ca là TP. Không đổi ngưỡng khi trình bày.

**Checklist trước khi dựng slide:**

- [ ] Người dùng duyệt luồng 30 slide chính và vị trí phụ lục.
- [ ] Mốc trước là B0 V11/B1 chẩn đoán/B2 chưa hoàn chỉnh, không phải E3 cuối.
- [ ] Mỗi chart có tập, metric, đơn vị, ngưỡng/phạm vi và nguồn.
- [ ] Tách mAP ảnh, PR-AUC/F1 cửa sổ và Strict Event F1.
- [ ] Minh họa k-of-N/EMA tách với số thực nghiệm 31/11/13.
- [ ] Luật B2 được gọi là heuristic; phân biệt baseline high 0,75 với worker/bảng thử ngưỡng 0,50 nếu đề cập.
- [ ] T0-agg có last/delta, không nói hoàn toàn bỏ thứ tự.
- [ ] Hai Fusion E3 không cộng rule_score B2, nhưng vẫn dùng tracking/candidate/features.
- [ ] Scene-level nằm sau E4d như một hướng khác; Fusion v127 khác E3.
- [ ] Ngưỡng/profile chọn trên validation; 56,76% là F1 new226.
- [ ] Không nhận mọi review là human gold hoặc khẳng định camera độc lập tuyệt đối.
- [ ] Chỉ hiện kết quả đã hoàn tất; không thay bằng điểm dự kiến.
- [ ] Tập trung new226 không có nghĩa đã đạt mục tiêu trên mọi bộ đánh giá.
- [ ] Các fit LOCAL lịch sử giữ đúng provenance; 88 epoch mới nhất là Kaggle T4.
- [ ] Không khởi động train/inference/decode batch trên laptop cho buổi demo.

**Ghi chú cho lần dựng slide:** dùng diagram vector, bảng tra cứu và biểu đồ số liệu phù hợp; không bê toàn bộ lời nói lên màn hình. Mỗi slide chính chỉ giữ một ý. Khi bổ sung hình mới phải xác minh được nguồn và đúng phiên bản kết quả. Chưa thay thế các PDF lịch sử trong bước duyệt kịch bản này.
