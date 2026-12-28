# Kiểm điều kiện đánh giá B0 trên cohort độc lập

**DACN · 22/11/2026 · B0 khóa từ validation**

Phép kiểm tách ba điều kiện: danh tính nguồn độc lập, nhãn phù hợp với phép đo và chất lượng media. Một clip giải mã được, có nhãn tác giả và chưa trùng SHA vẫn có thể là đoạn cắt hoặc góc camera đã dùng. Một chuỗi tracking có đủ ảnh cũng cần nhãn va chạm trên toàn khoảng sẽ chấm.

## Nguồn và cách kiểm

- ACCIDENT dùng metadata thật release v9, đúng hash đã chốt. Đối chiếu SHA từng MP4 với receipt và shortlist v006. Tra dấu vết train, validation, development, tuning và reserve theo nguồn, nhóm clip và hash trong các split, release, Kaggle bundle và cache lịch sử. Đối chiếu thêm fingerprint v006. Đọc toàn bộ frame theo thứ tự, kiểm kích thước, frame impact và bbox chuẩn hóa, rồi dùng PTS của FFprobe so với thời gian annotation. Ảnh đối chiếu đặt bbox tác giả ở ảnh giữa, các ảnh lân cận chỉ dùng xem ngữ cảnh. [ACCIDENT](https://arxiv.org/html/2604.09819v1) · [Audit v006](DATA_QUALITY_INDEPENDENT_EVAL.md)
- UA-DETRAC dùng ZIP ảnh và hai ZIP XML gốc. Paper mô tả 100 chuỗi từ 24 địa điểm, quay 25 FPS, và tách địa điểm giữa author-train/author-test. Ba chuỗi đã dùng trong đồ án đều nằm ở author-train. XML ghi thời tiết, camera ổn định hay không và vùng bỏ qua. Các trường này hỗ trợ rà cảnh, chưa cung cấp ID camera vật lý hay nhãn va chạm. Ưu tiên author-test để hạn chế trùng địa điểm trong UA-DETRAC. Kiểm cả fingerprint nội dung và dấu vết liên nguồn trước khi cấp split cho đồ án. [UA-DETRAC, CVIU 2020](https://www.albany.edu/faculty/mchang2/files/2020_01_CVIU_DETRAC.pdf)

Mẫu đối chứng ngoài shortlist được giữ theo vai trò cũ. Báo cáo v004 cho thấy 77 impact frame của ACCIDENT development đã có trong train B0. Review v005 dùng development để xác minh cặp xe. Audit v006 giữ lại 31/40 ứng viên dương sau sàng ảnh mù và xác định ba chuỗi DETRAC đã dùng. [v004](../outputs/data_audits/v004_event_root_causes/audit.json) · [v005](../outputs/data_audits/v005_b2_pair_readiness/pair_review.json) · [v006](../outputs/data_audits/v006_data_quality/data_quality.json)

## Kết quả qualification ACCIDENT

Đã đối chiếu SHA với receipt và giải mã đủ 31 MP4, tổng **13.335 frame**. Bbox tác giả nằm trong ảnh, đúng chuẩn chuẩn hóa và có mặt frame được gắn nhãn. Rà ảnh đối chiếu ba thời điểm quanh impact của cả 31 clip bằng bbox tác giả. Một số ca ở xa, bị mưa hoặc chói nên ảnh đối chiếu chưa xác nhận được mốc tiếp xúc bằng mắt. Hồ sơ giữ nguyên annotation tác giả.

- **22/31** có frame tác giả đúng frame gần nhất theo PTS với sai số tối đa 1 ms, theo phép kiểm đang dùng của dự án. **9/31** không qua phép kiểm này. Sáu ca có PTS gần nhất lệch một frame. Ba ca vẫn có frame gần nhất đúng chỉ số, nhưng sai số lớn hơn 1 ms. Sai số lớn nhất 42 ms. Không tự dời nhãn.
- **30/31** giải mã nhiều hơn `no_frames` đúng một frame, cùng mẫu với **1.335/1.335** clip đã qua kiểm kỹ thuật của lần chuẩn bị ACCIDENT v9. Công cụ chuẩn bị cũ yêu cầu đúng chênh lệch +1. Riêng `5TdEe3ikbEM_00` chênh lệch 0 và từng bị giữ ở bước QA. Tổng cộng chín ứng viên có hồ sơ từ chối kỹ thuật từ trước, gồm tám bất đồng PTS còn lặp lại và clip đếm frame vừa nêu. Đây là dấu vết QA dữ liệu, chưa chứng minh đã dùng để train/tune. [Log chuẩn bị ACCIDENT](../outputs/audits/accident_scale/clips.jsonl) · [Công cụ chuẩn bị](../scripts/prepare_accident_scale.py)
- Baseline công khai của ACCIDENT đọc `accident_time` cho bài toán định vị theo giây. Phép đo **bbox** DACN dùng một ảnh tại đúng frame impact. Phép đo **sự kiện** dùng cửa sổ PTS đã khóa. Giữ cả hai trường để rà, vì metric theo giây của tác giả không giải quyết được bất đồng frame/bbox của DACN. [Baseline tác giả](https://github.com/accidentbench/ACCIDENT/blob/main/baselines/heuristic/naive.py) · [Metric tác giả](https://arxiv.org/html/2604.09819v1#S5.SS1)
- Loại **wHixrZXgXRI_00** vì cùng góc camera Seattle với **JdSFsM58Vrs_00**, clip có frame 105 đã dùng train B0. Hai clip khác ngày. Hình học giao lộ, cột đèn, dãy nhà và mép ống kính trùng. Điểm tương đồng 0,874 thấp hơn ngưỡng sàng v006, cho thấy lọc fingerprint ban đầu có thể bỏ sót cùng camera. Các ứng viên còn lại giữ cách ly cho tới khi xác minh danh tính camera/sự kiện. [Ảnh đối chiếu](../outputs/data_audits/v008_independent_cohort/nearest_historical_1.jpg) · [Dữ liệu PTS và bbox](../outputs/data_audits/v008_independent_cohort/accident_qualification.json)

## Điều kiện khóa cohort và giới hạn rà âm

| Nguồn | Đủ điều kiện | Loại | Chờ xác minh |
| --- | ---: | ---: | ---: |
| ACCIDENT, 31 clip | 0 | 1 | 30 |
| UA-DETRAC, 97 chuỗi | 0 | 0 | 97 |

Đã đọc và fingerprint đủ **138.094 ảnh 960 × 540** của 97 chuỗi từ ZIP, không có ảnh lỗi hoặc số frame bị đứt. Có XML tracking tương ứng cho cả 97 chuỗi, gồm 57 author-train và 40 author-test. Không thấy hash toàn chuỗi nào trùng với ba chuỗi đã dùng hoặc trùng giữa ứng viên. Sàng cảnh còn một cặp `MVI_20062` và `MVI_20063` cần rà cùng nhóm camera. Kết quả này xác nhận tính toàn vẹn kỹ thuật của media.

Ký hiệu trong bảng qualification:

- `eligible` khi media, nguồn độc lập và nhãn của khoảng chấm đều đã xác minh.
- `excluded` khi có bằng chứng trùng lịch sử hoặc xung đột fingerprint.
- `uncertain` khi media còn thiếu căn cứ để xác nhận camera, sự kiện hoặc nhãn. Giữ clip này ngoài tập chấm.

Đã rà bản thu nhỏ của từng frame từ 1 đến 380 của MVI_39511, tương đương 15,2 giây theo FPS tác giả. Quan sát thấy xe buýt ra vào trạm và xe lưu thông qua làn bên cạnh, chưa thấy va chạm nhìn rõ. Kích thước ảnh rà 230 × 129 còn hạn chế ở xa và sau vùng bị che. Giữ trạng thái uncertain, với khoảng rà và SHA ảnh gốc đã ghi. Các chuỗi còn lại cần rà toàn khoảng ở độ phân giải gốc trước khi phê duyệt nhãn âm. [Hồ sơ rà trực quan](../data/reviews/independent_cohort_camera_review_v1.json) · [Ảnh rà đủ 380 frame](../outputs/data_audits/v008_independent_cohort/detrac_MVI_39511_review.zip)

Manifest giữ trạng thái `blocked_before_evaluation`, không gán split independent test. Các file ghi SHA nguồn, split tác giả, annotation provenance và lý do theo từng ứng viên. [Manifest sau rà](../outputs/data_audits/v008_independent_cohort/reviewed_cohort_manifest.json) · [Bảng 128 ứng viên](../outputs/data_audits/v008_independent_cohort/reviewed_qualification.csv) · [Danh sách loại và giữ cách ly](../outputs/data_audits/v008_independent_cohort/reviewed_exclusion_and_hold.csv) · [Thông tin ZIP/XML chi tiết](../outputs/data_audits/v008_independent_cohort/detrac_qualification.json)

Trước khi ghi `locked_test=true`, cần xác nhận nhóm nguồn, camera và sự kiện không giao với train, validation và development của đồ án. Với dương, chốt nhãn impact và vùng theo media phát hành. Với âm, ghi khoảng đã rà, bằng chứng, tình huống bị che và thời lượng dùng làm mẫu số. Bắt đầu từ 40 chuỗi DETRAC author-test và thêm âm cao tốc, đêm và mưa tương đồng với shortlist dương chủ yếu đến từ camera Mỹ. Chỉ dùng một miền âm dễ sẽ làm kết quả FAR khó diễn giải. Tách camera trước, sau đó chốt độ phủ và lượng giờ cần thiết theo độ chính xác mong muốn của FAR. Giữ các nhóm không rõ ngoài tập chấm. Sau khi khóa, ghi lại hash checkpoint, config, runtime, video và nhãn cùng prediction cache.

## Báo cáo đánh giá B0

| Phép đo | Trạng thái |
| --- | --- |
| Bbox tại impact: TP, FP, FN, Precision, Recall, F1, IoU và confidence | Chưa chạy. |
| Video âm: số hộp sai, số frame có hộp sai, mật độ hộp sai mỗi phút và nguồn nhiễu | Chưa chạy. |
| Sự kiện B0/B1: TP, FP, FN, Precision, Recall, F1, FP/giờ, delay, tín hiệu trong cửa sổ và cạnh cảnh báo | Chưa chạy. |

Mốc so sánh lịch sử của đúng operating point B0 là F1 **65,98%** tại confidence **0,27** và IoU matching **0,50**, trên 217 ảnh validation, trong đó 126 ảnh âm. Chỉ số này dùng từng ảnh đã chọn, chưa gồm nền theo thời lượng, chuỗi báo lặp hoặc luồng FSM. Giữ phần ghép một-một của `expanded-dev-pts-v1` dùng ở v011, với cạnh mới trong `[impact, impact + 0,5 s]` hoặc khoảng va chạm đã rà. Giữ chẩn đoán cạnh sớm, sai vùng và lặp riêng khi có nhãn. Median delay chỉ tính trên sự kiện đã match. Chưa có metric test để tính khoảng cách với validation ảnh. [Operating point](../configs/b0_s960_v1_operating_point_v1.json) · [Protocol v011](../configs/expanded_development_v1.json)

Khi đủ dữ liệu, dùng checkpoint và tiền xử lý hiện hành ở kích thước 960, NMS IoU 0,70 và tối đa 100 hộp. Tại frame impact, chấm một-một theo bbox đã duyệt. Video âm tính số hộp sai riêng theo phút của khoảng đã rà. Các frame khác của clip dương thiếu annotation được giữ unknown. Khi chấm sự kiện, lưu riêng kết quả B0 thô và B1 3-trong-5 qua SceneAlerts, theo mốc hoặc khoảng đã duyệt. Một tín hiệu xuất hiện trong cửa sổ và một cạnh mới mở đúng cửa sổ là hai quan sát khác nhau.

## Quyết định về hướng cải tiến

| Hướng | Bằng chứng hiện có và dữ liệu cần | Rủi ro và chi phí | Tiêu chí validation và phép kiểm cuối |
| --- | --- | --- | --- |
| Fine-tune B0 | v006 thấy 1.134 bbox sai trước FSM trên TAD âm. Cần hard negatives cùng miền và bbox dương đã rà, chia theo camera/sự kiện, giữ cohort test khỏi vòng chọn dữ liệu. | Rà và gán nhãn tốn công, fine-tune tốn GPU. Cắt nhiều frame từ ít camera dễ làm số ảnh lớn nhưng độ đa dạng thấp. | Trên validation nhóm, giảm hộp sai/phút ở mức Recall đã khóa, báo theo nguồn và công bố khoảng bất định. Sau khi chọn đúng một recipe, so với checkpoint cũ trên cohort chưa dùng tuning. Nếu cohort lần này đã được dùng để quyết định thiết kế, dành một cohort khác cho phép xác nhận cuối. |
| Region tracking và dedup | v006 truy được ít nhất 13/24 cạnh lặp trên một clip TAD. Cần danh tính vùng nhiễu và các video có hai vùng va chạm độc lập hoặc sự kiện tái diễn. | Replay trên CPU nhanh hơn train. Gộp đoạn sai có thể che cảnh báo thật đi sau hoặc ở vùng gần. | Dùng cùng prediction cache và evaluator. Giảm cảnh báo lặp và FP/giờ trong validation, bảo toàn các sự kiện riêng đã có nhãn và báo độ trễ. Chốt lựa chọn trước khi mở tập test cuối. |

**Quyết định hiện tại: tiếp tục khóa dữ liệu.** Phân tích development hỗ trợ cả lỗi hình ảnh và lỗi lặp, chưa xác định được nhánh nào chi phối trên video độc lập. Giữ quyết định fine-tune ở trạng thái chờ bằng chứng. Nếu hộp sai xuất hiện thường xuyên trước FSM trên camera mới, ưu tiên B0. Nếu hộp sai ít nhưng bị nhân thành nhiều sự kiện, ưu tiên dedup. Giữ hai tầng kết quả riêng để biết nhánh nào tạo ra thay đổi.

## Tái lập

Chạy từ thư mục gốc, với FFprobe trong PATH. Cấp version audit mới để tái lập, giữ đầu ra cũ nguyên trạng.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B scripts/qualify_independent_cohort.py --version <version>
.\.venv\Scripts\python.exe -X utf8 -B scripts/qualify_independent_cohort.py --version <version> --historical-contact-sheets
```

Đối chiếu nội dung và SHA của ảnh rà trước khi áp quyết định đã ghi bằng `--apply-visual-review data/reviews/independent_cohort_camera_review_v1.json`. Ảnh rà âm của lượt này là các bảng theo thứ tự frame, mỗi bảng tối đa 50 ảnh, nén thành một ZIP. Các bước này đọc ảnh, MP4 và XML trên CPU.

Đã chạy 32 unit test của evaluator, region events, precision replay và temporal inventory. Kiểm thêm việc dựng lại đúng SHA ảnh đối chiếu camera, hash checkpoint/evaluator thực tế, 128 dòng qualification, fingerprint ba chuỗi DETRAC lịch sử và việc tra artifact qua registry.

## Qualification bổ sung v009

**Kết quả cuối lượt gồm 0 đủ điều kiện, 1 loại và 127 giữ cách ly.** Hai khoảng âm ngắn đã được xác nhận trên phần mặt đường nhìn rõ. Chúng chưa được cấp tư cách test. Manifest giữ `locked_test=false` và `inference_runs=0`. [Manifest v009](../outputs/data_audits/v009_cohort_qualification/cohort_manifest.json) · [Danh sách đủ điều kiện](../outputs/data_audits/v009_cohort_qualification/eligible.csv) · [Danh sách giữ và loại](../outputs/data_audits/v009_cohort_qualification/hold_excluded.csv)

### Mốc ACCIDENT và danh tính camera

- Bảng 9 clip chứa timestamp tác giả, frame chỉ định, PTS tương đối của frame đó, frame gần nhất, sai lệch có dấu, FPS khai báo/thực đo, khoảng cách PTS và kết quả kiểm MP4 edit list. Có **5 clip** mà một frame liền kề gần timestamp hơn một cách duy nhất, **1 clip** mà timestamp nằm đúng giữa hai frame trong độ chính xác FFprobe, và **3 clip** vẫn có frame tác giả là gần nhất nhưng sai trên 1 ms. Bất đồng từ −42 đến +41,667 ms. Giữ 8 ca uncertain và 1 ca excluded đã xác minh trùng camera Seattle. [CSV kiểm timestamp](../outputs/data_audits/v009_cohort_qualification/accident_timestamp_detail.csv)
- Bỏ MP4 edit list làm đổi PTS gốc và giữ nguyên số frame ở cả 9 clip. Sau khi quy về frame đầu, PTS tại frame tác giả chỉ thay đổi trong sai số xuất 1 µs. Không có căn cứ quy bất đồng cho edit list của file phát hành; mốc cắt từ nguồn gốc chưa có trong metadata. FPS danh định không dùng thay cho PTS, nhất là các clip có khoảng frame biến thiên. [FFprobe](https://ffmpeg.org/ffprobe.html) · [ACCIDENT](https://arxiv.org/html/2604.09819v1)
- Đã so 30 ứng viên với **1.447 ảnh lịch sử** bằng tương quan ảnh gốc và ảnh cắt bỏ biên, rồi xem cặp lịch sử và cặp ứng viên đứng đầu cho từng clip. Đọc được dấu hiệu nguồn/site trên 8 clip. Ưu tiên tra danh tính chính thức cho các clip này, chẳng hạn Iowa DMTV09, khác camera DMTV07 trong cặp tham chiếu đã xem. Có một cặp Richmond nghi cùng khu vực nhưng góc/camera chưa chắc, và hai clip Elizabeth River Crossing cùng hành lang nguồn, giữ chung để tránh tách nhầm. Chưa phát hiện thêm xung đột đã xác minh. Một ảnh đứng đầu mỗi nhóm không đủ để loại trừ mọi bản cắt, đổi góc hoặc re-upload. [Bảng so cảnh](../outputs/data_audits/v009_cohort_qualification/accident_camera_screen.json) · [Đối chiếu split và provenance](../outputs/data_audits/v009_cohort_qualification/split_leakage_audit.json)

### Rà âm UA-DETRAC

Đã đối chiếu hai ảnh theo thời gian của toàn bộ 40 chuỗi author-test với ba cảnh train đã dùng. Ghi **10 nhóm góc/site rõ trên ảnh**, gom 31 chuỗi. Chín chuỗi còn lại chưa gộp được; không tính chúng mặc định là chín camera độc lập. Các nhóm quan sát giữ chung khi chia dữ liệu. [CSV đối chiếu camera](../outputs/data_audits/v009_cohort_qualification/detrac_camera_screen.csv) · [Ảnh tổng quan](../outputs/data_audits/v009_cohort_qualification/detrac_author_test_02.jpg)

| Chuỗi và khoảng đã xem ở 960 × 540 | Kết quả | Phạm vi giữ unknown |
| --- | --- | --- |
| `MVI_39051`, frame gốc 840–871, 1,28 s | Xe nối đuôi qua phần đường quan sát được, không thấy va chạm. XML có 32/32 frame, 2–3 track/frame. | Sau khúc cua, vùng cây che và mép ảnh. |
| `MVI_40761`, frame gốc 507–538, 1,28 s | Xe lưu thông qua dải phân cách, không thấy va chạm. XML có 32/32 frame, 9–12 track/frame. | Làn xa bị xe che và vùng sáng chói cạnh cửa hàng. |

Rà đủ frame liên tiếp, giữ nguyên ảnh 960 × 540 trong bằng chứng PNG. XML dùng để kiểm số frame và ngữ cảnh xe. Review lưu frame đầu/cuối, SHA của dãy ảnh, SHA XML, phiên bản annotation và giới hạn quan sát. Các khoảng 1,28 giây chưa đủ phạm vi hoặc thời lượng để chấm báo sai theo giờ. Để duyệt một đoạn chấm âm, xem toàn bộ ở ảnh gốc, đánh dấu phần khuất và giữ riêng những khoảng có thể xác nhận toàn ảnh; phần còn lại giữ unknown. [Bảng nhãn khoảng](../outputs/data_audits/v009_cohort_qualification/detrac_negative_annotation.csv)

### Quản trị split và điểm dừng

Giữ nguyên train/validation đã đăng ký. V011 chỉ phục vụ development và có giao nguồn train đã biết. Test độc lập vẫn trống. Toàn bộ 128 ứng viên giữ ngoài mining, thiết kế luật và lựa chọn ngưỡng, kể cả các khoảng đã xem để gán nhãn. Bảng audit ghi vai trò lịch sử theo nguồn, kết quả SHA, bằng chứng camera, nguồn phát hành và phiên bản nhãn. Kiểm trùng frame dùng lại fingerprint v006 và hash chuỗi v008; bổ sung so cảnh v009 để phát hiện trùng dù SHA khác. Phép kiểm chưa bao phủ mọi bản sao đã cắt hay camera quay đổi góc.

Kết thúc sàng lặp trên pool hiện tại. Chỉ mở lại từng hàng có bằng chứng mới về ID camera/site, mốc cắt hoặc một khoảng âm dài đã rà ở ảnh gốc. Tái tạo bảng với `scripts/complete_cohort_qualification.py` và version mới, dùng `--interval SEQUENCE FIRST LAST` cho khoảng đã duyệt và `--finalize data/reviews/independent_cohort_qualification_v2.json` sau khi lưu bằng chứng. 

V009 vượt 32 unit test. Đã đối chiếu SHA manifest v008, checkpoint, evaluator, bảng kết quả và từng ảnh review. Đã xác minh registry tra đúng artifact, bảng đủ điều kiện rỗng và trạng thái chặn inference.

### Thí nghiệm kế tiếp chỉ trên development

Trên TAD development, **1.134** hộp sai ở **1.001** frame của **19/31** clip. Hai clip `20220620_acci-bg5` và `20220620_acci-bg22` chiếm **561 hộp (49,5%)**. Có **505** hộp từ confidence 0,50 và **30** hộp từ 0,90. Mẫu mining cần đa dạng cảnh và giới hạn mẫu gần trùng theo clip, vì lấy các frame có score cao nhất có thể dồn vào vài nguồn nhiễu. [Thống kê development](../outputs/data_audits/v009_cohort_qualification/development_diagnostics.json)

| Đối chứng dự kiến | Đo và dừng |
| --- | --- |
| **Replay dedup**. Giữ cache B0, ngưỡng, evaluator và policy gốc. So SceneAlerts/v011 với biến thể chỉ nối các đợt của cùng một vùng qua gián đoạn ngắn có bằng chứng không gian. Dùng mẫu đèn chớp ở v006 cho chẩn đoán. | Đếm cạnh lặp và FP/giờ theo camera; đo Recall và độ trễ trên các ca có nhãn. Dừng nếu bỏ mất một sự kiện khác vùng đã xác minh hoặc mức giảm biến mất khi bỏ clip nhiều FP nhất. |
| **Chuẩn bị mining**. Tạo danh sách frame từ development đã có nhãn âm, nhóm theo thời gian, camera và kiểu nhiễu như đèn, xe tải đi sát, mưa. Rà toàn ảnh trước khi chấp nhận nhãn âm. Chuẩn bị hai pool cùng số lượng, một lấy mẫu phân tầng và một chọn hộp điểm cao trong từng tầng. | Chỉ xét fine-tune ở nhiệm vụ được phép khác, sau khi có validation video tách camera/sự kiện. Giữ recipe cố định và kiểm giảm FP/phút tại cùng ngưỡng, với Recall không giảm. Dừng nếu thiếu nhóm đối chứng tách camera, lợi ích chỉ đến từ một clip hoặc tăng FN. |

Ý tưởng ưu tiên mẫu khó dựa trên OHEM, dùng loss cao của region proposal trong lúc huấn luyện detector. DACN mới đề xuất chọn và rà ảnh offline từ lỗi đã có trong development. [Shrivastava và cộng sự, CVPR 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/Shrivastava_Training_Region-Based_Object_CVPR_2016_paper.html)
