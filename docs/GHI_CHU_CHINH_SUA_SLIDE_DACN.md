# Ghi chú chỉnh sửa slide DACN

**Trạng thái: bản hiện hành là PDF v139 - 27 trang. Các bản trước giữ làm lịch sử duyệt.**

**Bản hiện hành:** [DACN - Báo cáo B0 đến E5 v139](./DACN_BAO_CAO_B0_DEN_E5_v139.pdf). Bản xuất để sử dụng: [DACN_BC.pdf](N:/Download_From_Browser/DACN_BC.pdf). Người dùng đã chốt gọi nhánh scene-level là **E5** ngày 27/12/2026. Bảng ánh xạ số trang cuối cùng nằm ở cuối file này.

**Bản đối chiếu:** [PDF v133 - 30 slide](./DACN_BAO_CAO_TRUC_QUAN_B1_E4_v133.pdf).

## Quy ước cập nhật

- Đây là file duy nhất dùng để tích lũy các yêu cầu sửa slide trong quá trình người dùng đọc và duyệt.
- Mỗi lần người dùng góp ý thêm, cập nhật ngay trong file này; giữ các yêu cầu đã ghi, trừ khi người dùng thay thế hoặc hủy.
- Các mục bên dưới giữ nội dung yêu cầu đã duyệt; trạng thái thực hiện được cập nhật theo bản PDF v135. Không sửa Canva.
- Người dùng đã đọc, duyệt và yêu cầu tiến hành ngày 27/12/2026; bản PDF v135 đã được xuất theo các yêu cầu này.
- Số slide trong các yêu cầu ghi nhận ban đầu là **số gốc của PDF v133**. Số trang mới đã khóa cho PDF v135 được ghi riêng trong bảng ánh xạ cuối file.
- Dùng **mã nội dung cố định và tiêu đề gốc** trong bảng dưới để nhận diện slide. Mã nội dung giữ nguyên kể cả khi đổi tiêu đề hoặc vị trí.
- Các slide bổ sung có mã riêng; bảng yêu cầu gốc ghi chúng là mới so với v133. Số trang v135 đã được khóa sau khi người dùng duyệt toàn bộ.
- Đã đánh lại số sau khi chốt nội dung, lập bảng đối chiếu mã nội dung/số gốc v133/số mới v135, kiểm tra tham chiếu và 30 bookmark.
- Tiến độ thực hiện vẫn ghi trong [WORKLOG](../WORKLOG.md); file này là danh sách yêu cầu duyệt nội dung.

## Định danh nội dung để tránh nhầm số slide

| Mã nội dung cố định | Số gốc trong PDF v133 | Tiêu đề / nội dung nhận diện | Yêu cầu liên quan |
|---|---|---|---|
| TIEN_DO | 2 | Từ detector ảnh đến đánh giá sự kiện | 02 |
| KIEN_TRUC | 3 | Hai nhánh phát hiện và lớp kết hợp | 03 |
| B2_TRACKING | 7 | Theo dõi phương tiện và tạo cặp ứng viên | 04 |
| DU_LIEU_CAP | 10 | Tạo cửa sổ cặp xe và rà nhãn | 01a |
| T0_LAST | 11 | Học từ trạng thái cuối của cặp xe | 07 |
| T0_AGG | 12 | Tổng hợp lịch sử thành 67 giá trị | 07 |
| B3_GRU | 13 | Học diễn biến chuyển động theo thứ tự | 07 |
| B3_TIMEAWARE | 14 | Biểu diễn thêm khoảng thời gian quan sát | 06, 07 |
| DOI_CHUNG_T0_B3 | 15 | So sánh bốn biểu diễn trên cùng validation | 07 |
| E0_E3 | 16 | Các đợt thí nghiệm dữ liệu và nhãn | 08 |
| NEW226_GIAO_THUC | 18 | new226 và giao thức sự kiện | 09 |
| E4_LY_DO | 20 | Tách nguyên nhân trước khi kết hợp cải tiến | 10 - gộp vào E4_TONG_QUAN |
| E4_DU_LIEU | 21 | Mở release và kiểm điều kiện sử dụng nguồn | 10 - gộp vào E4_TONG_QUAN |
| E4A_DU_LIEU | 22 | Mở rộng dữ liệu với kiến trúc E3 | 10 - gộp vào E4_KET_QUA |
| E4B_CANDIDATE | 23 | Lọc cặp trước temporal scoring | 10 - gộp vào E4_KET_QUA |
| E4CD_QUYET_DINH | 24 | Quyết định sự kiện và cấu hình kết hợp | 10 - gộp vào E4_KET_QUA |
| B0_HARDNEG | 25 | Huấn luyện lại B0 như một factor riêng | 10 - rút gọn, giữ factor riêng |
| E4_TONG_QUAN | Gộp gốc 20-21 (v135: 22) | Mục tiêu, dữ liệu và chức năng E4a-E4d | 10a |
| E4_KET_QUA | Gộp gốc 22-24 (v135: 23) | Kết quả E4a-E4d trên cùng phép đo | 10b |
| SCENE_PHUONG_PHAP | 26 | Đổi biểu diễn để giảm phụ thuộc cặp track | 11, 13a |
| SCENE_TRAIN | 27 | Encoder đóng băng và head tuyến tính | 13b |
| SCENE_KIEM_TRA | 28 | Kiểm feature clock trước khi khóa cấu hình | 12, 13c |
| SCENE_KET_QUA | 29 | Kết quả scene-level và Fusion tiếp nối | 11, 12 |
| TONG_KET | 30 | Kết quả và giới hạn nghiên cứu | 15 |
| SO_SANH_MLP_GRU | Mới so với v133 | So sánh cách sử dụng MLP và GRU | 05 |
| THANH_PHAN_NHAN_E3 | Mới so với v133 | Thành phần cửa sổ và nguồn nhãn của release E3 | 01b |
| SO_SANH_CAC_GIAI_DOAN | Mới so với v133 | So sánh các giai đoạn thí nghiệm và kết quả cùng giao thức | 14 |

**Lưu ý vị trí:** ba mục có nhãn “Mới” là ba slide bổ sung đã ghi nhận. SO_SANH_MLP_GRU thuộc cụm T0/B3; THANH_PHAN_NHAN_E3 thuộc phần kết quả E3; SO_SANH_CAC_GIAI_DOAN nằm sau phần kết quả các phương pháp và trước tổng kết. Vị trí và số thứ tự cuối cùng đã khóa trong bảng ánh xạ v135 bên dưới.

**Lưu ý gộp cụm E4:** các mã nguồn E4_LY_DO, E4_DU_LIEU, E4A_DU_LIEU, E4B_CANDIDATE, E4CD_QUYET_DINH dùng để truy vết nội dung gốc, không có nghĩa tiếp tục giữ năm slide riêng. Phương án mục 10 rút sáu slide gốc 20-25 thành ba slide đầu ra: E4_TONG_QUAN, E4_KET_QUA và B0_HARDNEG; đây không phải ba slide cộng thêm. Số trang đầu ra v135 lần lượt là 22, 23 và 24.

## Yêu cầu ghi nhận ngày 27/12/2026

Các mô tả bố trí và tiêu đề dự kiến bên dưới là đặc tả đã duyệt; trạng thái hoàn tất và ánh xạ cuối file phản ánh bản xuất v135.

### 01 - Tách nội dung slide 10 và thêm một slide trong phần kết quả E3

**Trạng thái: đã thực hiện trong PDF v135.**

**Vấn đề cần sửa:** slide 10 đang đặt kết quả rà 28 đề xuất cặp cạnh quy mô hàng trăm cửa sổ/video của release E3 mà chưa giải thích rõ phạm vi. Dễ khiến người đọc hiểu 28 là toàn bộ dữ liệu được rà hoặc toàn bộ nguồn sinh ra release.

#### 01a - DU_LIEU_CAP (slide gốc 10): làm rõ quy trình tạo mẫu và phạm vi rà nhãn

- Giữ trọng tâm: tạo cửa sổ của cặp xe, lý do cần rà đúng cặp và mốc va chạm, cách xử lý đề xuất sai.
- Giải thích một cửa sổ là một mẫu học chứa lịch sử ngắn của một cặp xe; một video có thể tạo nhiều cửa sổ.
- Nêu rõ: 28 là nhóm A lấy mẫu kiểm tra chất lượng đề xuất cặp, không phải tổng số mục đã rà và không phải toàn bộ release E3.
- Giữ kết quả riêng của nhóm A: 19 khớp cặp, 8 cần sửa cặp, 1 bị loại.
- Bổ sung phạm vi audit tổng thể: hàng đợi 64 mục; đã rà 58 mục, gồm 28 nhóm A, 18 nhóm B và 12 nhóm C; còn 6 mục nhóm C chưa rà tại mốc audit.
- Giải thích dữ liệu học còn sử dụng nhãn nguồn, nhãn tự đề xuất và nhãn âm theo quy tắc; không phải mỗi cửa sổ đều đã được người kiểm tra riêng.
- Tách phần thống kê quy mô/thành phần nhãn release E3 sang slide mới bên dưới, tránh trộn đơn vị mẫu rà, video và cửa sổ.

**Cách bố trí dự kiến:** sơ đồ tạo mẫu và rà/sửa nhãn, kèm khối phạm vi audit và kết quả nhóm A. Không gọi 19/28 là accuracy hệ thống.

#### 01b - Slide mới trong phần kết quả E3: thành phần và căn cứ nhãn của release

**Mã nội dung cố định:** THANH_PHAN_NHAN_E3.

**Vị trí đã thực hiện:** trang 16 của v135, trong phần dữ liệu dùng để học E3 và trước đối chứng mô hình.

**Tiêu đề dự kiến:** Thành phần cửa sổ và nguồn nhãn của release E3.

**Nội dung bảng theo yêu cầu người dùng:**

| Nhóm cửa sổ | Số lượng | Căn cứ nhãn được ghi trong release |
|---|---:|---|
| Dương, gắn nhóm GT/review | **53** | Các nguồn nhãn và rà soát đã nhập vào release |
| Dương, nhãn tự đề xuất | **63** | Ghép nhãn vùng tai nạn với track bằng thuật toán |
| Âm, gắn verified_negative | **31** | Nguồn xác nhận âm được ghi trong metadata |
| Âm lấy mẫu | **150** | Chủ yếu từ nguồn video normal |
| Âm yếu cùng nguồn | **117** | Cặp được chọn làm không va chạm trong video cùng nguồn |
| Âm trước impact | **39** | Chọn theo khoảng thời gian trước mốc va chạm |
| Âm khó/near-miss | **143** | Chọn theo quy tắc từ vùng thời gian trước sự kiện |
| **Tổng** | **596** | **116 dương + 480 âm** |

**Quy mô release đặt cùng phần E3:**

- Train: 461 cửa sổ từ 115 video.
- Validation: 135 cửa sổ từ 44 video.
- Tổng: 596 cửa sổ từ 159 video có record.

**Lưu ý diễn giải khi triển khai:**

- Bảng phân loại theo nguồn nhãn được ghi trong release, không phải tuyên bố tất cả mẫu đều được rà thủ công.
- Nhóm 53 gồm 44 bản ghi mang provenance human_verified_gold, 3 ground_truth và 6 manually_verified. Tên nhóm/metadata lịch sử chưa tự chứng nhận tất cả là human gold.
- Không dùng label_status=verified làm bằng chứng rằng toàn bộ 596 cửa sổ đã được người kiểm tra.
- Giữ rõ giới hạn chất lượng nhãn khi trình bày kết quả E3.

**Nguồn đối chiếu:**

- [Audit v022](../outputs/data_audits/v022_human_review_audit/human_review_audit_report.json).
- [Release E3 v026](../outputs/data_audits/v026_hardneg_release/temporal_data.json).

### 02 - TIEN_DO (slide gốc 2): bổ sung chú thích B, T, E bằng tiếng Anh và tiếng Việt

**Trạng thái: đã thực hiện trong PDF v135.**

Bổ sung chú thích ngắn, dễ thấy:

| Ký hiệu | Tiếng Anh | Tiếng Việt |
|---|---|---|
| B | Baseline | Phương án cơ sở / đối chứng |
| T | Temporal | Mô hình xử lý thông tin theo thời gian |
| E | Experiment | Thí nghiệm / đợt thí nghiệm |

- Trình bày dưới dạng chú giải phù hợp bố cục tiến độ.
- Không để người đọc hiểu B, T, E là ba tầng bắt buộc nối tiếp nhau; E là mã đợt thí nghiệm, không phải một mô hình.

### 03 - KIEN_TRUC (slide gốc 3): sơ đồ hai nhánh song song và khối kết hợp cuối

**Trạng thái: đã thực hiện trong PDF v135.**

- Vẽ sơ đồ tổng quan rõ hai nhánh song song: nhánh ngoại hình và nhánh chuyển động.
- Bỏ hai khối riêng đang ghi “Primary E3” và “Secondary E3” ở slide 3.
- Thay bằng khối kết hợp cuối của hai nhánh; có đường nối từ đầu ra mỗi nhánh vào khối kết hợp, sau đó tới quyết định/cảnh báo đầu ra.
- Thể hiện quan hệ bằng khối và đường nối đồ họa, không thay bằng một đoạn văn hoặc mũi tên gõ bằng ký tự.
- Các cấu hình Fusion cụ thể được giải thích ở phần liên quan sau, tránh làm sơ đồ tổng quan quá rối.

**Ràng buộc để giữ đúng nội dung:** không vẽ B2, T0 và B3 thành chuỗi nối tiếp hoặc ngụ ý cộng đồng thời mọi điểm của chúng. Khối kết hợp ở đây thể hiện kiến trúc tổng quan hai nhánh; không tự gán khối này thành v127, vì v127 là Fusion spatial/context và không dùng project B0 làm đầu vào.

### 04 - B2_TRACKING (slide gốc 7): rút gọn phần nguồn và số lượng video

**Trạng thái: đã thực hiện trong PDF v135.**

- Phần dữ liệu chỉ cần nêu lấy từ nguồn dữ liệu đã tổng hợp trước đó.
- Không liệt kê số video riêng theo từng dataset ở slide này.
- Nội dung thay thế dự kiến: **“112 video từ nguồn dữ liệu đã tổng hợp trước đó.”**
- Bỏ danh sách chi tiết đang có: 77 ACCIDENT, 1 CADP, 31 TAD và 3 UA-DETRAC.
- Giữ trọng tâm slide 7 vào detector xe, tracking, cặp ứng viên và đặc trưng chuyển động.

### 05 - Thêm một slide so sánh cách sử dụng MLP và GRU

**Trạng thái: đã thực hiện trong PDF v135.**

**Mã nội dung cố định:** SO_SANH_MLP_GRU - slide bổ sung; xem số trang v135 ở bảng ánh xạ cuối file.

**Yêu cầu:** bổ sung một slide giải thích sự khác nhau giữa MLP và GRU khi sử dụng trong dự án; không chỉ so điểm số.

**Vị trí đã thực hiện:** trang 13 của v135, giữa T0-agg và B3-GRU.

**Nội dung cần thể hiện:**

| Tiêu chí | MLP trong T0 | GRU trong B3 |
|---|---|---|
| Tên | Multilayer Perceptron - mạng nơ-ron truyền thẳng | Gated Recurrent Unit - mạng hồi tiếp có cổng |
| Dạng đầu vào | Một vector: trạng thái cuối 21 giá trị hoặc thống kê lịch sử 67 giá trị | Một chuỗi quan sát theo thứ tự |
| Cách sử dụng quá khứ | T0-last nhận đặc trưng cuối đã chứa một phần chuyển động; T0-agg nhận bản tóm tắt lịch sử | Cập nhật trạng thái nhớ qua từng bước trong cửa sổ |
| Đầu vào cụ thể | T0-last: 21; T0-agg: 67 | GRU thường: tối đa 8 x 21; TimeAware: tối đa 16 x 14 trong lịch sử khoảng 0,40 giây |
| Phần xử lý | Nhận toàn vector và chấm điểm | Đọc lần lượt các bước rồi chấm điểm |
| Quan hệ | Lựa chọn đối chứng ở bước temporal scoring | Lựa chọn song song ở cùng bước, không chạy sau đầu ra MLP |
| Đầu ra | Điểm phân loại cửa sổ của cặp xe | Điểm phân loại cửa sổ của cặp xe |

- Dùng cùng một ví dụ cặp xe để minh họa: MLP nhận một bộ số, GRU nhận dãy bộ số theo thời gian.
- Vẽ rõ hai cách đưa dữ liệu vào model; không minh họa thành chuỗi MLP nối tiếp GRU.
- Không khẳng định GRU luôn tốt hơn MLP hoặc tự động giải quyết mất track.
- Không đưa dữ liệu tương lai vào sơ đồ; trạng thái nhớ đang được xây trong cửa sổ quá khứ/hiện tại.

### 06 - B3_TIMEAWARE (slide gốc 14): giải thích lại dt và thay đổi thực tế của B3-TimeAware

**Trạng thái: đã thực hiện trong PDF v135.**

**Vấn đề:** cách ghi “thêm thời gian”, “dt”, “16 x 14” hiện tại chưa giúp người đọc hiểu model đã thay đổi gì.

- Định nghĩa: dt là khoảng thời gian giữa hai quan sát liên tiếp của cùng cặp xe, tính bằng giây từ timestamp video (PTS).
- Thêm ví dụ hai mốc 1,00 s và 1,04 s cho dt = 0,04 s.
- Minh họa cùng mức giảm khoảng cách chuẩn hóa 0,02: nếu diễn ra trong 0,04 s thì mức tiếp cận là 0,50 đơn vị chuẩn hóa/giây; nếu trong 0,20 s thì là 0,10. Đây là minh họa số học, không phải kết quả đo hoặc vận tốc km/h.
- Tách rõ ba thay đổi: cách chọn lịch sử, cách tính đặc trưng, đầu vào GRU.

| Thành phần | B3-GRU thường | B3-TimeAware |
|---|---|---|
| Chọn lịch sử | Cửa sổ tối đa 8 bước | Lịch sử khoảng 0,40 s, giới hạn tối đa 16 bước |
| Đặc trưng chuyển động | Chủ yếu theo bước/frame trong biểu diễn cũ | Tính lại theo giây với dt; thêm dt vào đầu vào |
| Số giá trị mỗi bước | 20 đặc trưng + 1 cờ quan sát = 21 | 13 đặc trưng TimeAware + 1 cờ quan sát = 14 |
| Mạng chấm điểm | GRU một chiều | Vẫn là GRU một chiều, nhận biểu diễn đầu vào đã đổi |

- Cần nói rõ: không phải lấy chuỗi 8 x 21 rồi chỉ gắn thêm một con số dt; không phải khối chạy sau GRU thường.
- Khi mất quan sát hoặc gap dài, xử lý mask/reset theo chính sách, không tự tạo vị trí xe để bù.
- Dùng hai timeline có mốc thời gian và hình minh họa cùng chuyển vị, khác dt.
- Hai nhóm cùng có con số 13 không đồng nghĩa cùng bộ đặc trưng: 13 biến được tổng hợp trong T0-agg khác danh sách 13 đặc trưng TimeAware.

### 07 - Cụm T0/B3 (slide gốc 11-15): làm rõ cách đọc số liệu và cấu trúc đặc trưng

**Trạng thái: đã thực hiện trong PDF v135.**

Những chỗ người dùng đang cần giải thích rõ:

#### Trung bình 3 seed

- Seed là giá trị khởi tạo bộ sinh số giả ngẫu nhiên, ảnh hưởng khởi tạo trọng số và thứ tự mẫu khi train.
- Với bảng E3 đang trình bày: giữ cùng train/validation, huấn luyện riêng 3 lần với seed khác nhau; chấm từng model rồi lấy trung bình từng metric.
- Ví dụ thực T0-last: F1 của ba seed là 57,58%, 54,55%, 55,88%; trung bình làm tròn là 56,00%.
- Phân biệt trung bình điểm để báo cáo với việc trộn dự đoán của ba model khi inference. Không tự gọi bảng này là ensemble.

#### F1 @ 0,5

- 0,5 là ngưỡng trên điểm model để phân loại cửa sổ: điểm từ 0,5 trở lên dự đoán dương; dưới 0,5 dự đoán âm.
- Sau khi áp ngưỡng, đối chiếu nhãn để đếm TP/FP/FN và tính F1.
- F1 @ 0,5 không có nghĩa F1 bằng 50%, cũng không phải tỷ lệ dữ liệu dùng để chấm.
- Ví dụ minh họa: ở ngưỡng 0,5, nếu có 8 TP, 2 FP, 4 FN thì F1 = 16 / (16 + 2 + 4) = 72,73%. Không trình bày ví dụ này như số đo thực nghiệm.
- Nhãn diễn đạt dự kiến: “F1 cửa sổ tại ngưỡng điểm 0,5 - trung bình 3 lần train”.

#### Vì sao T0-last có 21 nhưng T0-agg chỉ tổng hợp 13 biến?

- T0-last: 13 biến số chính + 7 cờ hợp lệ của chuyển động/lịch sử + 1 cờ quan sát = 21 giá trị.
- Nhóm 13: khoảng cách, tiếp cận, IoU; tốc độ hai xe; đổi tốc độ hai xe; đổi hướng hai xe; tuổi track hai xe; confidence detector của hai xe.
- Nhóm 7: velocity_a_valid, velocity_b_valid, motion_valid, history_a_valid, history_b_valid, direction_a_valid, direction_b_valid.
- Cờ quan sát cuối phân biệt quan sát thật và phần đệm thiếu lịch sử.
- T0-agg tính last/mean/min/max/delta trên 13 biến số; cờ hợp lệ được dùng để lọc giá trị đủ điều kiện, không nhân 5 như biến số.
- Bổ sung tỷ lệ quan sát hợp lệ và thời lượng cửa sổ: 13 x 5 + 2 = 67.
- Minh họa trường hợp giá trị tốc độ 0 vì xe đứng yên so với 0 do chưa đủ quan sát để tính; cờ hợp lệ giúp phân biệt.
- Không tự thêm nhiều slide định nghĩa riêng; bố trí phần giải nghĩa tại slide/phần phù hợp, giữ một slide so sánh MLP/GRU mới theo mục 05.

#### Phân bổ thay đổi theo nội dung, không theo số thứ tự mới

| Mã nội dung | Phần cần bổ sung/làm rõ khi sửa | Cách thể hiện dự kiến |
|---|---|---|
| T0_LAST | Nêu rõ 21 = 13 biến số + 7 cờ hợp lệ + 1 cờ quan sát. Chỉ nhận bước cuối nhưng một số biến đã được tính từ quá khứ. | Vector chia ba nhóm màu; ví dụ giá trị 0 hợp lệ và 0 do thiếu dữ liệu. |
| T0_AGG | Chỉ rõ 13 biến là nhóm biến số lấy từ biểu diễn ở T0_LAST; các cờ dùng để lọc giá trị hợp lệ trước tổng hợp. Nêu tên hai giá trị bổ sung: tỷ lệ quan sát hợp lệ và thời lượng cửa sổ. | Sơ đồ 13 biến, năm phép tổng hợp, cộng hai thông tin bổ sung để tạo 67; không vẽ thành 21 x 5. |
| B3_GRU | Giải thích mạng đọc chuỗi bộ số theo thứ tự, cập nhật trạng thái nhớ trong cửa sổ. 8 là số bước tối đa, 21 là số giá trị mỗi bước; phần đệm thiếu được đánh dấu. | Dãy quan sát có chỉ số thời gian và khối trạng thái nhớ, chỉ dùng quá khứ/hiện tại. |
| B3_TIMEAWARE | Áp dụng đầy đủ mục 06: định nghĩa dt, ví dụ cùng dịch chuyển khác thời gian, đổi cửa sổ và đặc trưng nhưng vẫn dùng GRU. | Hai timeline và bảng GRU thường so với TimeAware; giải thích ý nghĩa 0,40 s, 16 và 14 trước khi đưa kích thước đầu vào. |
| DOI_CHUNG_T0_B3 | Ghi rõ cùng train/validation E3; trung bình metric từ ba lần train; P/R/F1 ở ngưỡng điểm 0,5. Phân biệt metric cửa sổ với metric sự kiện toàn video. | Chú giải rõ trong vùng nội dung, ví dụ ba điểm F1 và trung bình; không dùng ghi chú nhỏ/mờ ở chân trang. |
| SO_SANH_MLP_GRU | Áp dụng mục 05, giải thích cách đưa dữ liệu vào hai loại mạng và cách dùng lịch sử. | Hai nhánh minh họa cùng một tình huống cặp xe, một bên vector, một bên chuỗi; chưa gán số slide. |

**Nội dung và số liệu cần giữ:** giữ các kết quả E3 đã đối chiếu; các ví dụ số học để giải thích phải có nhãn minh họa. Các con số 13/21/67 là số thành phần biểu diễn, khác với số bước 8/16 và số lần train 3 seed.

**Nguồn đối chiếu cho mục 05-07:**

- [Đặc trưng và model MLP/GRU](../src/temporal_verifiers.py).
- [Tổng hợp đặc trưng và chuẩn bị đầu vào](../src/pair_temporal_dataset.py).
- [Cửa sổ và đặc trưng TimeAware](../src/time_aware_windows.py).
- [Cách chấm ngưỡng và tổng hợp nhiều seed](../scripts/train_and_eval_temporal.py).
- [Kết quả E3](../outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/experiment.json).

### 08 - E0_E3 (slide gốc 16): làm rõ mỗi đợt áp dụng lên cả bốn model

**Trạng thái: đã thực hiện trong PDF v135.**

- Ghi rõ E0-E3 là các đợt thí nghiệm dữ liệu/nhãn trên bốn phương án chính: T0-last, T0-agg, B3-GRU và B3-TimeAware.
- Mỗi đợt có kết quả huấn luyện và đánh giá riêng cho cả bốn phương án, mỗi phương án ba seed; không phải E0 chỉ thử T0-last, E1 mới thử T0-agg hoặc E3 mới có GRU.
- Có thể minh họa bằng ma trận: hàng là E0/E1/E2/E3, cột là bốn phương án. Giữ phần thay đổi dữ liệu/nhãn của từng đợt ở timeline.
- E là tên thí nghiệm, không phải model chạy tiếp sau T0/B3. Các đối chứng bổ sung như B2/shortcut được tách khỏi bốn model chính.
- Không mô tả mỗi E là một đoạn bắt buộc resume từ E trước; cách nói ở đây là các lượt train/evaluate theo từng thiết lập.

**Đã đối chiếu:** ba file experiment v001/v002/v003 chứa đủ bốn model và ba seed trong từng mục E0, E1, E2, E3.

### 09 - NEW226_GIAO_THUC (slide gốc 18): vẽ rõ cửa sổ phát hiện sau impact

**Trạng thái: đã thực hiện trong PDF v135.**

**Vấn đề:** hình hiện tại chưa phân biệt đủ rõ mốc va chạm, mốc cảnh báo và độ dài cửa sổ đánh giá; có thể bị hiểu thành một khoảng 0,50 giây quanh cảnh báo, bên trong có mốc va chạm.

**Nội dung phải thể hiện đúng:**

- Mốc va chạm theo nhãn là điểm bắt đầu cố định của cửa sổ chấm.
- Cửa sổ nhận cảnh báo đúng cho nhãn point-impact là từ t_impact đến t_impact + 0,50 s, nằm về phía sau mốc impact.
- Mốc cảnh báo là đầu ra model, được đặt riêng trên timeline để đối chiếu với cửa sổ theo nhãn.
- Cửa sổ không trượt theo mốc cảnh báo; 0,50 s không phải độ dài bắt buộc của cảnh báo, thời gian model buộc phải chờ, hoặc khoảng dự báo trước va chạm.
- Áp dụng các ví dụ này cho sự kiện đủ điều kiện chấm theo giao thức; nhãn interval có quy tắc riêng, không tự đổi thành point-impact.

**Hình thay thế dự kiến:**

1. Trục thời gian tăng từ trái sang phải.
2. Vạch bắt đầu ghi rõ “Va chạm theo nhãn - 10,00 s”.
3. Tô vùng từ 10,00 s đến 10,50 s, nhãn rõ “Cửa sổ phát hiện hợp lệ sau va chạm”.
4. Vạch kết thúc ghi “10,50 s - hạn ghép cảnh báo”.
5. Đặt một marker riêng “Cảnh báo - 10,20 s” bên trong vùng; dùng đường đo từ 10,00 đến 10,20 để minh họa độ trễ 0,20 s.
6. Có thể thêm marker ngoài vùng, dùng màu khác để phân biệt cảnh báo trước/muộn. Không gọi mọi cảnh báo ngoài vùng trên clip dương là FP; early/preexisting/unknown tuân theo evaluator.

**Ví dụ đọc hình:**

| Mốc cảnh báo minh họa | Quan hệ với impact 10,00 s | Cách hiểu trong Strict Event |
|---|---|---|
| 9,80 s | Trước impact | Không nằm trong cửa sổ TP sau impact |
| 10,20 s | Sau impact 0,20 s | Nằm trong cửa sổ, có thể được ghép TP |
| 10,50 s | Biên cuối cửa sổ | Có thể được ghép TP |
| 10,80 s | Sau impact 0,80 s | Không ghép TP cho sự kiện theo cửa sổ này |

- Nếu không có cảnh báo nào được ghép cho sự kiện đủ điều kiện chấm thì sự kiện bị tính FN.
- Ví dụ thời gian là minh họa, không phải trace thực nghiệm.
- Đã thay hình theo yêu cầu trong PDF v135, trang 20; giữ nguyên giao thức và kết quả lịch sử.

**Nguồn đối chiếu cho mục 08-09:**

- [E0 - experiment](../outputs/baselines/04_t0_mlp/v001_exploratory_pilot/experiment.json).
- [E1/E2 - experiment](../outputs/baselines/04_t0_mlp/v002_human_verified/experiment.json).
- [E3 - experiment](../outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/experiment.json).
- [Chính sách chấm theo thời gian](../configs/expanded_development_v1.json).
- [Evaluator point/interval và phân loại cảnh báo](../src/expanded_event_evaluator.py).

### 10 - Rút gọn cụm E4 và đồng bộ biểu đồ

**Trạng thái: đã thực hiện trong PDF v135.**

**Phản hồi người dùng:** cụm E4 hiện dài và khó theo dõi; biểu đồ xen kẽ số sự kiện và phần trăm dễ gây nhầm. Phần này chủ yếu cần chức năng từng E4x, các số liệu chính và kết luận mức cải thiện còn nhỏ.

**Phương án ghi nhận:** rút sáu slide gốc 20-25 thành ba slide, không kể dài từng yếu tố như một bước đột phá. Giữ tách biệt B0 hard-negative và bước hiệu chuẩn Fusion.

#### 10a - E4_TONG_QUAN: mục tiêu, dữ liệu và chức năng các thử nghiệm

**Nguồn gốc:** gộp nội dung E4_LY_DO và E4_DU_LIEU (slide gốc 20-21).

- Mở đầu ngắn: E3 còn hạn chế về dữ liệu, cặp ứng viên và quyết định cảnh báo.
- Nêu quy mô release temporal bằng một khối số liệu gọn: 1.184 train / 268 validation windows; 556 video có record. Không trộn số video với số cửa sổ.
- Chi tiết manifest 731/139 video, phân bổ từng dataset và quá trình sàng lọc không cần chiếm các khối riêng trên slide tổng quan; giữ trong nguồn truy vết/ghi chú nội dung khi cần giải thích.
- Không thêm phụ lục chỉ để chứa các chi tiết này; không xóa bằng chứng nguồn.
- Trình bày chức năng E4x trong bảng hoặc bốn khối ngắn:

| Thử nghiệm | Yếu tố được kiểm |
|---|---|
| E4a | Mở dữ liệu và huấn luyện lại cùng họ T0/GRU |
| E4b | Lọc cặp ứng viên trước temporal scoring trên nền E4a |
| E4c | Kiểm xác nhận, persistence và chống lặp/cooldown trên nền E4a |
| E4d | Kết hợp các cấu hình đã chọn từ E4a, E4b và E4c |

- Nếu dùng sơ đồ, thể hiện E4b và E4c là hai kiểm tra riêng trên nền E4a, sau đó kết hợp ở E4d. Không vẽ thành bốn mạng nối tiếp hoặc ngụ ý E4c chỉ được kiểm sau E4b.
- Không đi sâu tham số hoặc thuật toán của từng E4x ở cụm rút gọn này.

#### 10b - E4_KET_QUA: biểu đồ và bảng kết quả đồng bộ P/R/F1

**Nguồn gốc:** gộp nội dung E4A_DU_LIEU, E4B_CANDIDATE và E4CD_QUYET_DINH (slide gốc 22-24).

**Phạm vi đối chứng chính:** Primary trên new226, dòng control và các factor đã khóa. Dùng cùng chỉ số và giao thức trong biểu đồ.

| Phương án | TP | FP | FN | Precision (%) | Recall (%) | Strict Event F1 (%) |
|---|---:|---:|---:|---:|---:|---:|
| Đối chứng E3 sửa nguồn | 31 | 65 | 186 | 32,29 | 14,29 | 19,81 |
| E4a | 32 | 71 | 185 | 31,07 | 14,75 | 20,00 |
| E4b | 31 | 60 | 186 | 34,07 | 14,29 | 20,13 |
| E4c | 32 | 71 | 185 | 31,07 | 14,75 | 20,00 |
| E4d | 31 | 60 | 186 | 34,07 | 14,29 | 20,13 |

**Quy ước trực quan cho toàn cụm E4:**

- Theo yêu cầu bổ sung ở mục 12, kết quả cần đủ **Precision / Recall / Strict Event F1 (%)** như phần E3. Biểu đồ cột nhóm ba metric dùng chung trục 0-100%; không chỉ giữ mỗi F1 như phương án ghi nhận ban đầu.
- Loại bỏ biểu đồ riêng đếm FP đang có ở slide gốc 23; thông tin giảm FP được thể hiện trong bảng TP/FP/FN.
- Không đặt số sự kiện và phần trăm lên cùng trục, không dùng trục kép và không đổi đơn vị giữa các biểu đồ của cụm.
- Dùng cùng kiểu cột nhóm, nhãn số, font và chú giải: Precision xanh dương, Recall cam, F1 xanh ngọc. Màu biểu thị metric, không đổi nghĩa theo từng phương án; dòng control được ghi nhãn rõ.
- Nhãn trực tiếp ghi tỷ lệ theo %, hai chữ số thập phân. Bảng TP/FP/FN ghi rõ đơn vị số đếm, không gắn dấu %.
- Không cắt trục gần 19-20% để tạo cảm giác tăng mạnh.

**Nhận xét chính:** E4a-E4d chỉ thay đổi F1 từ 20,00% đến 20,13%; E4d cao hơn đối chứng sửa nguồn 0,32 điểm phần trăm. E4b giảm 11 FP nhưng mất 1 TP so với E4a. Chỉ kết luận trong phạm vi phép đo này, không gọi là cải thiện lớn.

**Dòng kết quả hiệu chuẩn riêng cần giữ đúng vai trò:**

- Final Primary v053: Precision 34,82%, Recall 17,97%, F1 23,71%.
- Final Secondary v053: Precision 42,73%, Recall 21,66%, F1 28,75%.
- Đặt trong một ô nhỏ gọn nhưng dễ đọc, ghi rõ “Hiệu chuẩn Fusion riêng”. Không thêm hai profile này thành các cột cùng chuỗi factor Primary cố định, không gọi chúng là E4d và không cần tách thành thêm một slide.
- Phân biệt đối chứng E3 sửa nguồn 19,81% với E3 frozen replay 23,27% đã trình bày ở phần trước; không hoán đổi hoặc quy toàn bộ chênh lệch cho dữ liệu.

#### 10c - B0_HARDNEG: factor riêng, trình bày ngắn

**Nguồn gốc:** rút gọn slide gốc 25, giữ độc lập với E4 temporal.

| Phương án trên new226 | TP | FP | FN | Precision (%) | Recall (%) | Strict Event F1 (%) |
|---|---:|---:|---:|---:|---:|---:|
| B0 control | 7 | 17 | 210 | 29,17 | 3,23 | 5,81 |
| B0 hard-negative | 7 | 20 | 210 | 25,93 | 3,23 | 5,74 |

- Một dòng chức năng: kiểm tác động của bổ sung âm khó cho nhánh B0.
- Biểu đồ dùng cùng kiểu cột nhóm P/R/F1 và trục 0-100% như E4_KET_QUA; TP/FP/FN chỉ ở bảng.
- Dùng cùng ba màu metric như quy ước chung; control và hard-negative là nhãn phương án.
- Một dòng kết quả: TP không tăng, FP tăng 3; chưa cải thiện trong đối chứng này.
- Giữ provenance lần fit lịch sử là LOCAL ở phần nội dung phù hợp; không đổi thành Kaggle. Các lượt train mới theo chỉ dẫn hiện hành dùng Kaggle.
- Không so trực tiếp F1 sự kiện 5,74% với mAP ảnh B0 70,64%.

**Chuyển phần:** sau cụm E4 rút gọn mới sang scene-level như một hướng nghiên cứu tiếp nối; không gán các kết quả v126/v127 vào E4d để làm đẹp kết quả E4.

**Nguồn số liệu:** [Báo cáo đối chứng E4 v053](../outputs/shared_evaluations/v053_e4_locked_context_final/final_comparison_report.json).

### 11 - Tên gọi scene-level và quan hệ với E5, v126/v127

**Trạng thái: đã thực hiện trong PDF v135.**

- Trong hồ sơ lịch sử đang đối chiếu, nhánh này là nghiên cứu scene-level tiếp nối sau E4; chưa có tên thí nghiệm E5 chính thức trong các báo cáo nguồn đã đọc.
- Người dùng đã chấp thuận gọi chương này là **“E5 - Scene-level”** ngày 27/12/2026. Đã áp dụng trong PDF v135; đây là quy ước trình bày được duyệt, giữ nguyên tên artifact lịch sử.
- Giữ mã nội dung SCENE_PHUONG_PHAP / SCENE_TRAIN / SCENE_KIEM_TRA / SCENE_KET_QUA để việc đổi tên chương không làm mất ánh xạ.
- v126 và v127 là mã lượt kết quả/artifact, không phải tên hai kiến trúc giúp người đọc hiểu phương pháp.
- Dùng tên phương pháp ở nội dung chính: **“Scene-level”** và **“Fusion spatial/context”**. Mã v126/v127 giữ trong nguồn truy vết; không đổi hoặc sửa tên artifact lịch sử.
- Đã dùng nhãn E5 trong slide so sánh cho nhóm scene-level với hai lượt kết quả tương ứng, giữ riêng với E4d.

### 12 - Chuẩn hóa kết quả sau E3: đủ Precision, Recall và F1

**Trạng thái: đã thực hiện trong PDF v135. Yêu cầu này bổ sung và cập nhật quy ước biểu đồ ở mục 10.**

- Các kết quả định lượng E4, B0 hard-negative và scene-level đều phải có **Precision (%), Recall (%) và F1 (%)**, như phần E3.
- Với đánh giá toàn video, ghi rõ **Strict Event F1**; các kết quả validation cửa sổ E3 vẫn mang nhãn F1 cửa sổ.
- Chỉ số đếm TP/FP/FN đặt trong bảng; không làm biểu đồ đếm sự kiện xen kẽ các biểu đồ tỷ lệ.
- Biểu đồ cột nhóm P/R/F1 dùng cùng miền 0-100%, cùng màu và thứ tự chú giải: Precision xanh dương, Recall cam, F1 xanh ngọc.
- PR-AUC chỉ xuất hiện khi có phép đo và đơn vị đánh giá tương ứng; không tự bổ sung PR-AUC sự kiện cho các nhánh chưa đo.
- Mỗi bảng/biểu đồ ghi rõ tên tập, cấp đánh giá và profile. Không trộn validation với new226 hoặc F1 cửa sổ với F1 sự kiện trên cùng biểu đồ so điểm.

**Bảng nguồn cho phần scene-level trên new226:**

| Phương pháp hiển thị | Mã nguồn | Profile | TP | FP | FN | Precision (%) | Recall (%) | Strict Event F1 (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Scene-level | v126 | Primary | 147 | 154 | 70 | 48,84 | 67,74 | 56,76 |
| Scene-level | v126 | Secondary | 95 | 62 | 122 | 60,51 | 43,78 | 50,80 |
| Fusion spatial/context | v127 | Primary | 158 | 216 | 59 | 42,25 | 72,81 | 53,47 |
| Fusion spatial/context | v127 | Secondary | 86 | 88 | 131 | 49,43 | 39,63 | 43,99 |

### 13 - Cụm scene-level: nội dung slide phải giải thích được phương pháp

**Trạng thái: đã thực hiện trong PDF v135.**

**Yêu cầu chung:** viết lại các ý ngắn theo nội dung đã giải thích trong hội thoại; không chỉ đưa thuật ngữ và con số kỹ thuật khiến người đọc phải đoán. Giữ văn phong báo cáo và bố cục trực quan.

#### 13a - SCENE_PHUONG_PHAP (slide gốc 26)

- Bỏ hai khối giới thiệu v126/v127 ở phần trình bày phương pháp; các mã này không giúp giải thích vì sao đổi nhánh.
- Nêu rõ vấn đề của nhánh cặp xe: thiếu một xe, track hoặc candidate thì classifier có thể không có đầu vào phù hợp.
- Nêu rõ thay đổi: trích đặc trưng toàn khung hình, chấm vùng trên bản đồ đặc trưng và dùng biến đổi theo thời gian, không bắt buộc theo dõi đủ hai xe.
- Sơ đồ chính: ảnh hiện tại/quá khứ, bộ trích đặc trưng đóng băng, đặc trưng hiện tại và biến đổi, lớp chấm điểm vùng, xử lý điểm để phát cảnh báo.
- Vẽ đối chiếu với pipeline cặp xe để thấy thay đổi ở đầu vào, không nối scene-level sau đầu ra GRU cũ.
- Giải thích “encoder đóng băng” là giữ trọng số bộ trích đặc trưng; “head” là lớp chấm điểm được huấn luyện. Không chỉ ghi tên tiếng Anh.

#### 13b - SCENE_TRAIN (slide gốc 27)

- Bỏ khối số nổi bật **“UA DEVELOPMENT = 0”** khỏi nội dung chính. Thông tin này thuộc kiểm soát nguồn dữ liệu, giữ trong hồ sơ/ghi chú thay vì đặt ngang mức kết quả mô hình.
- Nội dung chính: dữ liệu 726 train / 134 validation video, cách dùng nhãn điểm/vùng và mẫu normal; không tự gán mọi frame chưa nhãn là âm.
- Giải thích head 129 tham số bằng hình: 64 đặc trưng hiện tại + 64 đặc trưng biến đổi = 128; lớp tuyến tính có 128 trọng số và 1 bias. Đây là số tham số head, không phải toàn pipeline.
- Nêu train trên Kaggle T4, ba seed, tổng 88 epoch thực; epoch từng seed là thông tin phụ nếu còn chỗ, không lấn át cách học.
- Phân biệt: bảng E3 báo trung bình metric ba seed; pipeline scene-level này còn tổng hợp trung bình điểm ba head khi đánh giá.
- Khi inference không dùng GT crop, nhãn vị trí hoặc mốc va chạm làm đầu vào đáp án.

#### 13c - SCENE_KIEM_TRA (slide gốc 28)

- Bỏ các ô số nổi bật MAX DELTA SCORE 2,98e-7 và TOLERANCE 1e-5 khỏi nội dung chính. Đây là kiểm tra nhất quán số học, không phải chất lượng phát hiện.
- Giữ thông tin kiểm tra bằng diễn đạt dễ hiểu: **“Đã đối chiếu cách tạo đầu vào và điểm dự đoán giữa cache huấn luyện với luồng chạy đánh giá; kết quả nằm trong sai số cho phép đã khóa.”**
- Giải thích feature clock bằng lời: cách dùng timestamp để tính đặc trưng thời gian đã được thống nhất với lúc train; không dịch mốc va chạm theo nhãn và không đổi cửa sổ +0,50 giây.
- Dùng sơ đồ kiểm đầu vào, kiểm điểm, chọn cấu hình trên validation, khóa cấu hình rồi đánh giá. Không trình bày số sai khác như một phần trăm chất lượng.
- Các số 702 phép so sánh, max delta, tolerance giữ trong tài liệu kiểm chứng, không xóa bằng chứng.
- Nếu giữ bảng kết quả validation, bổ sung đủ P/R/F1 và ghi rõ 134 video validation:

| Profile scene-level trên validation | TP | FP | FN | Precision (%) | Recall (%) | Strict Event F1 (%) |
|---|---:|---:|---:|---:|---:|---:|
| Primary | 83 | 81 | 41 | 50,61 | 66,94 | 57,64 |
| Secondary | 53 | 41 | 71 | 56,38 | 42,74 | 48,62 |

### 14 - Thêm slide so sánh các giai đoạn E

**Trạng thái: đã thực hiện trong PDF v135.**

**Mã nội dung:** SO_SANH_CAC_GIAI_DOAN - slide bổ sung; xem số trang v135 ở bảng ánh xạ cuối file.

- So sánh mục tiêu/thay đổi giữa E0-E3, E4 và nhánh scene-level (nhãn trình bày E5 đã được duyệt theo mục 11).
- Tận dụng timeline E0-E3 đã có để tránh lặp cả chương. Slide mới cần làm rõ tiến trình từ sửa dữ liệu/nhãn, lọc cặp/quyết định đến đổi biểu diễn.
- Phần số liệu chỉ so những cấu hình đã chấm trên cùng tập và cùng metric. Bảng so sánh toàn pipeline chính dùng new226 và P/R/Strict Event F1.
- Không mang F1 cửa sổ ở E0-E3 ghép với Strict Event F1 của E4/scene-level để vẽ đường tiến bộ.
- Không tự điền kết quả new226 cho E0/E1/E2 nếu chưa có lượt chấm tương ứng. Các đợt này chỉ nêu thay đổi hoặc giữ kết quả ở bảng cửa sổ riêng.

**Các dòng cùng new226 có thể dùng để đối chiếu, tất cả là profile Primary đã khóa:**

| Giai đoạn / cấu hình | Mã nguồn | Precision (%) | Recall (%) | Strict Event F1 (%) |
|---|---|---:|---:|---:|
| E3 frozen replay | v053, dòng E3 | 36,63 | 17,05 | 23,27 |
| E4d - factor cố định | v053, dòng E4d | 34,07 | 14,29 | 20,13 |
| E4 - hiệu chuẩn Fusion riêng | v053, dòng Final_Primary | 34,82 | 17,97 | 23,71 |
| Scene-level (E5 đã duyệt) | v126, Primary | 48,84 | 67,74 | 56,76 |
| Scene-level + context (E5 đã duyệt) | v127, Primary | 42,25 | 72,81 | 53,47 |

- Giữ phân biệt E4d và dòng hiệu chuẩn riêng. Nếu chật, chuyển dòng hiệu chuẩn vào ghi chú giải thích nhưng không hoán đổi nhãn hai dòng.
- Đây là so sánh toàn pipeline, không phải phép cô lập một yếu tố giữa mọi giai đoạn; không quy mọi mức tăng cho một thao tác duy nhất.
- Mã nguồn trong bảng trên là để dựng và kiểm; slide dùng tên giai đoạn/phương pháp dễ hiểu.

### 15 - TONG_KET (slide gốc 30): chỉ giữ việc đã hoàn thành và kết quả

**Trạng thái: đã thực hiện trong PDF v135.**

- Thay bố cục ba cột “đã làm / đã đo / còn thiếu” bằng hai phần chính **“Đã hoàn thành”** và **“Kết quả”**.
- Phần đã hoàn thành tóm tắt công việc: baseline, dữ liệu và mô hình temporal, thí nghiệm E4, scene-level, huấn luyện và đánh giá.
- Phần kết quả hiển thị phương pháp và đủ P/R/F1 trên đúng tập, không chỉ một phần trăm lớn. Có thể dùng hai dòng Primary của Scene-level và Fusion spatial/context để giữ gọn; Secondary đã có trong phần kết quả chi tiết.
- Nêu rõ Scene-level Primary đạt P 48,84%, R 67,74%, F1 56,76%; Fusion spatial/context Primary đạt P 42,25%, R 72,81%, F1 53,47%, cùng new226.
- Không đặt cột “còn thiếu”, kế hoạch nghiên cứu tiếp hoặc khối tham số kỹ thuật trên slide cuối theo yêu cầu người dùng.
- Các giới hạn về nhãn/camera/phạm vi đối chứng vẫn giữ ở phần dữ liệu/phương pháp hoặc hồ sơ, không biến kết quả trên new226 thành tuyên bố đã đạt chất lượng trên mọi nguồn.

**Nguồn đối chiếu cho mục 11-15:**

- [Phạm vi dữ liệu scene-level](../outputs/shared_evaluations/v126_feature_clock_repair_and_evaluation/dataset_and_screening_scope_summary.json).
- [Kiểm điểm và khóa validation](../outputs/shared_evaluations/v126_feature_clock_repair_and_evaluation/verified_full_validation_and_lock.json).
- [Scene-level v126](../outputs/shared_evaluations/v126_feature_clock_repair_and_evaluation/kaggle_outputs/results/study/final/final_report.json).
- [Fusion spatial/context v127](../outputs/shared_evaluations/v127_temporal_spatial_context_fusion/kaggle_outputs/results/study/final/final_report.json).

## Theo dõi thực hiện sau khi chốt duyệt

| Mã yêu cầu | Mã nội dung đích | Phần cần sửa | Trạng thái |
|---|---|---|---|
| 01a | DU_LIEU_CAP | Làm rõ phạm vi rà nhãn | Hoàn tất - v135 |
| 01b | THANH_PHAN_NHAN_E3 | Thêm slide thành phần nhãn release E3 | Hoàn tất - v135 |
| 02 | TIEN_DO | Chú thích B/T/E song ngữ | Hoàn tất - v135 |
| 03 | KIEN_TRUC | Sơ đồ hai nhánh và kết hợp cuối | Hoàn tất - v135 |
| 04 | B2_TRACKING | Rút gọn nguồn video | Hoàn tất - v135 |
| 05 | SO_SANH_MLP_GRU | Thêm slide so sánh cách sử dụng MLP và GRU | Hoàn tất - v135 |
| 06 | B3_TIMEAWARE | Làm rõ dt và thay đổi của TimeAware | Hoàn tất - v135 |
| 07 | T0_LAST, T0_AGG, B3_GRU, B3_TIMEAWARE, DOI_CHUNG_T0_B3 | Làm rõ 3 seed, F1 @ 0,5 và cấu trúc đặc trưng | Hoàn tất - v135 |
| 08 | E0_E3 | Làm rõ E0-E3 đều thử bốn phương án chính | Hoàn tất - v135 |
| 09 | NEW226_GIAO_THUC | Vẽ rõ impact, cửa sổ sau impact và mốc cảnh báo | Hoàn tất - v135 |
| 10a | E4_TONG_QUAN | Gộp mục tiêu/dữ liệu/chức năng E4x từ gốc 20-21 | Hoàn tất - v135 |
| 10b | E4_KET_QUA | Gộp kết quả gốc 22-24; đủ P/R/F1 và bảng số đếm theo mục 12 | Hoàn tất - v135 |
| 10c | B0_HARDNEG | Rút gọn factor B0 riêng, đồng bộ cách trình bày | Hoàn tất - v135 |
| 11 | SCENE_PHUONG_PHAP, SCENE_KET_QUA | Làm rõ nhãn E5 đã duyệt và mã v126/v127 | Hoàn tất - v135 |
| 12 | E4_KET_QUA, B0_HARDNEG, SCENE_KIEM_TRA, SCENE_KET_QUA, TONG_KET | Đồng bộ kết quả đủ Precision/Recall/F1 | Hoàn tất - v135 |
| 13a | SCENE_PHUONG_PHAP | Giải thích phương pháp, bỏ khối mã v126/v127 ở gốc 26 | Hoàn tất - v135 |
| 13b | SCENE_TRAIN | Làm rõ cách học, bỏ khối UA dev ở gốc 27 | Hoàn tất - v135 |
| 13c | SCENE_KIEM_TRA | Bỏ ô max delta/tolerance, viết lại kiểm nhất quán dễ hiểu | Hoàn tất - v135 |
| 14 | SO_SANH_CAC_GIAI_DOAN | Thêm slide so sánh các E, chỉ so điểm trên cùng giao thức | Hoàn tất - v135 |
| 15 | TONG_KET | Slide cuối chỉ nêu đã hoàn thành và kết quả | Hoàn tất - v135 |

## Ánh xạ cuối cùng - PDF v135 đã xuất

Bản mới có **30 trang**: thêm ba slide và gộp sáu slide E4 cũ thành ba. Phần cơ chế B1 được đưa trước phần kết quả B1. Các số trong bảng này là số trang thực của hai PDF.

| Mã nội dung | Trang gốc v133 | Trang mới v135 | Tiêu đề đã xuất |
|---|---|---:|---|
| BIA | 1 | 1 | DACN - Báo cáo nghiên cứu B0 đến E5 |
| TIEN_DO | 2 | 2 | Từ detector ảnh đến đánh giá sự kiện |
| KIEN_TRUC | 3 | 3 | Hai nhánh song song và khối kết hợp |
| B1_TONG_QUAN | 4 | 4 | Ổn định tín hiệu sau detector B0 |
| B1_CO_CHE | 6 | 5 | k-of-N và EMA |
| B1_KET_QUA | 5 | 6 | Giảm phân mảnh tín hiệu trên video âm |
| B2_TRACKING | 7 | 7 | Theo dõi phương tiện và tạo cặp ứng viên |
| B2_LUAT | 8 | 8 | Bốn dấu hiệu nghi vấn, mỗi dấu hiệu 0,25 điểm |
| B2_KET_QUA | 9 | 9 | Chất lượng cảnh báo theo luật B2 |
| DU_LIEU_CAP | 10 | 10 | Tạo cửa sổ cặp xe và kiểm đề xuất nhãn |
| T0_LAST | 11 | 11 | Cấu trúc 21 giá trị tại trạng thái cuối |
| T0_AGG | 12 | 12 | Tổng hợp 13 biến thành 67 giá trị |
| SO_SANH_MLP_GRU | Mới | 13 | MLP nhận một bộ số, GRU nhận một chuỗi |
| B3_GRU | 13 | 14 | Đọc diễn biến theo từng bước quan sát |
| B3_TIMEAWARE | 14 | 15 | Cùng dịch chuyển, khác thời gian quan sát |
| THANH_PHAN_NHAN_E3 | Mới | 16 | Thành phần nhãn của 596 cửa sổ E3 |
| DOI_CHUNG_T0_B3 | 15 | 17 | Đối chứng bốn biểu diễn trên cùng dữ liệu |
| E0_E3 | 16 | 18 | Các đợt thí nghiệm dữ liệu và nhãn |
| FUSION_E3 | 17 | 19 | Hai cấu hình kết hợp đã khóa |
| NEW226_GIAO_THUC | 18 | 20 | Thời điểm va chạm, cửa sổ chấm và cảnh báo |
| E3_KET_QUA | 19 | 21 | Kết quả toàn pipeline E3 trên new226 |
| E4_TONG_QUAN | 20, 21 | 22 | Ba yếu tố được kiểm trước khi kết hợp |
| E4_KET_QUA | 22, 23, 24 | 23 | E4a-E4d tạo mức cải thiện nhỏ trên new226 |
| B0_HARDNEG | 25 | 24 | Âm khó chưa cải thiện B0 trong đối chứng này |
| SCENE_PHUONG_PHAP | 26 | 25 | Đổi đầu vào khi thiếu track hoặc cặp xe |
| SCENE_TRAIN | 27 | 26 | Encoder giữ nguyên, head nhỏ được học từ nhãn |
| SCENE_KIEM_TRA | 28 | 27 | Đối chiếu luồng chạy trước khi chấm kết quả |
| SCENE_KET_QUA | 29 | 28 | Scene-level và kết hợp spatial/context |
| SO_SANH_CAC_GIAI_DOAN | Mới | 29 | E3 - E4 - E5 trên cùng bộ đánh giá |
| TONG_KET | 30 | 30 | Đã hoàn thành và kết quả |

### Kiểm tra thực hiện theo từng yêu cầu

| Mã yêu cầu | Trang thực hiện trong v135 | Kết quả |
|---|---|---|
| 01a | 10 | Hoàn tất |
| 01b | 16 | Hoàn tất |
| 02 | 2 | Hoàn tất |
| 03 | 3 | Hoàn tất |
| 04 | 7 | Hoàn tất |
| 05 | 13 | Hoàn tất |
| 06 | 15 | Hoàn tất |
| 07 | 11, 12, 14, 15, 17 | Hoàn tất |
| 08 | 18 | Hoàn tất |
| 09 | 20 | Hoàn tất |
| 10a | 22 | Hoàn tất |
| 10b | 23 | Hoàn tất |
| 10c | 24 | Hoàn tất |
| 11 | 25, 28 | Hoàn tất |
| 12 | 23, 24, 27, 28, 30 | Hoàn tất |
| 13a | 25 | Hoàn tất |
| 13b | 26 | Hoàn tất |
| 13c | 27 | Hoàn tất |
| 14 | 29 | Hoàn tất |
| 15 | 30 | Hoàn tất |

Bản xuất đã qua kiểm tra 30 trang và 30 bookmark, bố cục không tràn/chồng nhãn; rà trực quan toàn bộ trang; đối chiếu độc lập 169 kiểm tra, gồm 75 giá trị phần trăm trên biểu đồ. Màu Precision xanh dương, Recall cam, F1 xanh ngọc; biểu đồ tỷ lệ dùng cùng trục 0-100%. Kết quả mô hình và PDF lịch sử giữ nguyên.

Hồ sơ nguồn, mã dựng và kiểm tra: [v135_dacn_reviewed_e5_slides](../outputs/system_evidence/v135_dacn_reviewed_e5_slides/). Tiến độ thực hiện ghi trong [WORKLOG](../WORKLOG.md).

## Điều chỉnh đã thực hiện trong v137 - tổng quan bốn phương án

Theo yêu cầu mới, nội dung audit của slide 10 v135 được bỏ khỏi bản trình chiếu; hồ sơ audit và kết quả lịch sử giữ nguyên. Thay vào đó là tổng quan ngắn bốn lựa chọn T0-last, T0-agg, B3-GRU, B3-TimeAware, chia hai nhóm MLP và GRU. Slide so sánh MLP/GRU chuyển từ trang 13 lên trang 11; T0-last và T0-agg chuyển xuống trang 12 và 13. GRU vẫn ở 14, TimeAware ở 15. Tổng cộng vẫn 30 trang.

Mục 01a đã hoàn thành ở bản v135 nhưng nội dung trình chiếu đó được thay thế theo yêu cầu mới; không tiếp tục yêu cầu giữ slide audit riêng trong bản hiện hành. Các bảng ánh xạ ở trên là lịch sử của v135; bảng dưới đây là thứ tự v137. Slide 16 bỏ câu phụ đề tham chiếu audit 28 cặp vì slide đó đã bị xóa; bảng số liệu 596 cửa sổ và mọi kết quả được giữ nguyên.

| Mã nội dung | Trang v135 | Trang v137 | Nội dung |
|---|---:|---:|---|
| BIA | 1 | 1 | DACN - Báo cáo nghiên cứu B0 đến E5 |
| TIEN_DO | 2 | 2 | Từ detector ảnh đến đánh giá sự kiện |
| KIEN_TRUC | 3 | 3 | Hai nhánh song song và khối kết hợp |
| B1_TONG_QUAN | 4 | 4 | Ổn định tín hiệu sau detector B0 |
| B1_CO_CHE | 5 | 5 | k-of-N và EMA |
| B1_KET_QUA | 6 | 6 | Giảm phân mảnh tín hiệu trên video âm |
| B2_TRACKING | 7 | 7 | Theo dõi phương tiện và tạo cặp ứng viên |
| B2_LUAT | 8 | 8 | Bốn dấu hiệu nghi vấn, mỗi dấu hiệu 0,25 điểm |
| B2_KET_QUA | 9 | 9 | Chất lượng cảnh báo theo luật B2 |
| TONG_QUAN_BON_MO_HINH | Thay trang 10 | 10 | Bốn phương án học từ chuyển động cặp xe |
| SO_SANH_MLP_GRU | 13 | 11 | MLP nhận một bộ số, GRU nhận một chuỗi |
| T0_LAST | 11 | 12 | Cấu trúc 21 giá trị tại trạng thái cuối |
| T0_AGG | 12 | 13 | Tổng hợp 13 biến thành 67 giá trị |
| B3_GRU | 14 | 14 | Đọc diễn biến theo từng bước quan sát |
| B3_TIMEAWARE | 15 | 15 | Cùng dịch chuyển, khác thời gian quan sát |
| THANH_PHAN_NHAN_E3 | 16 | 16 | Thành phần nhãn của 596 cửa sổ E3 |
| DOI_CHUNG_T0_B3 | 17 | 17 | Đối chứng bốn biểu diễn trên cùng dữ liệu |
| E0_E3 | 18 | 18 | Các đợt thí nghiệm dữ liệu và nhãn |
| FUSION_E3 | 19 | 19 | Hai cấu hình kết hợp đã khóa |
| NEW226_GIAO_THUC | 20 | 20 | Thời điểm va chạm, cửa sổ chấm và cảnh báo |
| E3_KET_QUA | 21 | 21 | Kết quả toàn pipeline E3 trên new226 |
| E4_TONG_QUAN | 22 | 22 | Ba yếu tố được kiểm trước khi kết hợp |
| E4_KET_QUA | 23 | 23 | E4a-E4d tạo mức cải thiện nhỏ trên new226 |
| B0_HARDNEG | 24 | 24 | Âm khó chưa cải thiện B0 trong đối chứng này |
| SCENE_PHUONG_PHAP | 25 | 25 | Đổi đầu vào khi thiếu track hoặc cặp xe |
| SCENE_TRAIN | 26 | 26 | Encoder giữ nguyên, head nhỏ được học từ nhãn |
| SCENE_KIEM_TRA | 27 | 27 | Đối chiếu luồng chạy trước khi chấm kết quả |
| SCENE_KET_QUA | 28 | 28 | Scene-level và kết hợp spatial/context |
| SO_SANH_CAC_GIAI_DOAN | 29 | 29 | E3 - E4 - E5 trên cùng bộ đánh giá |
| TONG_KET | 30 | 30 | Đã hoàn thành và kết quả |

Đã đồng bộ lời trình bày, câu chuyển và tham chiếu trong [kịch bản v137](../outputs/system_evidence/v137_model_overview_slide_revision/DACN_BC_KICH_BAN.txt). Bản PDF hiện hành đã kiểm 30 trang/30 bookmark, nội dung 28 trang còn lại giữ nguyên ngoài số trang, toàn bộ 8 biểu đồ và các hash nguồn lịch sử giữ nguyên; rà trực quan các trang thay đổi.

## Điều chỉnh v138 - bỏ hai slide, còn 28 trang

Theo yêu cầu mới, đã xóa SO_SANH_MLP_GRU (trang 11 v137) và NEW226_GIAO_THUC - Thời điểm va chạm, cửa sổ chấm và cảnh báo (trang 20 v137). Giữ trang tổng quan bốn phương án ở số 10, sau đó vào T0-last ở 11, T0-agg ở 12, GRU ở 13, TimeAware ở 14. Các bảng ánh xạ phía trên là lịch sử; bảng sau là thứ tự hiện hành. Không xóa hồ sơ phương pháp/giao thức hoặc thay đổi thí nghiệm.

| Mã nội dung | Trang v137 | Trang v138 | Nội dung |
|---|---:|---:|---|
| BIA | 1 | 1 | DACN - Báo cáo nghiên cứu B0 đến E5 |
| TIEN_DO | 2 | 2 | Từ detector ảnh đến đánh giá sự kiện |
| KIEN_TRUC | 3 | 3 | Hai nhánh song song và khối kết hợp |
| B1_TONG_QUAN | 4 | 4 | Ổn định tín hiệu sau detector B0 |
| B1_CO_CHE | 5 | 5 | k-of-N và EMA |
| B1_KET_QUA | 6 | 6 | Giảm phân mảnh tín hiệu trên video âm |
| B2_TRACKING | 7 | 7 | Theo dõi phương tiện và tạo cặp ứng viên |
| B2_LUAT | 8 | 8 | Bốn dấu hiệu nghi vấn, mỗi dấu hiệu 0,25 điểm |
| B2_KET_QUA | 9 | 9 | Chất lượng cảnh báo theo luật B2 |
| TONG_QUAN_BON_MO_HINH | 10 | 10 | Bốn phương án học từ chuyển động cặp xe |
| T0_LAST | 12 | 11 | Cấu trúc 21 giá trị tại trạng thái cuối |
| T0_AGG | 13 | 12 | Tổng hợp 13 biến thành 67 giá trị |
| B3_GRU | 14 | 13 | Đọc diễn biến theo từng bước quan sát |
| B3_TIMEAWARE | 15 | 14 | Cùng dịch chuyển, khác thời gian quan sát |
| THANH_PHAN_NHAN_E3 | 16 | 15 | Thành phần nhãn của 596 cửa sổ E3 |
| DOI_CHUNG_T0_B3 | 17 | 16 | Đối chứng bốn biểu diễn trên cùng dữ liệu |
| E0_E3 | 18 | 17 | Các đợt thí nghiệm dữ liệu và nhãn |
| FUSION_E3 | 19 | 18 | Hai cấu hình kết hợp đã khóa |
| E3_KET_QUA | 21 | 19 | Kết quả toàn pipeline E3 trên new226 |
| E4_TONG_QUAN | 22 | 20 | Ba yếu tố được kiểm trước khi kết hợp |
| E4_KET_QUA | 23 | 21 | E4a-E4d tạo mức cải thiện nhỏ trên new226 |
| B0_HARDNEG | 24 | 22 | Âm khó chưa cải thiện B0 trong đối chứng này |
| SCENE_PHUONG_PHAP | 25 | 23 | Đổi đầu vào khi thiếu track hoặc cặp xe |
| SCENE_TRAIN | 26 | 24 | Encoder giữ nguyên, head nhỏ được học từ nhãn |
| SCENE_KIEM_TRA | 27 | 25 | Đối chiếu luồng chạy trước khi chấm kết quả |
| SCENE_KET_QUA | 28 | 26 | Scene-level và kết hợp spatial/context |
| SO_SANH_CAC_GIAI_DOAN | 29 | 27 | E3 - E4 - E5 trên cùng bộ đánh giá |
| TONG_KET | 30 | 28 | Đã hoàn thành và kết quả |

Đã đánh lại số 28 trang và 28 bookmark; toàn bộ nội dung 28 trang giữ lại cùng 8 biểu đồ không thay đổi ngoài số trang. Đã đồng bộ [kịch bản 28 slide](../outputs/system_evidence/v138_remove_comparison_and_protocol_slides/DACN_BC_KICH_BAN.txt) và thay thế các bản xuất DACN_BC.pdf/DACN_BC_KICH_BAN.txt trong thư mục người dùng chỉ định.

## Điều chỉnh v139 - bỏ slide 22 của bản 28 trang

Đã bỏ B0_HARDNEG - Âm khó chưa cải thiện B0 trong đối chứng này (trang 22 v138). Bản hiện hành còn 27 trang. Trang 1-21 giữ vị trí; các trang 23-28 cũ trở thành 22-27. Kết quả E4 chuyển thẳng sang E5; tổng kết ở 27. Đã đồng bộ kịch bản, bỏ câu chuyển và tham chiếu tới slide bị xóa; không xóa kết quả/model B0 lịch sử.

| Mã nội dung | Trang v138 | Trang v139 |
|---|---:|---:|
| BIA | 1 | 1 |
| TIEN_DO | 2 | 2 |
| KIEN_TRUC | 3 | 3 |
| B1_TONG_QUAN | 4 | 4 |
| B1_CO_CHE | 5 | 5 |
| B1_KET_QUA | 6 | 6 |
| B2_TRACKING | 7 | 7 |
| B2_LUAT | 8 | 8 |
| B2_KET_QUA | 9 | 9 |
| TONG_QUAN_BON_MO_HINH | 10 | 10 |
| T0_LAST | 11 | 11 |
| T0_AGG | 12 | 12 |
| B3_GRU | 13 | 13 |
| B3_TIMEAWARE | 14 | 14 |
| THANH_PHAN_NHAN_E3 | 15 | 15 |
| DOI_CHUNG_T0_B3 | 16 | 16 |
| E0_E3 | 17 | 17 |
| FUSION_E3 | 18 | 18 |
| E3_KET_QUA | 19 | 19 |
| E4_TONG_QUAN | 20 | 20 |
| E4_KET_QUA | 21 | 21 |
| SCENE_PHUONG_PHAP | 23 | 22 |
| SCENE_TRAIN | 24 | 23 |
| SCENE_KIEM_TRA | 25 | 24 |
| SCENE_KET_QUA | 26 | 25 |
| SO_SANH_CAC_GIAI_DOAN | 27 | 26 |
| TONG_KET | 28 | 27 |
