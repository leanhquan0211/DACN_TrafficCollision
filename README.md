# Phát hiện va chạm giao thông bằng YOLO

Đồ án chuyên ngành. Fine-tune YOLO11 để nhận ra vùng va chạm xe trong video CCTV cố định, rồi báo động khi vùng đó xuất hiện đủ nhiều lần. Mỗi báo động được một mô hình ngôn ngữ thị giác (VLM) xem lại trước khi gửi cảnh báo.

```text
Huấn luyện   clip thật + clip mô phỏng → ảnh ghép ba thời điểm → fine-tune hai YOLO11s
Sử dụng      video → ghép ba thời điểm → điểm trung bình của hai YOLO11s → vượt ngưỡng ở ít nhất 2/3 mẫu gần nhất → báo động
Xác minh     báo động → cắt clip ngắn → Qwen3-VL-4B → cảnh báo, hoặc lưu log nếu VLM rất chắc là không va chạm
             nghi ngờ yếu (YOLO chưa đủ ngưỡng) → VLM xem lại → chỉ cảnh báo khi VLM chắc từ 95%
```

Sơ đồ: [bản đơn giản](docs/SO_DO_PIPELINE_DON_GIAN.pdf), [bản chi tiết](docs/SO_DO_PIPELINE_YOLO.pdf).

## Ý tưởng chính

YOLO thường chỉ nhìn từng ảnh nên không thấy được chuyển động. Ở đây ba kênh màu của ảnh đầu vào được thay bằng ba ảnh xám tại `t`, `t - 0,2 giây` và `t - 0,4 giây`. Vật đứng yên có màu xám, vật đang chạy để lại viền màu. Kiến trúc YOLO giữ nguyên.

Ảnh dương lấy trong 0,5 giây kể từ lúc va chạm. Ảnh âm lấy từ trước và sau va chạm trong chính clip đó, cộng với clip bình thường.

## Kết quả

Mô hình được chọn là **`duo`**: chạy hai YOLO11s trên cùng một ảnh rồi lấy trung bình độ tin cậy.

- `motion_s2` học từ video camera thật.
- `motion_mix` học cùng dữ liệu đó, trộn thêm 2.211 clip mô phỏng của bộ ACCIDENT.

Cặp mô hình, ngưỡng 0,44 và quy tắc 2/3 đều chọn trên validation, khóa trên Git trước khi chấm test.

**So với mô hình trước, chỉ tính YOLO.** Strict F1 chỉ tính đúng khi cảnh báo nằm trong 0,5 giây kể từ lúc va chạm.

| Tập | Đúng | Báo nhầm | Strict F1 (%) | F1 cửa sổ 2 giây (%) | Strict F1 thay đổi, khoảng tin cậy 95% |
|---|---:|---:|---:|---:|---:|
| Validation, 124 vụ | 38 → 46 | 33 → 28 | 38,97 → 46,46 | 46,15 → 53,54 | dùng để chọn |
| **SO-TAD, xe với xe, 94 vụ** | 21 → 27 | 33 → 26 | 28,38 → **36,73** | 48,65 → 54,42 | +8,4 (+0,6 đến +16,6) |
| new226, 217 vụ | 46 → 58 | 62 → 37 | 28,31 → **37,18** | 40,00 → 46,79 | +8,9 (+2,8 đến +14,7) |
| Cohort C, 26 vụ | 2 → 4 | 24 → 20 | 7,69 → **16,00** | 15,38 → 20,00 | +8,3 (-11,7 đến +29,3) |
| Gộp ba tập test | 69 → 89 | 119 → 83 | 26,29 → **34,97** | 40,00 → 46,37 | **+8,7 (+4,1 đến +13,1)** |
| SO-TAD, nhóm phụ, 134 vụ | 14 → 14 | 48 → 33 | 14,29 → 15,47 | 39,80 → 35,36 | +1,2 (-4,4 đến +7,0) |

- **Tìm được nhiều vụ hơn và báo nhầm ít hơn** trên cả ba tập test chính.
- **Không giúp nhóm phụ** (xe hai bánh, người đi bộ, xe tự gây tai nạn). Phần mô phỏng gần như chỉ có va chạm giữa các xe.
- Ba tập test đều đã mở trước đó, nhưng chưa được dùng để chọn cặp này.

### Các mô hình đơn, vòng 1 đến 3

`motion_s2` có Strict F1 cao nhất trên validation trong ba vòng đầu. Tiêu chí này chốt trước khi train vòng 2 và giữ nguyên ở vòng 3.

**Strict F1, thước đo chính (%).** Cảnh báo chỉ đúng khi nằm trong 0,5 giây kể từ lúc va chạm. Mọi cảnh báo khác đều là báo nhầm.

| Mô hình | Đầu vào | Validation, 134 clip | new226, 226 clip | Cohort C, 102 clip |
|---|---|---:|---:|---:|
| v126, bản phức tạp cũ | Nhiều mô hình ghép | – | 6,08 | 1,94 |
| `rgb` | Ảnh màu | 22,10 | 19,05 | 6,25 |
| `motion` | Ba thời điểm | 36,36 | **31,15** | 4,35 |
| **`motion_s2`** | Ba thời điểm, thêm ảnh âm | **38,97** | 28,31 | 7,69 |
| `motion_m2` | Như `motion_s2`, YOLO11m | 32,69 | 20,67 | 11,94 |
| `motion_960` | Như `motion_s2`, ảnh 960 | 35,07 | 24,58 | **13,33** |
| `motion_960_near` | Như `motion_960`, thêm ảnh sắp va chạm | 32,61 | 21,74 | 8,33 |

**`motion_s2` trên tập test SO-TAD (%).** Danh sách clip được khóa trước khi chạy bất kỳ mô hình nào, sau đó `motion_s2` được chấm đúng một lần bằng quy tắc đã khóa.

| Nhóm | Cảnh báo đúng khi nằm trong | Precision | Recall | F1 | Khoảng tin cậy 95% của F1 |
|---|---|---:|---:|---:|---:|
| **Xe với xe, số chính:** 94 va chạm, 154 clip bình thường | 0,5 giây (Strict F1) | 38,9 | 22,3 | **28,38** | 18,6–38,1 |
| | 2 giây | 66,7 | 38,3 | 48,65 | 38,0–58,8 |
| Nhóm phụ: 134 vụ xe hai bánh, xe tự gây tai nạn, người đi bộ, không nhìn rõ | 0,5 giây (Strict F1) | 22,6 | 10,4 | 14,29 | 7,8–21,4 |
| | 2 giây | 62,9 | 29,1 | 39,80 | 30,8–48,7 |

Ở nhóm chính, 9/154 clip bình thường bị báo nhầm, trung bình 0,85 cảnh báo mỗi phút. Nhóm phụ không có clip bình thường nên Precision không so được với nhóm chính. Khoảng tin cậy tính bằng bootstrap theo camera, 5.000 lần.

**F1 theo cách chấm cũ (%).** Cách này bỏ qua phần lớn báo nhầm trên clip có va chạm, giữ lại chỉ để so với mốc 56,76% của giai đoạn trước. Mỗi mô hình dùng quy tắc chọn riêng cho thước đo này.

| Mô hình | new226 | Số cảnh báo mỗi phút |
|---|---:|---:|
| v126 | 56,76 | 47,7 |
| `motion_s2` | 56,35 | 12,4 |
| `motion` | 54,02 | 13,2 |
| `motion_m2` | 50,78 | 9,4 |
| `rgb` | 39,88 | 11,7 |

Cách đọc hai bảng:

- **Ghép ba thời điểm có ích.** `rgb` và `motion` cùng cấu hình, trừ tăng cường màu phải tắt ở `motion`. Trên new226, `motion` hơn 12,1 điểm Strict F1 (khoảng tin cậy 95%: 4,5 đến 19,5).
- **Mốc 56,76% cũ cao phần lớn nhờ cách chấm.** v126 đạt mức đó khi báo gần 48 lần mỗi phút. Chấm chặt thì còn 6,08%. Chọn lại quy tắc cho v126 theo thước đo chặt cũng không giúp nó vượt 6,46% trên new226.
- **Thêm ảnh âm giảm báo nhầm.** Trên Cohort C, số clip bình thường bị báo giảm từ 39 xuống 13 trên 76 clip. Đổi lại, trên new226 `motion_s2` tìm được ít va chạm hơn `motion`: 21,2% so với 26,3%.
- **`motion_s2` và `motion` chưa khác nhau rõ.** Trên new226 chênh lệch là -2,8 điểm, khoảng tin cậy 95% từ -9,1 đến +3,5.
- **Ảnh 960 không giúp ích.** Trên validation, `motion_960` thấp hơn `motion_s2` 3,9 điểm (khoảng tin cậy 95%: -12,5 đến +4,7) và không bắt thêm va chạm nhỏ: 1/23 so với 2/23.
- **Kết quả giữ được trên dữ liệu mới.** Strict F1 của `motion_s2` là 28,38% trên SO-TAD và 28,31% trên new226.
- **Nhiều lần báo đúng vụ nhưng muộn.** Trên 94 vụ chính của SO-TAD có 21 vụ được báo trong 0,5 giây, thêm 15 vụ được báo sau 0,5–2 giây, và 49 vụ không báo gì.

Với quy tắc đã khóa (ngưỡng 0,45, 2/3 mẫu, nghỉ 30 giây), `motion_s2` trên new226 đạt Precision 42,6%, Recall 21,2%, trễ trung bình 0,21 giây ở các lần báo đúng.

### Vòng 4: thêm clip mô phỏng và gộp hai mô hình

Tông đuôi, quẹt ngang và ban đêm là chỗ yếu nhất của `motion_s2`. Phần mô phỏng của ACCIDENT có 794 vụ tông đuôi, 405 vụ quẹt ngang và 449 clip ban đêm, đã có sẵn mốc và hộp va chạm.

Để tránh chọn trúng một đỉnh may mắn, bảng này dùng Strict F1 trung bình trong khoảng ngưỡng ±0,05 trên validation:

| Phương án | Strict F1 trung bình quanh ngưỡng (%) |
|---|---:|
| `motion_s2` | 36,75 |
| `motion_pre`: học mô phỏng trước, rồi học ảnh thật | 40,92 |
| `motion_mix`: trộn mô phỏng với ảnh thật | 42,23 |
| **`duo`: `motion_s2` + `motion_mix`** | **46,14** |

`duo` đứng đầu trong 7 mô hình đơn và 21 cặp. Vì chọn từ 28 phương án nên điểm validation có thể hơi lạc quan.

## Bước VLM xác minh

Khi YOLO báo động, chương trình lấy 8 ảnh từ 0,6 giây trước đến 0,8 giây sau, cắt sát vùng nghi va chạm rồi hỏi Qwen3-VL-4B có xe nào chạm vào xe, người hoặc vật khác không. Mô hình này dùng sẵn, không train thêm.

- **Cảnh báo** nếu VLM nói có, không chắc, hoặc bị lỗi. Gửi kèm thời điểm và vị trí.
- **Lưu log** nếu xác suất có va chạm dưới 1,85%, để người kiểm tra lại.
- **Nghi ngờ yếu:** khi độ tin cậy của YOLO chỉ từ 0,30 đến 0,44, VLM vẫn xem lại. Chỉ cảnh báo nếu VLM chắc từ 95%, còn lại lưu log. Nhánh này do đồ án thêm, không có trong sơ đồ giảng viên yêu cầu; tắt bằng `rescue=None` trong `RULE` của `src/verify.py`.

Cách cắt, câu hỏi và ngưỡng 1,85% chọn trên 239 clip lấy từ tập train mà VLM chưa học. Nhánh nghi ngờ yếu chọn trên validation. Tất cả khóa trên Git trước khi chấm test.

**Strict F1 (%) của `duo` với bốn cách dùng VLM:**

| Tập | Chỉ YOLO | VLM cách cũ | VLM mới, chỉ lọc | **VLM mới, có nhánh nghi ngờ yếu** |
|---|---:|---:|---:|---:|
| Validation | 46,46 | 40,00 | 45,50 | **49,74** |
| SO-TAD, xe với xe | 36,73 | 34,33 | 40,00 | **40,79** |
| new226 | 37,18 | 30,00 | 37,50 | **40,13** |
| Cohort C | 16,00 | 18,18 | **21,05** | 19,51 |
| Gộp ba tập test | 34,97 | 30,43 | 36,93 | **38,67** |
| SO-TAD, nhóm phụ | 15,47 | 14,94 | 16,76 | **27,14** |

**Chi tiết, chỉ YOLO → luồng đầy đủ đang dùng:**

| Tập | Đúng | Báo nhầm | Precision (%) | F1 cửa sổ 2 giây (%) | Clip bình thường bị báo |
|---|---:|---:|---:|---:|---:|
| Validation | 46 → 48 | 28 → 21 | 62,2 → 69,6 | 53,54 → 54,92 | 0 → 0 trên 10 |
| SO-TAD, xe với xe | 27 → 31 | 26 → 27 | 50,9 → 53,4 | 54,42 → 57,89 | 6 → **0** trên 154 |
| new226 | 58 → 64 | 37 → 38 | 61,1 → 62,7 | 46,79 → 48,90 | 0 → 0 trên 9 |
| Cohort C | 4 → 4 | 20 → 11 | 16,7 → 26,7 | 20,00 → 29,27 | 9 → **1** trên 76 |
| Gộp ba tập test | 89 → 99 | 83 → 76 | 51,7 → 56,6 | 46,37 → 50,00 | 15 → **1** trên 239 |
| SO-TAD, nhóm phụ | 14 → 27 | 33 → 38 | 29,8 → 41,5 | 35,36 → 50,25 | không có |

- **Hơn rõ so với cách dùng VLM cũ:** gộp ba tập test tăng 8,2 điểm (khoảng tin cậy 95%: +2,8 đến +13,7).
- **So với chỉ YOLO thì tăng 3,7 điểm nhưng chưa chắc chắn** (-1,2 đến +8,4). Nếu chỉ lọc, không có nhánh nghi ngờ yếu, mức tăng là 2,0 điểm (+0,1 đến +4,1).
- **Nhánh nghi ngờ yếu giúp nhiều nhất ở nhóm phụ** (xe hai bánh, người đi bộ, xe tự gây tai nạn): +11,7 điểm so với chỉ YOLO (+4,7 đến +19,1). Trên ba tập chính, lợi ích riêng của nhánh này chưa rõ: +1,7 (-2,9 đến +6,3).
- **Vì sao cách cũ kém:** khung phóng to quá rộng nên chỗ va chạm chỉ chiếm một góc, các ảnh cách nhau 0,4 giây dễ nhảy qua lúc chạm, và câu hỏi nhắc sẵn rằng xe chạy sát nhau không phải va chạm.
- **Có thêm độ trễ:** phải chờ 0,8 giây để đủ hình, cộng khoảng 2,3 giây xử lý trên GPU T4. Độ trễ trong các bảng tính tại lúc YOLO báo động, chưa gồm khoảng này.
- Khoảng tin cậy tính bằng bootstrap theo camera hoặc video gốc, 5.000 lần. Các tập test đều đã mở từ trước, chỉ dùng để so các cách dùng VLM.

## Giới hạn

- Ở thước đo chặt, mô hình vẫn bỏ sót khoảng ba trên bốn vụ va chạm, chưa dùng được cho cảnh báo thực tế.
- Chạy hai mô hình nên phần YOLO tốn gấp đôi thời gian tính.
- Cohort C vẫn rất yếu: đúng 4/26 va chạm. Với 26 va chạm, thứ hạng giữa các mô hình ở tập này không đáng tin.
- new226 và Cohort C đã được mở nhiều lần từ giai đoạn trước. Việc thêm clip bình thường ở vòng 2 cũng một phần do kết quả Cohort C của vòng 1. Kết luận cuối nên dựa vào SO-TAD.
- SO-TAD nay đã mở, không dùng lại làm test nguyên vẹn. Mốc va chạm là keyframe của tác giả, chưa kiểm được có đúng là lúc chạm đầu tiên hay không. Việc chia nhóm vụ do AI xem ảnh, không phải người gán nhãn. Clip bình thường phần lớn là cao tốc nước ngoài, có thể dễ hơn thực tế.
- Nhãn ảnh suy ra từ mốc va chạm và hộp của bộ ACCIDENT, không phải vẽ tay từng ảnh.
- Clip bình thường còn ít: 79 clip train, 10 clip validation, 9 clip trong new226.
- Quy tắc được chọn nghỉ 30 giây sau mỗi lần báo, gần bằng độ dài một clip. Trên video dài, số báo nhầm có thể khác.
- Mỗi cấu hình chỉ train một lần với một seed.
- Ngưỡng 1,85% của VLM rất thấp nên dễ đổi kết luận khi ảnh khác đi chút ít.
- Một cảnh báo nhầm có thể làm mất vụ thật ngay sau đó, vì hệ thống nghỉ 30 giây. Ví dụ `ALFF5620ljk_8_00`: báo nhầm ở giây 4,44 nên bỏ lỡ va chạm ở giây 8,1.
- "Gửi cảnh báo" hiện là in ra màn hình và ghi vào `events.jsonl`, chưa nối với tin nhắn hay hệ thống ngoài.

## Cấu trúc

```text
data/clips.csv           danh sách 2.198 clip và cách chia tập
data/so_tad_test.csv     danh sách tập test SO-TAD đã khóa
configs/*.yaml           cấu hình của từng lần train
src/prepare_data.py      1. biến clip thành ảnh
src/train.py             2. fine-tune YOLO
src/evaluate.py          3. chọn quy tắc trên validation rồi chấm test
src/verify.py            4. VLM xác minh báo động
src/predict_video.py     5. demo cả luồng trên một video
src/common.py            ghép ảnh, quy tắc cảnh báo, cách chấm
kaggle/prepare/          chạy bước 1 trên Kaggle (CPU)
kaggle/train/            chạy bước 2 và 3 trên Kaggle (GPU T4 x2)
kaggle/prepare_960/, clips_960/, train_3/   vòng 3 với ảnh 960
kaggle/prepare_syn/, train_4/, duo_test/    vòng 4: clip mô phỏng, train, chấm cặp được chọn
kaggle/new_test/, so_tad/                   chuẩn bị và chấm tập test SO-TAD
kaggle/verify/, verify_test/                cách dùng VLM đầu tiên
kaggle/verify_2/, vlm_test_2/, demo/        chọn lại cách dùng VLM, chấm test, chạy demo
tests/                   kiểm phần logic, không cần GPU
docs/                    sơ đồ và báo cáo PDF
reference/               tài liệu tham khảo và thuật ngữ
outputs/                 kết quả, chỉ nằm trên máy
```

## Cách chạy

Cài đặt trên máy (Windows, Python 3.12) và chạy test:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests
```

**Demo một video ngắn.** Cần có `outputs/duo`, `outputs/motion_s2` và `outputs/motion_mix` trên máy:

```powershell
.\.venv\Scripts\python.exe -X utf8 src/predict_video.py video.mp4 --run outputs/duo
```

Lệnh trên chỉ chạy YOLO và quy tắc k/n. Thêm `--verify` để chạy đủ bước VLM; bước này cần `transformers` và GPU khoảng 12 GB, nên chạy trên Kaggle. Các demo có VLM nằm trong `outputs/demo_duo_vlm_2/`, gồm video đã vẽ, các clip ngắn và `events.jsonl`.

**Chuẩn bị dữ liệu, train và đánh giá** chỉ chạy trên Kaggle bản miễn phí. Script trên Kaggle tự lấy code từ nhánh `yolo-only`, nên phải push code trước:

```powershell
kaggle kernels push -p kaggle/prepare    # xong bước này mới chạy bước sau
kaggle kernels push -p kaggle/train
kaggle kernels output laqun0211/dacn-yolo-train -p <thư mục>
```

**Lần train mới:** sao chép một file trong `configs/`, đổi `name`, rồi sửa `CONFIGS` trong `kaggle/train/train.py`. Vòng 2 dùng khoảng 6,3 giờ GPU, phần lớn cho YOLO11m; riêng YOLO11s cần khoảng 2,3 giờ.

**Tính lại điểm** từ kết quả đã lưu, không cần GPU:

```powershell
.\.venv\Scripts\python.exe -X utf8 src/evaluate.py score --run outputs/motion_s2
```

**Gộp hai mô hình đã chấm** và chọn ngưỡng trên validation:

```powershell
.\.venv\Scripts\python.exe -X utf8 src/evaluate.py fuse --run outputs/<tên mới> --members outputs/motion_s2 outputs/motion_mix
```

## Phần đã lưu trữ

Toàn bộ code, tài liệu và nhật ký của giai đoạn trước (B1, B2, T0, B3, Fusion, E0–E5, dashboard, slide) nằm ở nhánh [`archive/full-research-2026-12-28`](https://github.com/leanhquan0211/DACN_TrafficCollision/tree/archive/full-research-2026-12-28). Xem một file cũ mà không cần đổi nhánh:

```powershell
git show archive/full-research-2026-12-28:WORKLOG.md
```

Nhật ký hiện tại: [WORKLOG.md](WORKLOG.md). Quy tắc làm việc: [AGENTS.md](AGENTS.md).
