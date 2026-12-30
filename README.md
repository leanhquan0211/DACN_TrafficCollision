# Phát hiện va chạm giao thông bằng YOLO

Đồ án chuyên ngành. Fine-tune một mô hình YOLO11 để nhận ra vùng va chạm xe trong video CCTV cố định, rồi báo động khi vùng đó xuất hiện đủ nhiều lần. Mỗi báo động được một mô hình ngôn ngữ thị giác (VLM) xem lại trước khi gửi cảnh báo.

```text
Huấn luyện   clip va chạm + clip bình thường → ảnh ghép ba thời điểm → fine-tune YOLO11 → best.pt
Sử dụng      video → ghép ba thời điểm → YOLO11 → vượt ngưỡng ở ít nhất 2/3 mẫu gần nhất → báo động
Xác minh     báo động → cắt clip ngắn → Qwen3-VL-4B → cảnh báo, hoặc lưu log nếu VLM rất chắc là không va chạm
```

Sơ đồ: [bản đơn giản](docs/SO_DO_PIPELINE_DON_GIAN.pdf), [bản chi tiết](docs/SO_DO_PIPELINE_YOLO.pdf).

## Ý tưởng chính

YOLO thường chỉ nhìn từng ảnh nên không thấy được chuyển động. Ở đây ba kênh màu của ảnh đầu vào được thay bằng ba ảnh xám tại `t`, `t - 0,2 giây` và `t - 0,4 giây`. Vật đứng yên có màu xám, vật đang chạy để lại viền màu. Kiến trúc YOLO giữ nguyên.

Ảnh dương lấy trong 0,5 giây kể từ lúc va chạm. Ảnh âm lấy từ trước và sau va chạm trong chính clip đó, cộng với clip bình thường.

## Kết quả

Mô hình được chọn là **`motion_s2`** (YOLO11s), vì có Strict F1 cao nhất trên validation. Tiêu chí này chốt trước khi train vòng 2 và giữ nguyên ở vòng 3. Ngưỡng và quy tắc k/n cũng chọn trên validation rồi khóa lại trước khi chấm test.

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

**Tập test mới SO-TAD (%).** Danh sách clip được khóa trước khi chạy bất kỳ mô hình nào, sau đó `motion_s2` được chấm đúng một lần bằng quy tắc đã khóa.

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

## Bước VLM xác minh

Khi YOLO báo động, chương trình lấy 8 ảnh từ 1,2 giây trước đến 1,6 giây sau, phóng to vùng nghi va chạm rồi hỏi Qwen3-VL-4B có va chạm hay không. Mô hình này dùng sẵn, không train thêm.

- **Cảnh báo** nếu VLM nói có, không chắc, hoặc bị lỗi. Gửi kèm thời điểm và vị trí.
- **Lưu log** nếu xác suất có va chạm dưới 1%, để người kiểm tra lại.

Kết quả với cùng mô hình `motion_s2` và cùng quy tắc YOLO. Cách nhìn và ngưỡng 1% chọn trên validation, khóa trước khi chấm các tập còn lại:

| Tập | Đúng | Báo nhầm | Precision (%) | Strict F1 (%) | F1 cửa sổ 2 giây (%) | Clip bình thường bị báo |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 38 → 31 | 33 → 14 | 53,5 → 68,9 | 38,97 → 36,69 | 46,15 → 46,15 | 0 → 0 trên 10 |
| SO-TAD, xe với xe | 21 → 21 | 33 → 20 | 38,9 → 51,2 | 28,38 → **31,11** | 48,65 → **51,85** | 9 → **0** trên 154 |
| new226 | 46 → 35 | 62 → 31 | 42,6 → 53,0 | **28,31** → 24,73 | **40,00** → 35,34 | 0 → 0 trên 9 |
| Cohort C | 2 → 2 | 24 → 3 | 7,7 → 40,0 | 7,69 → **12,90** | 15,38 → **19,35** | 13 → **0** trên 76 |
| SO-TAD, nhóm phụ | 14 → 13 | 48 → 38 | 22,6 → 25,5 | 14,29 → 14,05 | 39,80 → 38,92 | không có |

- **VLM giảm báo nhầm rõ rệt.** Trên ba tập test, số clip bình thường bị báo giảm từ 22 xuống 0 trên 239 clip.
- **F1 không tăng chắc chắn.** Gộp ba tập test, Strict F1 đổi -0,5 điểm (khoảng tin cậy 95%: -3,8 đến +2,9). Riêng SO-TAD +2,7 (-1,1 đến +7,0), new226 -3,6 (-8,3 đến +0,8).
- **VLM loại nhầm một số vụ thật**, nhiều nhất ở new226 (11 vụ), và không cứu được vụ YOLO bỏ sót.
- **Có thêm độ trễ:** phải chờ 1,6 giây để đủ hình, cộng khoảng 2,3 giây xử lý trên GPU T4. Độ trễ trong các bảng tính tại lúc YOLO báo động, chưa gồm khoảng này.
- Ba tập test đều đã mở từ trước, nên bảng này chỉ dùng để so có và không có VLM.

## Giới hạn

- Mô hình vẫn bỏ sót khoảng bốn trên năm vụ va chạm ở thước đo chặt, chưa dùng được cho cảnh báo thực tế.
- Cohort C vẫn rất yếu: đúng 2/26 va chạm. Với 26 va chạm, thứ hạng giữa các mô hình ở tập này không đáng tin.
- new226 và Cohort C đã được mở nhiều lần từ giai đoạn trước. Việc thêm clip bình thường ở vòng 2 cũng một phần do kết quả Cohort C của vòng 1. Kết luận cuối nên dựa vào SO-TAD.
- SO-TAD nay đã mở, không dùng lại làm test nguyên vẹn. Mốc va chạm là keyframe của tác giả, chưa kiểm được có đúng là lúc chạm đầu tiên hay không. Việc chia nhóm vụ do AI xem ảnh, không phải người gán nhãn. Clip bình thường phần lớn là cao tốc nước ngoài, có thể dễ hơn thực tế.
- Nhãn ảnh suy ra từ mốc va chạm và hộp của bộ ACCIDENT, không phải vẽ tay từng ảnh.
- Clip bình thường còn ít: 79 clip train, 10 clip validation, 9 clip trong new226.
- Quy tắc được chọn nghỉ 30 giây sau mỗi lần báo, gần bằng độ dài một clip. Trên video dài, số báo nhầm có thể khác.
- Mỗi cấu hình chỉ train một lần với một seed.
- Ngưỡng 1% của VLM rất thấp nên dễ đổi kết luận khi ảnh khác đi chút ít. Một báo động trong demo có xác suất 0,5% khi chấm hàng loạt nhưng 2,0% khi chạy từ video gốc.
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
kaggle/new_test/, so_tad/                   chuẩn bị và chấm tập test SO-TAD
kaggle/verify/, verify_test/                chọn cách dùng VLM, rồi so có và không có VLM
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

**Demo một video ngắn.** Cần có thư mục `outputs/motion_s2` trên máy:

```powershell
.\.venv\Scripts\python.exe -X utf8 src/predict_video.py video.mp4 --run outputs/motion_s2
```

Lệnh trên chỉ chạy YOLO và quy tắc k/n. Thêm `--verify` để chạy đủ bước VLM; bước này cần `transformers` và GPU khoảng 12 GB, nên chạy trên Kaggle. Ba demo có VLM nằm trong `outputs/demo/`, gồm video đã vẽ, các clip ngắn và `events.jsonl`.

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

## Phần đã lưu trữ

Toàn bộ code, tài liệu và nhật ký của giai đoạn trước (B1, B2, T0, B3, Fusion, E0–E5, dashboard, slide) nằm ở nhánh [`archive/full-research-2026-12-28`](https://github.com/leanhquan0211/DACN_TrafficCollision/tree/archive/full-research-2026-12-28). Xem một file cũ mà không cần đổi nhánh:

```powershell
git show archive/full-research-2026-12-28:WORKLOG.md
```

Nhật ký hiện tại: [WORKLOG.md](WORKLOG.md). Quy tắc làm việc: [AGENTS.md](AGENTS.md).
