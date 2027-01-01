# Nhật ký và bàn giao: hướng YOLO đơn giản

Đọc file này là đủ để làm tiếp. Nhánh `yolo-only`, giờ theo Asia/Bangkok. Không cần đọc nhật ký cũ, trừ khi phải tra lại B1, B2, T0, B3, Fusion hoặc E0–E5.

## 1. Tóm tắt

- **Bài toán:** nhận video CCTV cố định, báo khi có va chạm xe, kèm thời điểm và vị trí.
- **Cách làm:** ghép ba thời điểm của video vào một ảnh → hai YOLO11s fine-tune, lấy điểm trung bình → quy tắc báo động k/n → VLM xác minh → cảnh báo hoặc lưu log.
- **Yêu cầu của giảng viên:** sơ đồ phải có bước cắt clip ngắn và VLM xác minh (ví dụ Qwen3-VL). Có va chạm, không chắc hoặc VLM lỗi thì cảnh báo; không va chạm thì lưu log.
- **Đang ở đâu:** đã train bốn vòng. Mô hình được chọn là `duo` (`motion_s2` + `motion_mix`), khóa ở `configs/duo.yaml`. Bước VLM và demo cả luồng đã chạy với `duo`.
- **Kết quả, chỉ YOLO:** Strict F1 46,46% trên validation, **36,73% trên SO-TAD**, 37,18% trên new226, 16,00% trên Cohort C. Gộp ba tập test tăng 8,7 điểm so với `motion_s2`. Hơn hẳn bản phức tạp cũ (6,08% trên new226) nhưng còn bỏ sót nhiều, chưa dùng được thực tế.
- **Luồng đầy đủ có VLM (đang dùng):** Strict F1 49,74% trên validation, **40,79% trên SO-TAD**, 40,13% trên new226, 19,51% trên Cohort C. Gộp ba tập test: chỉ YOLO 34,97%, có VLM 38,67%; clip bình thường bị báo giảm từ 15 xuống 1 trên 239. Mức tăng so với chỉ YOLO chưa chắc chắn (-1,2 đến +8,4).
- **Việc kế tiếp:** người dùng muốn tiếp tục tăng điểm, chưa viết báo cáo (mục 5).

## 2. Phương pháp

| Bước | Làm gì | File |
|---|---|---|
| Chia tập | 2.198 clip, clip cùng video gốc chỉ nằm trong một tập | `data/clips.csv` |
| Tạo ảnh | Lấy 10 mẫu mỗi giây. Ảnh xám tại `t`, `t - 0,2 giây`, `t - 0,4 giây` đặt vào ba kênh màu | `src/prepare_data.py` |
| Train | YOLO11s từ trọng số COCO, một lớp `accident`, ảnh 640, 20 epoch | `src/train.py`, `configs/motion_s2.yaml` |
| Chọn quy tắc | Thử ngưỡng, k/n và thời gian nghỉ trên validation, giữ bộ có Strict F1 cao nhất | `src/evaluate.py` |
| Chấm test | Dùng đúng quy tắc đã khóa | `src/evaluate.py` |
| Xác minh | Lấy 8 ảnh quanh báo động, cắt sát vùng nghi va chạm, hỏi Qwen3-VL-4B có chạm nhau không | `src/verify.py` |
| Demo | Chạy cả luồng, lưu video, clip ngắn và `events.jsonl` | `src/predict_video.py` |

- **Quy tắc đang dùng:** độ tin cậy trung bình của hai mô hình trên 0,44 ở ít nhất 2 trong 3 mẫu gần nhất, sau mỗi lần báo nghỉ 30 giây. Có VLM thì 30 giây tính từ lần cảnh báo đã gửi.
- **Quy tắc VLM:** báo động chỉ bị giữ lại trong log khi xác suất có va chạm dưới 1,85%. Nghi ngờ yếu (YOLO từ 0,30 đến 0,44) chỉ được cảnh báo khi VLM từ 95% (`RULE` trong `src/verify.py`). Nhánh nghi ngờ yếu không có trong sơ đồ của giảng viên, tắt bằng `rescue=None`.
- **Strict F1, thước đo chính:** cảnh báo chỉ đúng khi nằm trong 0,5 giây kể từ lúc va chạm, mọi cảnh báo khác là báo nhầm.
- **`legacy_f1`:** cách chấm cũ, bỏ qua phần lớn báo nhầm. Chỉ dùng để so với mốc 56,76%.

### Dữ liệu

| Tập | Số clip | Nguồn |
|---|---:|---|
| train | 1.736, còn 1.707 sau khi loại clip có nền gần trùng clip chấm | ACCIDENT 1.650 va chạm, TAD 86 bình thường |
| val | 134 | ACCIDENT 124 va chạm, TAD 10 bình thường |
| test_new226 | 226 | 217 va chạm, 9 bình thường |
| test_c (Cohort C) | 102 | 26 va chạm, 76 bình thường |

Số ảnh từ một clip va chạm: 5–6 ảnh dương trong 0,5 giây từ lúc va chạm, tối đa 11 ảnh âm trước và sau đó. Clip bình thường cho tối đa 60 ảnh âm khi train, 16 khi kiểm. Nhãn suy ra từ mốc va chạm và hộp của ACCIDENT, không vẽ tay từng ảnh.

### Kết quả các lần train

| Mô hình | Khác gì | Strict F1 val | new226 | Cohort C |
|---|---|---:|---:|---:|
| `rgb` | Ảnh màu thường, làm đối chứng | 22,10 | 19,05 | 6,25 |
| `motion` | Ảnh ba thời điểm | 36,36 | 31,15 | 4,35 |
| **`motion_s2`** | Thêm 69 clip bình thường và nhiều ảnh âm hơn | **38,97** | 28,31 | 7,69 |
| `motion_m2` | Dữ liệu như `motion_s2`, YOLO11m | 32,69 | 20,67 | 11,94 |
| `motion_960` | Như `motion_s2`, ảnh 960 | 35,07 | 24,58 | 13,33 |
| `motion_960_near` | Như `motion_960`, thêm ảnh từ 1,0 đến 0,3 giây trước va chạm | 32,61 | 21,74 | 8,33 |
| **`duo`** | Trung bình `motion_s2` và `motion_mix` (trộn thêm 2.211 clip mô phỏng) | **46,46** | **37,18** | **16,00** |

Bảng đầy đủ, khoảng tin cậy và giới hạn nằm trong [README.md](README.md).

## 3. Cái gì nằm ở đâu

| Nội dung | Vị trí | Có trên Git |
|---|---|---|
| Code, config, danh sách clip, test | Nhánh `yolo-only` | Có |
| Mô hình, điểm từng mẫu, log train | `outputs/<tên>/` trên máy; vòng 2 còn ở Output của `laqun0211/dacn-yolo-train`, vòng 3 ở `laqun0211/dacn-yolo-train-3`, điểm SO-TAD ở `laqun0211/dacn-yolo-so-tad`, điểm VLM ở `laqun0211/dacn-yolo-verify` và `dacn-yolo-verify-test`; vòng 4 ở `dacn-yolo-train-4`, điểm test của `duo` ở `dacn-yolo-duo-test`; cách hỏi VLM mới ở `dacn-yolo-verify-2` và `dacn-yolo-vlm-test-2` | Không |
| Ảnh ghép đã tạo (`motion.zip`, `rgb.zip`, `clips.zip`) | Output của notebook riêng tư `laqun0211/dacn-yolo-prepare` | Không |
| Script dựng hai sơ đồ PDF | `outputs/pipeline_diagram/` trên máy | Không |
| Video gốc ACCIDENT, TAD | `data_raw/` trên máy (một phần), Kaggle và link tác giả | Không |
| Toàn bộ hướng cũ | Nhánh `archive/full-research-2026-12-28` | Có |

**CADP, STTAD, SO-TAD trên máy chỉ là mẫu thử:** CADP có 1 video, SO-TAD có 7 video, STTAD không có video. Muốn dùng làm test phải tìm và tải thêm. SO-TAD đầy đủ nặng khoảng 27 GB, nên xử lý trên Kaggle.

## 4. Cách chạy và lỗi đã gặp

Kiểm nhanh trên máy: `.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests` (26 test).

Chạy trên Kaggle, theo đúng thứ tự:

```powershell
$env:PYTHONUTF8 = '1'
$k = '.tmp\kaggle_cli_env\Scripts\kaggle.exe'
git push                                   # notebook tự lấy code từ nhánh yolo-only trên GitHub
& $k kernels push -p kaggle/prepare        # chỉ cần khi đổi data/clips.csv hoặc src/prepare_data.py
& $k kernels push -p kaggle/train          # sửa CONFIGS trong kaggle/train/train.py trước
& $k quota                                 # giờ GPU còn lại
```

Chờ train xong mà không cần hỏi mô hình AI liên tục:

```powershell
do { Start-Sleep 120; $st = (& $k kernels status laqun0211/dacn-yolo-train) -join ' ' } until ($st -match 'COMPLETE|ERROR|CANCEL')
$st
& $k kernels output laqun0211/dacn-yolo-train -p <thư mục tạm>
```

Sau đó chép vào `outputs/<tên>/`, không ghi đè thư mục đã có.

- **Báo "Permission denied" khi xem trạng thái:** thường do token hết hạn, không phải lượt train hỏng. Token sống 12 giờ và CLI chỉ tự làm mới sau khi quá hạn 30 phút. Chờ hết khoảng đó hoặc gọi `KaggleCredentials.refresh_access_token()`. Không in token.
- **`kernels output -W` không tải gì:** không đặt `-W` ở cuối lệnh.
- **Log chỉ xem được khi lượt chạy đã kết thúc.**
- **Thời gian GPU:** vòng YOLO11s khoảng 2,3 giờ. YOLO11m mất gần 6 giờ và không tốt hơn. Vòng 3 với ảnh 960 mất 7,5 giờ. VLM mất khoảng 2,3 giây cho mỗi báo động trên T4.
- **VLM không chạy trên máy người dùng** (GPU 4 GB). Demo có `--verify` phải chạy trên Kaggle.
- **Muốn tạo lại dữ liệu vòng 1:** dùng commit `b4cfd68b`.

## 5. Tiến độ và việc tiếp theo

| Việc | Trạng thái |
|---|---|
| Chia tập, tạo ảnh, code train và chấm | Xong |
| Vòng 1: so ảnh màu với ảnh ba thời điểm | Xong |
| Vòng 2: thêm ảnh âm, thử mô hình lớn hơn | Xong, chọn `motion_s2` |
| Demo và hai sơ đồ trong `docs/` | Xong |
| Tập test mới SO-TAD (`data/so_tad_test.csv`) | Đã chấm `motion_s2` một lần: Strict F1 28,38% |
| Xem lỗi trên validation (86/124 va chạm chưa báo đúng lúc) | Xong |
| Vòng 3: `motion_960` và `motion_960_near` | Xong, không vượt 38,97% nên giữ `motion_s2` |
| Bước VLM xác minh, cắt clip, lưu log, demo cả luồng | Xong |
| Hai sơ đồ PDF có bước VLM | Xong |
| Vòng 4: thêm 2.211 clip mô phỏng (`motion_mix`, `motion_pre`), rồi gộp hai mô hình | Xong, chọn `duo` |
| Sửa cách hỏi VLM, thêm nhánh nghi ngờ yếu, chấm test | Xong |
| Vòng 5: ảnh 960, YOLO26s và đổi seed, cùng dữ liệu `motion_mix` | Đang làm |
| Báo cáo và slide theo hướng mới | Chưa làm, bản v142 vẫn là hướng cũ |

Hướng tiếp theo:

1. **Vòng 5, đang làm:** `motion_mix_960`, `motion_mix_26` (YOLO26s) và `motion_mix_b` (đổi seed). Tiêu chí chọn ở nhật ký 01/01/2027.
2. **Không cần làm tiếp:** rút ngắn thời gian nghỉ khi VLM không chắc. Đã tính trên validation, vẫn 48 vụ đúng, báo nhầm không giảm.
3. **Viết báo cáo** khi người dùng yêu cầu. Dùng SO-TAD làm kết quả chính, new226 và Cohort C để đối chiếu.

### Tập test mới SO-TAD

- Nguồn: [SO-TAD](https://huggingface.co/datasets/cccccxy/so-tad), mốc va chạm là keyframe của tác giả. Chuẩn bị bằng `kaggle/new_test/` (CPU). Ảnh nằm ở Output của `laqun0211/dacn-yolo-new-test`, cạnh dài 640, đã cắt viền đen. Mô hình 960 phải tạo lại ảnh ở cạnh dài 960 từ cùng danh sách.
- `main`: 94 vụ xe với xe và 154 clip bình thường (51 phút). `extra`: 134 vụ khác (xe hai bánh, người đi bộ, xe tự đâm, hoặc không nhìn rõ).
- Đã loại: 24 clip có nền giống dữ liệu cũ (tương quan từ 0,84), 12 clip cùng nguồn YouTube với ACCIDENT, 12 vụ có mốc cách đầu hoặc cuối clip dưới 0,5 giây, 4 clip quay cùng một vụ, và các clip bình thường vượt quá 3 clip mỗi camera.
- Phân loại do AI xem 5 ảnh quanh mốc của từng vụ, không phải người gán nhãn. Clip bình thường phần lớn là cao tốc nước ngoài, khác camera với các vụ va chạm, nên có thể dễ hơn thực tế.

- Kết quả `motion_s2`, chấm một lần: nhóm `main` đúng 21/94 vụ, 33 báo nhầm, Precision 38,9%, Recall 22,3%, Strict F1 28,38% (khoảng tin cậy 95% 18,6–38,1, bootstrap theo camera). 9/154 clip bình thường bị báo. Nhóm `extra`: 14/134 vụ, Strict F1 14,29%.
- Nới cửa sổ lên 2 giây: `main` 48,65%, `extra` 39,80%. Trong 94 vụ `main`: 49 vụ không báo gì, 15 vụ báo muộn 0,5–2 giây.
- Không chấm mô hình khác trên SO-TAD để tránh chọn mô hình theo test.

### Bước VLM xác minh với `motion_s2` (trước vòng 4)

| Tập | Strict F1 không VLM → có VLM | Báo nhầm | Clip bình thường bị báo |
|---|---:|---:|---:|
| Validation | 38,97 → 36,69 | 33 → 14 | 0 → 0 |
| SO-TAD `main` | 28,38 → 31,11 | 33 → 20 | 9 → 0 |
| new226 | 28,31 → 24,73 | 62 → 31 | 0 → 0 |
| Cohort C | 7,69 → 12,90 | 24 → 3 | 13 → 0 |

- Dò lưới trên validation theo Strict F1 chọn "không lọc", ở cả hai cách nhìn (toàn khung và phóng to). Nới ngưỡng YOLO rồi để VLM lọc cũng không vượt 38,97%.
- Vẫn dùng VLM vì giảng viên yêu cầu và vì nó giảm báo nhầm. Ngưỡng 1% được chọn sau khi xem thêm vùng gần 0 trên validation, khóa ở commit `acd68595` trước khi chấm test.
- Gộp ba tập test: Strict F1 đổi -0,5 điểm (khoảng tin cậy 95% -3,8 đến +2,9). Không kết luận VLM làm F1 tốt hơn.
- Các tập test đều đã mở, chỉ dùng để so có và không có VLM.

### Lỗi của `motion_s2` trên validation

- 53 vụ không báo gì, 17 vụ báo lệch quá 2 giây, 9 vụ báo sớm trong 2 giây trước va chạm, 7 vụ báo muộn 0,5–2 giây.
- Vùng va chạm rộng dưới 40 điểm ảnh (ở ảnh 640): đúng 2/23 vụ; từ 110 điểm ảnh: 24/45. Tông đuôi và quẹt ngang: 3/45; đâm ngang hông: 28/63. Đêm: 8/43; ngày: 30/81.
- Báo sớm và báo muộn đa số đúng chỗ va chạm. Báo lệch quá 2 giây thì 14/17 vụ sai chỗ.
- Đổi thời gian nghỉ không làm F1 tăng. Khoảng 91% video ACCIDENT train có cạnh dài từ 960, nên vòng 3 tăng ảnh lên 960.

## 6. Quy tắc phải giữ

- Train, giải mã video hàng loạt và chấm hàng loạt chỉ chạy trên Kaggle miễn phí, không chạy trên máy người dùng. Demo một clip ngắn thì được.
- Chọn mô hình, ngưỡng và quy tắc chỉ trên validation. new226 và Cohort C đã mở nhiều lần, không gọi là test nguyên vẹn.
- Không ghi đè kết quả cũ. Mỗi lần train có `name` mới. Nếu dùng dừng sớm thì chỉ cho phép sau hơn 20 epoch.
- Không thêm lại B2, T0, B3, Fusion hay dashboard khi chưa có yêu cầu.
- Tiến độ chỉ ghi ở file này. Quy tắc đầy đủ ở [AGENTS.md](AGENTS.md).
- Người dùng muốn câu trả lời tiếng Việt, đơn giản, và hạn chế bị hỏi xác nhận.

**Quy ước trình bày/slide người dùng chốt 24/12/2026:** Mốc báo cáo trước là bản 14 slide khi B0 V11 đã xong, B1 chẩn đoán và B2 chưa hoàn chỉnh; T0/B3 chưa triển khai. Giải thích B/T/E và train/validation/evaluation trước; mỗi phương pháp trình bày làm gì → dữ liệu/nhãn nào → làm bằng cách nào → kết quả thực và đơn vị/tập chấm → thay đổi so với bước trước, nêu rõ nối tiếp/song song/kết hợp hay cải tiến đã được chứng minh. Slide theo đúng luồng này, bổ sung biểu đồ số liệu có tên tập, metric, đơn vị, ngưỡng và nguồn; không so mAP ảnh/PR-AUC cửa sổ/Strict F1 sự kiện như cùng một số. Giải thích điểm cần rà nhãn thủ công, nguồn phù hợp/không phù hợp theo nhiệm vụ và lý do mở E4. Tạm tập trung new226 theo yêu cầu để giải thích; không đổi protocol hoặc tự chọn model theo test. Chỉ tạo/sửa slide khi người dùng yêu cầu.

## 7. Cần biết gì từ hướng cũ

- Hướng cũ ghép nhiều mô hình: YOLOv8s phát hiện va chạm trên ảnh (B0), lọc theo thời gian (B1), quy tắc chuyển động xe (B2), mạng học theo thời gian (T0, B3) và các thí nghiệm E0–E5. Đã dừng vì quá phức tạp.
- Mốc để so sánh trên new226, theo cách chấm cũ: YOLO từng frame 1,63%; YOLO với quy tắc 3/5 frame 13,23%; bản tốt nhất v126 56,76%.
- v126 đạt 56,76% khi báo 47,7 lần mỗi phút. Theo Strict F1 chỉ còn 6,08%, vì vậy hướng mới đổi thước đo chính.
- mAP50 67,85–70,64% của YOLOv8s cũ đo trên bộ ảnh khác, không so trực tiếp với mAP50 của hướng mới.
- Tra cứu khi cần: `git show archive/full-research-2026-12-28:WORKLOG.md`.

## 8. Nhật ký

- **2026-12-28T23:33:38+07:00** — Thu gọn dự án theo yêu cầu người dùng.
  - Lưu toàn bộ mã nguồn, tài liệu và nhật ký cũ lên nhánh archive, commit `2eae74ac`. Clone lại từ GitHub để đối chiếu: 806/806 file, cùng tree hash.
  - Tạo nhánh `yolo-only`: 787 file cũ rời khỏi thư mục làm việc, thay bằng code gọn trong `src/`. `main` giữ nguyên.
  - Đã kiểm: 16 unit test đạt; bộ ảnh trên máy (2.680) và bộ trên Kaggle (2.988) không có lỗi nhãn hay lộ dữ liệu; demo và chấm video chạy đúng với model giả. Chưa chạy notebook trên Kaggle, chưa train.
  - Phát hiện: tập train có 1.122 ảnh dương đều từ ACCIDENT, chỉ 19 ảnh âm cùng nguồn này. Đây là lý do ưu tiên ảnh âm cùng cảnh cho lần B.
  - Dữ liệu, trọng số và `outputs/` không nằm trên Git nên chưa xóa.
- **2026-12-29** — Chuyển sang YOLO11 với ảnh ghép ba thời điểm, train hai vòng trên Kaggle miễn phí (T4 x2). Ghi lúc 2026-12-29T12:30:00+07:00.
  - Bỏ kế hoạch lần A/B với YOLOv8s ở mục trên. Lý do: ảnh đơn không cho YOLO thấy chuyển động, và ảnh âm cùng cảnh đã có sẵn trong chính clip va chạm.
  - Căn cứ: ghép nhiều frame cho YOLO (arXiv 2506.20550), bộ dữ liệu ACCIDENT (arXiv 2604.09819), lời giải thắng cuộc thi ACCIDENT ở CVPR 2026 (arXiv 2605.29325). Số khung, khoảng cách 0,2 giây, cách lấy ảnh âm và quy tắc cảnh báo là lựa chọn của đồ án, không phải tái lập paper.
  - Thước đo chính là Strict F1. Cách chấm cũ bỏ qua phần lớn báo nhầm trên clip có va chạm: v126 đạt 56,76% khi báo 47,7 lần mỗi phút, chấm chặt còn 6,08%.
  - Vòng 1, 2,29 giờ GPU: Strict F1 validation/new226 là 22,10%/19,05% với `rgb` và 36,36%/31,15% với `motion`.
  - Vòng 2, 6,33 giờ GPU: thêm 69 clip TAD bình thường và lấy tới 60 ảnh âm mỗi clip bình thường. `motion_s2` đạt 38,97%/28,31%, `motion_m2` đạt 32,69%/20,67%.
  - Chọn `motion_s2` theo Strict F1 trên validation, tiêu chí chốt trước khi train vòng 2. Trên new226, `motion` cao hơn 2,8 điểm nhưng khoảng tin cậy 95% của chênh lệch chứa 0 (bootstrap theo video gốc, 5.000 lần). Không đổi lựa chọn theo test.
  - Mỗi lần train đủ 20 epoch, không dừng sớm. `motion_m2` lớn hơn nhưng không tốt hơn.
  - Đã kiểm: 16 unit test đạt; demo trên một clip validation báo tại 2,82 giây, khớp điểm chấm trên Kaggle.
  - Còn 21,38 giờ GPU miễn phí tới 02/01/2027.
- **2026-12-30T11:18:13+07:00** — Viết lại file này thành bản bàn giao theo yêu cầu người dùng. Các mục nhật ký trước giữ nguyên.
  - Đính chính: CADP, STTAD, SO-TAD trên máy chỉ có mẫu thử, chưa đủ làm tập test.
  - Không train thêm, không đổi mô hình hay dữ liệu.
- **2026-12-30T12:11:19+07:00** — Phân tích lỗi validation, khóa tập test SO-TAD, chuẩn bị vòng 3.
  - Khóa `data/so_tad_test.csv` trước khi chạy bất kỳ mô hình nào trên SO-TAD. SHA-256 `c73bf322ee9cb8ecf2faebe43da34de39cedde72de227e029acf198a8e59c3c8`.
  - `motion_960` chỉ đổi cỡ ảnh so với `motion_s2` (batch giảm còn 16 để vừa GPU). `motion_960_near` thêm ảnh âm từ 1,0 đến 0,3 giây trước va chạm.
  - Tiêu chí chọn chốt trước khi train: Strict F1 trên validation, so với 38,97%.
  - Đã kiểm: 17 unit test đạt; đọc đúng 2.188 mục trong file nén SO-TAD, CRC khớp, 576/576 clip giải mã được.
- **2026-12-30T21:18:02+07:00** — Train xong vòng 3 và chấm SO-TAD.
  - `dacn-yolo-train-3`: 7,5 giờ GPU, đủ 20 epoch, không lỗi, cùng loại 29 clip như vòng 2. Strict F1 validation: `motion_960` 35,07%, `motion_960_near` 32,61%. Chênh lệch với `motion_s2` là -3,9 điểm (khoảng tin cậy 95% -12,5 đến +4,7) và -6,4 điểm (-16,5 đến +4,1).
  - Hai giả thuyết không được xác nhận: ảnh 960 không bắt thêm va chạm nhỏ (1/23 so với 2/23), ảnh sắp va chạm không tăng Precision (50,0% so với 53,5%) mà làm Recall giảm (24,2% so với 30,6%).
  - Commit quyết định giữ `motion_s2` (`cf4f440d`) trước khi mở SO-TAD. Notebook `dacn-yolo-so-tad` chạy lại validation ra đúng 38/33/86 như cũ rồi mới chấm SO-TAD.
  - Strict F1 trên SO-TAD là 28,38%, gần bằng new226 (28,31%).
  - Sơ đồ PDF không đổi vì mô hình được chọn không đổi. 17 unit test đạt.
- **2026-12-31T03:27:10+07:00** — Thêm bước VLM xác minh theo sơ đồ giảng viên yêu cầu.
  - `dacn-yolo-verify`: chấm 2.199 báo động trên validation, hai cách nhìn, 1,9 giờ. `dacn-yolo-verify-test`: chấm 531 báo động của quy tắc đã khóa, gồm cả validation, và chạy ba demo, khoảng 22 phút. Validation ra lại đúng 31/14/93.
  - Đã kiểm: 22 unit test đạt; ba demo chạy với VLM thật, lưu đủ video, clip ngắn và `events.jsonl`. Một báo động đổi từ log sang cảnh báo so với lúc chấm hàng loạt (0,5% và 2,0%), do ảnh vào hơi khác.
  - Giữ YOLO11s: YOLO26 chưa thử trên dữ liệu này; mô hình lớn hơn (`motion_m2`) đã thử và không tốt hơn.
- **2026-12-31T09:33:58+07:00** — Mở vòng 4 để tăng điểm, theo yêu cầu người dùng. Dùng VLM có sẵn, chưa viết báo cáo.
  - Lý do: `motion_s2` yếu nhất ở tông đuôi và quẹt ngang (3/45), và ban đêm (8/43). Phần mô phỏng CARLA của ACCIDENT có 794 vụ tông đuôi, 405 vụ quẹt ngang, 449 clip ban đêm, đã có mốc và hộp va chạm. Đã xem hai clip mẫu, hộp đúng chỗ va chạm.
  - Hai cách, mỗi cách một GPU: `motion_mix` trộn ảnh mô phỏng với ảnh thật; `motion_pre` học 8 epoch ảnh mô phỏng (`motion_pre0`) rồi học ảnh thật như `motion_s2`. Các bài tìm được không thống nhất cách nào hơn.
  - Gộp điểm hai mô hình đã có (lấy trung bình): Strict F1 validation 46,53% với `motion_s2` và `motion_960_near`. Con số này là đỉnh nhọn tại ngưỡng 0,30; ở 0,25 và 0,35 chỉ khoảng 38%. Lấy trung bình F1 trong khoảng ngưỡng ±0,05 thì từ 36,75% lên 42,43%.
  - Tiêu chí chọn, chốt trước khi train: chỉ dùng validation; quy tắc 2/3, nghỉ 30 giây; xếp hạng bằng Strict F1 trung bình trong khoảng ngưỡng ±0,05; được chọn một mô hình hoặc trung bình của hai mô hình. Hai mô hình phải hơn một mô hình từ 2 điểm mới dùng. Chọn xong mới chấm test một lần. Chưa xem điểm test của bất kỳ cách gộp nào.
- **2026-12-31T18:09:30+07:00** — Train xong vòng 4 và khóa mô hình mới trước khi chấm test.
  - Đủ 2.211 clip mô phỏng, không lỗi: 12.152 ảnh dương, 23.711 ảnh âm. Train đủ 20 epoch, 5,3 giờ GPU.
  - Strict F1 validation trung bình quanh ngưỡng: `motion_s2` 36,75%, `motion_pre` 40,92%, `motion_mix` 42,23%, `motion_s2` + `motion_mix` 46,14%. Cặp này đứng đầu trong 7 mô hình đơn và 21 cặp, hơn mô hình đơn tốt nhất 3,9 điểm nên được chọn theo tiêu chí đã chốt.
  - Khóa `configs/duo.yaml`: ngưỡng 0,44, quy tắc 2/3, nghỉ 30 giây. Validation: đúng 46, nhầm 28, sót 78, Strict F1 46,46%. Vì chọn từ 28 phương án nên con số này có thể hơi lạc quan.
  - Bước VLM giữ nguyên, ngưỡng 1%. Chưa xem điểm test nào của `motion_mix`, `motion_pre` hay các cặp.
- **2026-12-31T18:52:02+07:00** — Chấm test `duo` sau khi khóa ở commit `f12d1ed0`.
  - `dacn-yolo-duo-test`: `motion_mix` ra lại đúng 40/47/84 trên validation, ngưỡng tính lại đúng 0,44, rồi mới gộp và chấm.
  - Chỉ YOLO, so với `motion_s2`: SO-TAD 28,38 → 36,73%, new226 28,31 → 37,18%, Cohort C 7,69 → 16,00%. Gộp ba tập +8,7 điểm (khoảng tin cậy 95% +4,1 đến +13,1, bootstrap theo camera hoặc video gốc, 2.000 lần). Nhóm phụ SO-TAD không tăng rõ: 14,29 → 15,47%, còn cửa sổ 2 giây giảm 39,80 → 35,36%.
  - Có VLM: SO-TAD 34,33%, new226 30,00%, Cohort C 18,18%. Gộp ba tập, VLM làm Strict F1 giảm 4,5 điểm (-8,2 đến -1,1) nhưng clip bình thường bị báo từ 15 xuống 0. Không đổi ngưỡng VLM sau khi xem test.
  - Trên validation, 8/47 báo động đúng bị VLM chấm xác suất bằng 0. Mọi ngưỡng từ 0,01% đến 2% đều cho Strict F1 thấp hơn không lọc.
  - Còn 5,65 giờ GPU miễn phí tới 02/01/2027. 24 unit test đạt. Hai sơ đồ PDF đã đổi sang hai YOLO11s và dữ liệu mô phỏng.
  - Ba demo của `duo` trong `outputs/demo_duo/`: `ALFF5620ljk_8_00` lưu log 2 lần báo nhầm, cảnh báo 1 lần sát lúc va chạm; `e__4RhcKov4_00` cảnh báo đúng vụ nhưng sau va chạm 0,77 giây; `39Ac-6i9SVM_00` bỏ sót vụ thật ở giây 4,33, hai báo nhầm được đưa vào log. Demo đọc video gốc nên thời điểm báo động lệch đôi chút so với lúc chấm hàng loạt.
- **2026-12-31T21:05:12+07:00** — Mở thí nghiệm sửa bước VLM theo yêu cầu người dùng, vẫn dùng Qwen3-VL-4B có sẵn.
  - Xem ảnh của 12 báo động validation bị VLM chấm xác suất rất thấp dù sát lúc va chạm: đa số nhìn thấy hai xe chạm nhau. Khung phóng to quá rộng nên chỗ va chạm chỉ chiếm một góc; các ảnh cách nhau 0,4 giây dễ nhảy qua lúc chạm; câu hỏi nhắc sẵn "chạy sát nhau không phải va chạm".
  - Thử 3 cách cắt (`zoom` cũ, `tight` cắt sát hộp, `dense` cắt sát và 0,2 giây một ảnh) x 3 câu hỏi (`strict` cũ, `contact` hỏi có chạm nhau không, `normal` hỏi ngược).
  - Tiêu chí, chốt trước khi chạy. Chọn trên nhóm `dev` lấy từ tập train (160 clip va chạm, 86 clip bình thường), vì VLM không học các clip này: với từng cách hoặc trung bình của hai cách, đặt ngưỡng giữ lại ít nhất 95% báo động đúng, rồi chọn cách loại được nhiều báo nhầm nhất. Hai cách phải hơn một cách từ 5 điểm phần trăm mới dùng. Sau đó xác nhận trên validation bằng Strict F1.
  - Thử thêm việc để VLM cứu báo động yếu (YOLO từ 0,30 đến 0,44) khi VLM rất chắc. Chỉ dùng nếu Strict F1 validation tăng ít nhất 2 điểm. Khóa xong mới chấm test một lần.
  - Giới hạn: YOLO đã học clip `dev` nên báo động đúng ở đó dễ hơn thực tế.
- **2027-01-01T14:55:19+07:00** — Có kết quả thử cách hỏi VLM, khóa quy tắc mới trước khi chấm test.
  - `dacn-yolo-verify-2`: 2,9 giờ GPU, không lỗi, chấm đủ 239 clip `dev` và 134 clip validation. `dev` còn 79 clip bình thường vì 7 clip có nền giống tập chấm đã bị loại từ trước.
  - Theo tiêu chí đã chốt, chọn `dense` + `contact` (cắt sát hộp, 0,2 giây một ảnh, hỏi có chạm nhau không), ngưỡng 0,0185. Trên `dev`, cách này loại 66,2% báo nhầm khi giữ 95% báo động đúng; cách cũ `zoom` + `strict` không loại được gì ở cùng mức giữ. Trung bình hai cách không hơn nên không dùng.
  - Validation: không VLM 46,46%; VLM cũ 40,00%; VLM mới chỉ lọc 45,50%; VLM mới có cứu nghi ngờ yếu (YOLO từ 0,30, VLM từ 0,95) 49,74%, đúng 48, nhầm 21. Phần cứu tăng hơn 2 điểm nên được dùng. Mức 0,95 nằm giữa vùng bằng phẳng 0,90–0,99.
  - Chưa chắc chắn: so với không VLM, khoảng tin cậy 95% của mức tăng trên validation là -2,5 đến +9,4. Trên `dev`, phần cứu làm Strict F1 giảm (50,58 → 48,85%), nhưng YOLO đã học các clip đó.
  - Khác sơ đồ của giảng viên một điểm: thêm nhánh nghi ngờ yếu. Báo động chính vẫn theo đúng sơ đồ. Nghi ngờ yếu mà VLM không rất chắc, hoặc VLM lỗi, thì chỉ lưu log. Chưa xem điểm test nào của cách mới.
- **2027-01-01T15:34:00+07:00** — Chấm test cách dùng VLM mới sau khi khóa ở commit `2360a9c0`.
  - `dacn-yolo-vlm-test-2`: khoảng 35 phút, không lỗi. Validation ra lại đúng 48/21/76 như lúc chọn.
  - Strict F1, chỉ YOLO → VLM cũ → VLM mới: SO-TAD 36,73 → 34,33 → 40,79%; new226 37,18 → 30,00 → 40,13%; Cohort C 16,00 → 18,18 → 19,51%; gộp ba tập 34,97 → 30,43 → 38,67%; nhóm phụ SO-TAD 15,47 → 14,94 → 27,14%.
  - Gộp ba tập: hơn VLM cũ 8,2 điểm (+2,8 đến +13,7). Hơn chỉ YOLO 3,7 điểm (-1,2 đến +8,4), chưa chắc chắn. Chỉ lọc, không cứu: hơn 2,0 điểm (+0,1 đến +4,1). Khoảng tin cậy 95%, bootstrap theo camera hoặc video gốc, 5.000 lần.
  - Demo `ALFF5620ljk_8_00` nay xấu hơn bản cũ: cảnh báo nhầm ở giây 4,44 (VLM 2,5%) rồi nghỉ 30 giây, bỏ lỡ va chạm ở giây 8,1. `39Ac-6i9SVM_00` bỏ sót vụ thật ở giây 4,33 và cảnh báo nhầm ở giây 27,5. `e__4RhcKov4_00` cảnh báo đúng vụ nhưng muộn 0,77 giây.
  - 76 vụ còn sót trên validation: 55 vụ hệ thống không báo gì, trong đó 39 vụ YOLO chấm dưới 0,30 nên VLM không được hỏi; 21 vụ báo sớm, muộn hoặc sai lúc. Số vụ đúng theo nhóm: vùng va chạm rộng dưới 40 điểm ảnh 1/23, tông đuôi và quẹt ngang 5/45, cao tốc 3/33, ban đêm 8/43.
  - Hai sơ đồ PDF, README và `outputs/README.md` đã cập nhật. 26 unit test đạt.
  - Thêm ba demo trong `outputs/demo_duo_vlm_2/`, chọn từ clip validation vì thể hiện đủ các nhánh. `OehnhIPFm4Q_04` (nên dùng để trình bày): lưu log một nghi ngờ yếu sai, rồi cảnh báo đúng sau va chạm 0,08 giây. `HZXYwgLy0RE_00`: cảnh báo đúng, sau 0,1 giây. `ZvegJ-6a3ow_00`: cảnh báo đúng vụ nhưng sau 0,56 giây, vừa quá cửa sổ 0,5 giây.
- **2027-01-01T17:22:40+07:00** — Mở vòng 5 theo yêu cầu người dùng, mục tiêu tăng Strict F1.
  - Ba mô hình, cùng dữ liệu và 20 epoch như `motion_mix`: `motion_mix_960` (ảnh 960), `motion_mix_26` (YOLO26s, bộ tối ưu MuSGD), `motion_mix_b` (chỉ đổi seed). Bản đổi seed cho biết điểm dao động bao nhiêu do ngẫu nhiên.
  - Căn cứ từ validation, Strict F1 trung bình quanh ngưỡng: ảnh 960 chạy một mình từng kém hơn (32,12 so với 36,75%), nên bằng chứng cho ảnh 960 yếu. Gộp thêm mô hình khác nhau thì thường tăng: cặp `duo` 46,14%, ba mô hình cao nhất 48,20%.
  - Tiêu chí, chốt trước khi train: chỉ dùng validation, quy tắc 2/3, nghỉ 30 giây, xếp hạng bằng Strict F1 trung bình quanh ngưỡng (`steady_rule`). Ứng viên là 1, 2 hoặc 3 mô hình lấy từ `motion_s2`, `motion_mix` và ba mô hình mới. Chỉ thay `duo` khi hơn 46,14% từ 2 điểm. Ba mô hình phải hơn cặp tốt nhất từ 2 điểm mới dùng. Quy tắc VLM giữ nguyên. Khóa xong mới chấm test một lần.
  - Notebook chỉ chấm validation, không chạy test. Ảnh 960 của clip mô phỏng tạo bằng CPU (`kaggle/prepare_syn_960/`).
  - Còn 2,07 giờ GPU tới 07:00 ngày 02/01, chỉ đủ chạy thử 1 epoch trên 5% ảnh. Train thật sau khi quota làm mới.
