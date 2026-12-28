# Global Dataset Inventory, Exposure Registry & Large-Scale Independent Evaluation Plan

**Ngày chốt:** 26/11/2026 (`Asia/Bangkok`)  
**Trạng thái:** **`READY_FOR_USER_CONFIRMATION_AND_BLIND_GT_REVIEW`** (chưa mở video khóa hay chạy final model inference).

---

## 1. Global Dataset Inventory (`global_dataset_inventory.json`)
| Dataset | Có thể truy cập | Pos / Neg | Local đã tải | Annotation Types | Đã dùng | Chưa khai thác / Giới hạn |
|---|---:|---:|---:|---|---|---|
| **ACCIDENT (Real v9)** | `2,027` MP4 | `2,027` / `0` | `1,377` MP4 | Impact frame/ts, bbox, type | `1,320` trong `B0` split; `~223` trong `dev/E0–E3` | `650` MP4 trên Kaggle; `20` clip local sạch B0 |
| **TAD-benchmark (ZIP)** | `411` MP4 | `282` / `129` | `49` MP4 | Video-level `accident`/`normal` | `42` `train/normal` + `5` `test/normal` probe | **`282` accident + `82` normal** lấy qua HTTP Range |
| **CADP** | `226` JSON | `226` / `0` | `1` seq (`001407`) | Stage1 bbox; VATIC (`001407`) | `001407` | `225` thiếu raw video/colliding track IDs |
| **STTAD (examples)** | `4` seq | `4` / `0` | `4` seq | `31` frame accident bbox | `B0` pilot | Chỉ có `4` example trên GitHub |
| **UA-DETRAC** | `2` seq | `0` / `2` | `2` seq | Vehicle tracks XML, normal | `MVI_20011`, `MVI_20012` | Phần còn lại (~100 seq) chưa tải local |
| **SO-TAD** | `2,185` MP4 | `281` / `1,904` | `0` | Appendix 281 dòng (no bbox) | `0` | `27.35 GB` (51 ZIP parts HuggingFace) |
| **TU-DAT** | `270` JSON | — | `0` | YOLOv8 `moving_object` auto-boxes | `0` | Thiếu human impact GT & raw video |
| **DoTA / TUMTraf** | Excluded | — | `0` | Dashcam / portal reg | `0` | DoTA domain gap; TUMTraf cần đăng ký |

---

## 2. Model-by-Model Training & Validation History (`model_training_data_history.json`)
- **B0 (`b0_s960_v1` LOCKED):** `b0_normal_expanded_v1` — `1,841` train images (`1,137` seqs), `217` val images (`95` seqs), gồm `1,320` ACCIDENT MP4 + TAD normal + STTAD.
- **B0 Kaggle / Hardneg (`b0_s960_hardneg_v1`, `kaggle_v2..v4`):** `2,261` train images, `307` val images (`1,151` / `98` seqs).
- **B1 (`K-of-N + EMA`) & B2 (`yolov8n + ByteTrack`):** Rule-based; tuned/evaluated trên `75` common dev videos.
- **E0 (`v021`):** `315` train / `99` val windows (`111` / `36` event groups).
- **E1 (`v023`):** `345` train / `108` val windows (`111` / `37` event groups).
- **E2 (`v024`):** `345` train / `108` val windows (`111` / `37` event groups, thêm `39` pre-impact hard negs).
- **E3 (`v026` LOCKED):** **`461` train / `135` val windows** (`111` / `37` event groups, thêm `143` near-miss negatives).
- **Fusion Calibration & Event Decision Tuning:** `75` common dev videos (`56` pos, `19` neg; 5-fold OOF; `0` overlap với E3 train).

---

## 3. Source-Level Exposure Registry & Kiểm tra 5 TAD/test/normal
- Đã hợp nhất toàn bộ `ACCIDENT` (`2,027`) + `TAD` (`411`) vào [global_source_exposure_registry.json](file:///n:/OneDrive/UIT/HK1/%C4%90ACN/DACN_TrafficCollision/outputs/data_audits/v028_global_inventory_and_cohorts/global_source_exposure_registry.json).
- **Xác minh `5 locked TAD/test/normal` (`videox_test_F3/F4/F9/F10/F11`):** **ĐÚNG LÀ 5 CLIP** đã được xem kết quả trong B0 probe [b0_tad_normal_test_v1.json](file:///n:/OneDrive/UIT/HK1/%C4%90ACN/DACN_TrafficCollision/data/registries/b0_tad_normal_test_v1.json) (`outputs/audits/tad_public_zip_3/report.json`, 20 frame/clip). Do đó, chúng **không** còn là B0-unexposed, và được tách khỏi Cohort C!

---

## 4. Ba Evaluation Cohorts Đã Xây Dựng
1. **Cohort A — Historical Development (`75` videos):** `56` pos + `19` neg (giữ cố định, không dùng làm test độc lập).
2. **Cohort B — Large-Scale Extended Evaluation ([cohort_b_extended_eval_manifest.json](file:///n:/OneDrive/UIT/HK1/%C4%90ACN/DACN_TrafficCollision/outputs/data_audits/v028_global_inventory_and_cohorts/cohort_b_extended_eval_manifest.json)):**
   - **`250` positive videos** ACCIDENT (`0` T0/B3/HR/dev exposure): `192` `b0_train_exposed`, `30` `b0_val_exposed`, `22` `b0_other_exposed`, `6` `fully_independent`.
   - **`65` negative clips** TAD: `60` `fully_independent` + `5` `b0_probe_5`.
   - Báo cáo kết quả bắt buộc phân tầng theo từng stratum phơi nhiễm B0, **không** gộp gọi là independent performance.
3. **Cohort C — Fully Independent Evaluation ([cohort_c_fully_independent_manifest.json](file:///n:/OneDrive/UIT/HK1/%C4%90ACN/DACN_TrafficCollision/outputs/data_audits/v028_global_inventory_and_cohorts/cohort_c_fully_independent_manifest.json)) — Ưu tiên chính:**
   - **`76` positive videos (`0` exposure mọi nhánh):** `20` ACCIDENT local sạch B0 + `16` `TAD test/accident` + `40` `TAD train/accident`.
   - **`89` negative clips (`0` exposure mọi nhánh):** `89` TAD untouched normal (`test/normal` + `train/normal`).

---

## 5. Blind GT Review Queue (`49` videos) & Kaggle Execution Plan
- **Unified Blind GT Queue ([blind_gt_unified_queue_45.json](file:///n:/OneDrive/UIT/HK1/%C4%90ACN/DACN_TrafficCollision/outputs/data_audits/v028_global_inventory_and_cohorts/blind_gt_unified_queue_45.json)):** `49` video đại diện (`20` ACCIDENT Cohort C + `16` `TAD test/accident` + `13` Cohort B ACCIDENT sample) để kiểm tra timestamp ACCIDENT & gán impact GT cho `TAD test/accident` bằng [serve_blind_gt_review.py](file:///n:/OneDrive/UIT/HK1/%C4%90ACN/DACN_TrafficCollision/scripts/serve_blind_gt_review.py) (`--cohort unified_49`). Phần còn lại của Cohort B/C dùng original author GT / video-level GT theo [annotation_eligibility_report.json](file:///n:/OneDrive/UIT/HK1/%C4%90ACN/DACN_TrafficCollision/outputs/data_audits/v028_global_inventory_and_cohorts/annotation_eligibility_report.json).
- **Kaggle Execution Plan (cho 250 + 65 + 76 + 89 = ~480 video):**
  1. Fetch chọn lọc các clip TAD chưa tải trong Cohort B/C bằng bounded HTTP Range (`scripts/inspect_public_zip.py`, không tải nguyên ZIP 4.54 GB) và đóng gói private Kaggle dataset.
  2. Upload private execution bundle (code + locked `best.pt`, `yolov8n.pt`, `v003_hardneg_nearmiss`) qua `scripts/kaggle_manager.py`.
  3. Kiểm tra parity 100% với local trên `CADP_001407` trước khi chạy batch (giữ nguyên `imgsz`, `conf`, `thr=0.60`, `FP32`).
  4. Tải batch outputs, tổng hợp metrics phân tầng (`Cohort B` theo stratum, `Cohort C` độc lập hoàn toàn, và `49`-video Blind GT subset).
