# Independent Cohort & Blind GT Review Report

**Ngày chốt:** 26/11/2026 (`Asia/Bangkok`)  
**Trạng thái:** **`READY_FOR_USER_GT_REVIEW`**

---

## 1. Kết quả kiểm tra B0 Historical Exposure trên `50 reserved_project_eval`
Từ kiểm tra trực tiếp `data/registries/b0_normal_expanded_v1_split.csv`, `b0_s960_hardneg_v1_split.csv`, `b0_verified_pilot_v1_split.csv` ([b0_exposure_verification_report.json](file:///n:/OneDrive/UIT/HK1/%C4%90ACN/DACN_TrafficCollision/outputs/data_audits/v027_independent_final_cohort/b0_exposure_verification_report.json)):
- **`44/50`** video xuất hiện trực tiếp trong **`b0_s960_v1` (`b0_normal_expanded_v1`) `train`**.
- **`1/50`** video xuất hiện trực tiếp trong **`b0_s960_v1` `val`**.
- **`48/50`** video xuất hiện trong ít nhất một split B0 lịch sử (`48/50` trong `asset_hashes`).
- **`49/50`** video có chung `source_root` (`leakage_group`) với dữ liệu B0 lịch sử.
- **Quyết định:** Giữ `50 reserved_project_eval` làm **Supplementary Track A** ([supplementary_reserved_50_manifest.json](file:///n:/OneDrive/UIT/HK1/%C4%90ACN/DACN_TrafficCollision/outputs/data_audits/v027_independent_final_cohort/supplementary_reserved_50_manifest.json)), **không** dùng làm tập đánh giá độc lập toàn phần cho Fusion.

---

## 2. Kết quả chuẩn bị Truly Independent Final Cohort (Track B)
- Tổng số dòng `split_geo_aware == 'test'` trong `metadata-real.csv`: `1,573` (`577` không có MP4 trên đĩa local; `994` có MP4 trên đĩa).
- Sau khi loại toàn bộ video/source_root từng xuất hiện trong `B0 train/val`, `v011/75 dev`, `E0–E3 (v021/v023/v024/v026)`, `Human Review`, `reserved_50`, `v009 quarantine`, và loại `type == 'single'`:
  - **Số video dương độc lập hoàn toàn (Track B):** **`15` multi-vehicle videos** (`15` unique `source_root`, `342.85s`, `12` day / `3` night; `5` rear-end, `4` sideswipe, `6` t-bone) tại [independent_positive_50_manifest.json](file:///n:/OneDrive/UIT/HK1/%C4%90ACN/DACN_TrafficCollision/outputs/data_audits/v027_independent_final_cohort/independent_positive_50_manifest.json). *(Lưu ý: `1,320/1,377` MP4 ACCIDENT trên đĩa local đã nằm trong `b0_normal_expanded_v1_split.csv`, nên 15 clip này là toàn bộ phần non-single thực sự chưa từng phơi nhiễm B0 trên đĩa local).*
  - **Số video âm độc lập:** **`5` locked `TAD/test/normal` clips** (`5/5` có trên đĩa) tại [negative_cohort_readiness_report.json](file:///n:/OneDrive/UIT/HK1/%C4%90ACN/DACN_TrafficCollision/outputs/data_audits/v027_independent_final_cohort/negative_cohort_readiness_report.json).

---

## 3. Blind GT-Only Review UI & Schema
- **Server:** [serve_blind_gt_review.py](file:///n:/OneDrive/UIT/HK1/%C4%90ACN/DACN_TrafficCollision/scripts/serve_blind_gt_review.py)
- **Schema & Lưu trữ riêng:** `data/reviews/blind_gt_review_v1.json` (`annotation_version: "blind-gt-review-v1"`, lưu riêng `source_id`, `original_annotation`, `human_confirmed_collision`, `events[]`, `review_status`, `review_notes` — không ghi đè manifest gốc và **ẩn hoàn toàn** khỏi UI trong lúc review).
- **Regression Tests:** `tests/test_blind_gt_review.py` + 15 test cũ → **đều đạt**.

---

## 4. Bàn giao cho Người dùng
- **URL giao diện review:** `http://127.0.0.1:8766/`
- **Lệnh khởi động trên tập dev smoke test (an toàn, chưa mở tập khóa):**
  ```powershell
  .\.venv\Scripts\python.exe -X utf8 -B scripts/serve_blind_gt_review.py --cohort dev_smoke --port 8766
  ```
- **Lệnh khởi động khi bạn xác nhận mở tập khóa Track B (`15` video) hoặc Track A (`50` video):**
  ```powershell
  .\.venv\Scripts\python.exe -X utf8 -B scripts/serve_blind_gt_review.py --cohort independent_15 --port 8766
  ```
- **Số video dự kiến cần xác minh:** **`15` video** (Track B ưu tiên chính) và tùy chọn **`50` video** (Track A bổ sung).
- **Hướng dẫn thao tác ngắn gọn:** Dùng Play/Pause, thanh timeline hoặc `-10f / -1f / +1f / +10f` để dừng đúng frame va chạm đầu tiên; bấm **`1. Confirm Collision & Impact (Here)`** (tự động lấy frame & PTS); nếu có va chạm thứ hai bấm **`2. Add Another Collision Event`**; nếu không có va chạm bấm **`3. No Collision`** hoặc **`4. Uncertain`**; có thể kéo chuột vẽ khung vùng va chạm tùy chọn. Mọi thao tác tự động lưu (autosave).
- **Dữ liệu cần bạn xác nhận cho phép mở:** `15` video Track B (`independent_positive_50_manifest.json`), `5` clip `TAD/test/normal`, và (tùy chọn) `50` video Track A (`supplementary_reserved_50_manifest.json`).
