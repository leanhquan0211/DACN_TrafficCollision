# Final Data Acquisition & Blind GT Review Report

**Ngày chốt:** 26/11/2026 (`Asia/Bangkok`)  
**Trạng thái:** **`READY_FOR_USER_GT_REVIEW`** (chưa chạy bất kỳ final model inference nào).

---

## 1. Đối soát nhất quán (Section 2)
- **`TAD 129 -> 78` independent normal:** `TAD` ZIP có `127` MP4 `normal` (cộng `2` folder entries = `129`). Tổng giao các nhóm đã phơi nhiễm (`cat_42` `train/normal` + `tad_probe_5` + `tad_holdout_4` + `tad_b0_split_seqs`) là **`49`** clip, nên còn chính xác **`78`** clip normal độc lập hoàn toàn (`127 - 49 = 78`).
- **`2,027` ACCIDENT rows:** `2,027` `video_id` duy nhất, **`1,872` unique YouTube `source_root`s**, `1,377` MP4 trên đĩa local.
- **`E1 (v023)` vs `E2 (v024)`:** **`E1 (v023)`** thực tế có **`320` train / `101` val** windows (chỉ có `7` `pre_impact_hard_negative`), còn **`E2 (v024)`** có **`345` train / `108` val** windows (`32` train / `7` val `pre_impact_hard_negative`).
- **Giao thoa Cohort B & C:** **`6` ACCIDENT positives** (`2QZf8MiIRK0_00`, `BLq2n48HYZc_00`, `Czp_f_DrRB8_00`, `VSNqivMhWnM_00`, `fy1ZkNZQhWA_03`, `wHixrZXgXRI_00`) và **`60` TAD negatives** dùng chung; chỉ tải/review/inference **1 lần**, tái sử dụng kết quả không cộng trùng.

---

## 2. Dữ liệu đã tải & Kiểm tra toàn vẹn (Section 3)
- Đã tải chọn lọc via HTTP Range (`scripts/inspect_public_zip.py`): **`63`** clip TAD mới (`16/16` `test/accident`, `40/40` `train/accident`, `7` `test/normal`: `F1, F12, F13, F14, F15, F16, F2`). `71` clip `TAD normal` còn lại (`1,924.8 MiB`) chạm giới hạn HTTP Range tạm thời của Google Drive và có thể tiếp tục bằng `--resume-fetch` trước khi chạy inference.
- **Tổng unique videos đã có trên đĩa (`Cohort B + C`):** **`332` / `403` MP4** (`100%` đọc được bằng OpenCV, `0` lỗi, tổng thời lượng `7,702.09s`) tại [materialized_media_integrity.json](file:///n:/OneDrive/UIT/HK1/%C4%90ACN/DACN_TrafficCollision/outputs/data_audits/v028_global_inventory_and_cohorts/materialized_media_integrity.json).

---

## 3. Phân loại Annotation Eligibility & 3 Protocols (Section 4)
- **Cohort B (`250` pos ACCIDENT + `65` neg TAD = `315`):** Đủ điều kiện cả **Strict Event-level (`315`)** và **Video-level (`315`)**.
- **Cohort C (`76` pos + `78` neg = `154`):**
  - **Video-level eligible:** **`154`** (`76` pos + `78` neg).
  - **Strict Event-level eligible:** **`98`** trước review (`20` ACCIDENT + `78` normal) → **`114`** sau khi bạn gán impact GT cho `16` `TAD test/accident` (`40` `TAD train/accident` chỉ có video-level GT, không tự suy ra impact GT).

---

## 4. Unified Blind GT Review Queue (`52` videos) & Bàn giao (Sections 5 & 7)
- **Manifest đã khóa:** [blind_gt_unified_queue_54.json](file:///n:/OneDrive/UIT/HK1/%C4%90ACN/DACN_TrafficCollision/outputs/data_audits/v028_global_inventory_and_cohorts/blind_gt_unified_queue_54.json) (`52` video duy nhất đã có 100% trên đĩa, trộn ngẫu nhiên bằng `seed=20261126`: `20` independent ACCIDENT + `16` `TAD test/accident` + `9` Cohort B ACCIDENT + `7` untouched `TAD test/normal`).
- **Review storage path:** `data/reviews/blind_gt_review_v1.json`
- **URL giao diện review:** `http://127.0.0.1:8766/`
- **Lệnh khởi động duy nhất:**
  ```powershell
  .\.venv\Scripts\python.exe -X utf8 -B scripts/serve_blind_gt_review.py --cohort unified_54 --port 8766
  ```
- **Hướng dẫn thao tác ngắn gọn:** Dùng Play/Pause, timeline hoặc `-10f/-1f/+1f/+10f` dừng đúng frame va chạm; bấm **`1. Confirm Collision & Impact (Here)`** (tự động lấy frame & PTS); nếu có sự kiện thứ 2 bấm **`2. Add Another Collision Event`**; nếu không có tai nạn bấm **`3. No Collision`** hoặc **`4. Uncertain`**. Tự động lưu sau mỗi thao tác.
- **Kaggle Execution Readiness:** Đã sẵn sàng [kaggle_final_eval_worker.py](file:///n:/OneDrive/UIT/HK1/%C4%90ACN/DACN_TrafficCollision/scripts/kaggle_final_eval_worker.py) (9 cấu hình khóa, parity `CADP_001407` PASSED) và [final_independent_eval.ipynb](file:///n:/OneDrive/UIT/HK1/%C4%90ACN/DACN_TrafficCollision/kaggle/final_independent_eval.ipynb); **chưa chạy final inference**.
