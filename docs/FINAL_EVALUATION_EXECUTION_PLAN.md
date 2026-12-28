# Final Evaluation Execution Plan (Two-Track & Kaggle Parity)

**Ngày lập:** 26/11/2026 (`Asia/Bangkok`)  
**Trạng thái:** `READY_FOR_USER_GT_REVIEW` (chờ xác nhận mở tập khóa & blind GT review).

---

## 1. Hai Evaluation Tracks Độc Lập
1. **Track B — Truly Independent Evaluation (Ưu tiên chính):**
   - **Positive:** `independent_positive_50_manifest.json` — **`15` multi-vehicle collision videos** (`15` unique YouTube `source_root`s, `342.85s`, `12` day / `3` night; `5` rear-end, `4` sideswipe, `6` t-bone) từ `ACCIDENT author-test` với **`0` B0 exposure**, **`0` T0/B3 exposure**, **`0` dev/HR exposure**. *(Ghi chú: 1.320/1.377 MP4 ACCIDENT local đã từng nằm trong `b0_normal_expanded_v1_split.csv`, nên chỉ có 15 clip non-single thực sự sạch trên đĩa local; 577 dòng `author-test` còn lại chưa tải về đĩa local).*
   - **Negative:** `5` locked `TAD/test/normal` clips (`videox_test_F3/F4/F9/F10/F11.mp4`, `5/5` có sẵn trên đĩa).
2. **Track A — Supplementary Reserved Evaluation (Có B0 Historical Exposure):**
   - **Positive:** `supplementary_reserved_50_manifest.json` — **`50` videos** (`50` unique sources, `559.62s`), **`0` T0/B3 & dev exposure**, nhưng **`44/50` exact videos có frame trong `b0_s960_v1` train, `1/50` trong `val`, `49/50` source-root B0 exposure**. Dùng để đánh giá độc lập nhánh Motion (`B2`, `T0`, `B3`) và bổ sung đối chứng Fusion có ghi chú rõ phơi nhiễm B0.

---

## 2. Locked Checkpoints, Thresholds & Protocol
Tất cả 9 cấu hình giữ nguyên checkpoint, `imgsz`, `conf` và `PairEpisodeDedupTracker` từ development:
- **B0:** `outputs/training/b0_s960_v1/weights/best.pt` (`SHA c1fdd6dc...`, `imgsz=960, conf=0.27`).
- **B1:** `K-of-N (3/5) + EMA (0.40)` trên B0.
- **B2:** `yolov8n.pt` (`SHA f59b3d83...`, `imgsz=640`) + `bytetrack.yaml` + `configs/b2_motion_v2.json`.
- **E3 T0-last:** `outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/t0_last_best.pt` (`SHA 639fe4be...`).
- **E3 T0-agg:** `outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/t0_agg_best.pt`.
- **E3 B3-GRU:** `outputs/baselines/05_b3_gru/v003_hardneg_nearmiss/b3_gru_best.pt` (`SHA 36f9c20d...`).
- **E3 B3-TimeAware:** `outputs/baselines/05_b3_gru/v003_hardneg_nearmiss/b3_gru_time_aware_best.pt`.
- **Primary Fusion:** `F0_AND__E3_B3_GRU__thr0.60` (`configs/final_fusion_system_v1.json`).
- **Secondary Fusion:** `F3_OOF_Logistic__E3_T0_last__thr0.70` (`w=[0.4163, 2.2085, -0.9647]`).
- **Metrics:** `TP/FP/FN`, `Precision`, `Recall`, `Event F1`, `Mean Delay (s)`, `False-Alarm Video Rate`, `Early Alerts`, `Candidate Recall`, `Correct-Pair Recall` (nếu có manual region/pair GT), `Active-at-Impact` bổ trợ; báo cáo riêng **Original GT** và **Corrected GT** (không dùng FP/hour làm metric chính).

---

## 3. Phân bổ Workload: Local vs Kaggle GPU
- **Local (`RTX 3050 Ti`):**
  - Blind GT-only Review UI (`scripts/serve_blind_gt_review.py`), manifests, orchestration, hardware benchmark, và chạy `15 + 5 = 20` video Track B (`~20.65 FPS` → chỉ mất `< 30 giây` / cấu hình trên local GPU!).
- **Kaggle GPU (tùy chọn cho Track A `50` video hoặc mở rộng từ `577` clip `author-test` trên `picekl/accident`):**
  - Dùng Kaggle CLI tự động (`scripts/kaggle_manager.py`) với private execution bundle chứa `src/`, `configs/final_locked_evaluation_v1.json`, checkpoints đã khóa (`best.pt`, `yolov8n.pt`, `v003_hardneg_nearmiss`), và manifest mục tiêu.
  - **Bắt buộc trước khi chạy Kaggle final:** đối chiếu parity `frame_index`, `PTS`, `B0/B2/B3` scores và `events` trên dev sample `CADP_001407` giữ nguyên `imgsz=960/640`, `FP32`, `conf=0.27`, `thr=0.60`.
