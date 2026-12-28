# Consolidated Development Report — DACN Traffic Collision Detection

**Ngày chốt:** 26/11/2026 (`Asia/Bangkok`)  
**Trạng thái:** `READY_FOR_FINAL_EVALUATION` (chờ người dùng xác nhận mở tập `50 reserved_project_eval` + `5 locked TAD/test/normal`; tuyệt đối chưa chạy inference/calibration trên các tập khóa).

---

## 1. Tiến trình phát triển: `B0 → B1 → B2 → T0 → B3 → Fusion`
1. **B0 (Image Appearance Detector):** `YOLOv8s` (`imgsz=960`, `conf=0.27`, SHA `c1fdd6dc...`) phát hiện vùng va chạm theo từng frame đơn. Trên 75 video development chung, `B0_only` đạt `Event F1 = 0.0267` (`TP=1, FP=18, FN=55`) do cảnh báo sớm/nhiễu (`preexisting_alerts=46`) khóa `SceneAlerts(quiet=30)` qua mốc va chạm và không phân biệt được xe nào va chạm.
2. **B1 (Temporal Smoothing on B0):** `K-of-N (3/5) + EMA (0.40)` lọc nhiễu đơn frame nhưng vẫn kế thừa điểm yếu mở cảnh báo sớm của B0 (`Event F1 = 0.0541`, `TP=2, FP=16`).
3. **B2 (Motion Rules + ByteTrack):** `YOLOv8n (imgsz=640) + ByteTrack + MotionFeatures` tạo candidate cặp xe và chấm `rule_score` 5 mức rời rạc `{0, 0.25, 0.5, 0.75, 1.0}`. Đạt `Event F1 = 0.1892` (`TP=7, FP=11`) với `SceneAlerts`, và `0.2574` (`TP=13, FP=32`) với `PairEpisodeDedup`.
4. **T0 (Tabular Pair MLP — `T0-last`, `T0-agg`):** Học xác suất va chạm theo cặp xe từ đặc trưng động học causal (`21` chiều ở `T0-last`, `67` chiều tổng hợp cửa sổ ở `T0-agg`).
5. **B3 (Sequence Pair Verifier — `B3-GRU`, `B3-TimeAware`):** Mô hình tuần tự `GRU` trên chuỗi `8x21` (`B3-GRU`) và chuỗi `16x14` chuẩn hóa theo `dt_s` thực (`B3-TimeAware`), kèm ring-buffer 16 frame đảm bảo training-serving parity (`max_abs_prob_diff <= 9e-8`).
6. **Fusion (`F0_AND`, `F1_Confirm`, `F2_SpatialAssoc`, `F3_OOF_Logistic`, `F_OR`):** Kết hợp nhánh appearance (`B0/B1`) và nhánh motion (`T0/B3`) qua `PairEpisodeDedupTracker` (`high=0.60, low=0.25, confirm=2, dedup_window=1.50s, max_dist=0.22`).

---

## 2. Tiến hóa Dataset (`v012 → v026`)
- `v012` (`267` windows: `7` gold) → `v013` (`289` windows: `29` dương) → `v016` (`195` balanced) → `v020` (`536` windows từ Kaggle Batch 1/2 + Negative Batch 1) → `v021` (`414` windows siết same-source negatives).
- `v023` (`44` gold mới từ Human Review → `51` gold tổng) → `v024` (thêm `39` `pre_impact_hard_negative` → `453` windows: `345` train / `108` val).
- **`v026_hardneg_release` (final dev release):** `596` temporal windows (`461` train / `135` val; `111` train groups / `37` val groups, **`0` overlap với `75` video dev eval và `0` overlap với `v026 val`**), gồm `44` `human_verified_gold`, `63` `pseudo_label`, `3` `ground_truth`, `6` `manually_verified`, `31` `verified_negative`, `150` `sampled_negative`, `117` `weak_same_source_negative`, `39` `pre_impact_hard_negative`, và `143` `near_miss_negative` (*heuristically mined hard negatives*, lấy từ `72` video / `72` source groups / `81` cặp xe, `116` train / `27` val, `100%` có `max_iou > 0` và `b2_rule_score >= 0.5`).

---

## 3. Đóng góp của Human Review
- Duyệt **`58/64`** mục (`46` `verified_positive`, `12` `rejected`). Precision pseudo-labeler Nhóm A: **`19/28 = 67.86%`** (Wilson 95% CI `[0.4934, 0.8207]`).
- **23 ca chỉnh `actual_impact_frame`:** độ lệch tuyệt đối trung bình **`2.4507s`** (`mean_signed = -1.075s`, `median_abs = 0.5s`, `min = 0.067s`, `max = 11.333s`, `11` ca `> 0.5s`, `10` ca `> 1.0s`).
- Nhóm C (`9` `weak_same_source_negative` + `2` hard-neg rejects): `8` cửa sổ hợp lệ tách biệt va chạm (`>= 20` frame), `1` giữ thận trọng (`80` frame), `1` loại `detector_failure`, `2` reject hard-negative giữ `uncolliding_confirmed_by_reject_note`.

---

## 4. Thí nghiệm Near-Miss / Hard-Negative (`E0 → E2 → E3`)
- Trên **35 nhóm validation chung (`v024` GT)**: `E2_B3_GRU` tăng `PR-AUC` từ `0.5912` (`E0`) lên **`0.7738`** (`+0.1826`), và `Pos vs Pre-Impact PR-AUC` đạt **`0.9731`** (vượt `B2 = 0.8933`).
- Trên **`v026` common val (có `near_miss_negative`)**: `E3_B3_TimeAware` đạt **`PR-AUC = 0.8193, F1@0.5 = 0.7586`**, `E3_B3_GRU` đạt **`PR-AUC = 0.8089`** (tăng từ `E2 = 0.6920`), `E3_T0_agg` đạt **`0.7692`** (`vs_near_miss = 0.9840`), toàn bộ vượt `B2` (`0.7070, F1@0.5 = 0.3824`).

---

## 5. So sánh Pair-Level & Giải thích B2 Score Ties
- `B2` chỉ có `5` mức điểm rời rạc `{0, 0.25, 0.5, 0.75, 1.0}`, dẫn đến nội suy hình thang làm `PR-AUC = 0.8006` (`v024`) cao hơn thực chất trong khi `F1@0.5 = 0.4685` rất thấp (precision thấp). Các mô hình học đạt `F1@0.5 = 0.7018–0.7586` trên `v026`.

---

## 6. So sánh Event-Level (`5×4` Matrix & `E3` trên 75 Dev Videos)
- **Ma trận `5×4` (`E2` & `B2`, `thr=0.50`):** Chuyển từ `SceneAlerts` sang `PairEpisodeTracker` giúp `Event F1` tăng từ `0.1892` (`B2 scene`) và `0.1127–0.1765` (`learned scene`) lên **`0.3304`** (`E2_T0_last`, `TP=19, FP=40`), **`0.2963`** (`E2_B3_GRU`, `TP=20, FP=59`), **`0.2933`** (`E2_B3_TimeAware`, `TP=22/56`). `B2 + PairEpisodeDedup` đạt `0.2574` (`TP=13, FP=32`).
- **`E3` Event-Level (`thr=0.50 / 0.60`):** `E3_T0_last__pair_no_dedup__thr0.50` đạt `F1 = 0.2970` (`TP=15, FP=30`); khi siết thêm `near_miss_negative`, các nhánh `E3` standalone thận trọng hơn nên khi ghép với `F0_AND` đạt Precision rất cao (`0.7727–0.8000`).

---

## 7. Temporal Ablation trên `v026` (3-seed mean ± std)
| Model | Ordered PR-AUC | Shuffled PR-AUC | Ordered F1@0.5 | Shuffled F1@0.5 |
|---|---:|---:|---:|---:|
| `T0-last` | `0.5700 ± 0.0352` | — | `0.5600 ± 0.0152` | — |
| `T0-agg` | `0.7484 ± 0.0318` | — | `0.7223 ± 0.0288` | — |
| `B3-GRU` | **`0.7827 ± 0.0328`** | `0.7423 ± 0.0474` | **`0.7270 ± 0.0099`** | `0.6664 ± 0.0296` |
| `B3-TimeAware` | **`0.7673 ± 0.0537`** | `0.6926 ± 0.0296` | **`0.7384 ± 0.0621`** | `0.6361 ± 0.0744` |

Khi có `143` `near_miss_negative`, xáo trộn thứ tự thời gian làm giảm rõ rệt cả `B3-GRU` (`-0.0404` PR-AUC, `-0.0606` F1) và `B3-TimeAware` (`-0.0747` PR-AUC, `-0.1023` F1), chứng minh mô hình chuỗi thực sự khai thác thứ tự chuyển động trước va chạm.

---

## 8. Event Decision & Deduplication Isolation (`D0–D3` trên `E2_T0_last`)
- `D0 (thr=0.50, no dedup)`: `TP=18, FP=40, F1=0.3158` (`1766` raw active frames, `339` pair episodes).
- `D1 (thr=0.50, with dedup)`: `TP=10, FP=12, F1=0.2564` (`111` unique incidents, `228` suppressed pair episodes).
- `D2 (thr=0.60, no dedup)`: `TP=16, FP=15, Prec=0.5161, F1=0.3678` (`209` pair episodes).
- `D3 (thr=0.60, with dedup)`: `TP=11, FP=6, Prec=0.6471, F1=0.3014` (`81` unique incidents, `128` suppressed pair episodes).
- **Nguyên nhân mất 8 TP (`D0 → D3`):** `2` ca do ngưỡng `0.60`, `5` ca do `PairEpisodeDedupTracker` gộp/triệt tiêu TP khi có một cặp báo sai sớm trong cùng `1.50s` hoặc chung track ID, `1` ca do tương tác cả hai.

---

## 9. Fusion Comparison & Failure Analysis
- **E3 Fusion trên 75 dev videos (`PairEpisodeDedup`):**
  - **`F0_AND__E3_B3_GRU__thr0.60` (Selected Primary):** **`TP=17, FP=5, FN=39, Precision=0.7727, Recall=0.3036, Event F1=0.4359, Delay=0.201s`**, chỉ `2/19` video âm báo sai.
  - **`F3_OOF_Logistic__E3_T0_last__thr0.70` (High-Precision / Low-Cost Alternative):** **`TP=16, FP=4, Precision=0.8000, Recall=0.2857, Event F1=0.4211`** (`thr=0.60`: `TP=17, FP=8, F1=0.4198`). (Ghi chú: trọng số OOF `[0.4163, 2.2085, -0.9647]` đặt trọng số cao lên `app_s` nên phụ thuộc mức độ phơi nhiễm B0 trên tập ACCIDENT).
- **FN Breakdown (`F0_AND__E3_T0_last__thr0.60`):** `12` ca không có B2 candidate trong cửa sổ, `13` ca motion score dưới `0.60`, `23` ca bị khóa bởi cảnh báo sớm hoặc dedup.
- **Giải thích `B0_only (0.0267)` / `B1_only (0.0541)`:** `preexisting_alerts` (`46` ở B0, `35` ở B1) khóa `SceneAlerts(quiet=30)` qua mốc va chạm. Dù yếu khi đứng riêng, B0/B1 đóng vai trò bộ lọc appearance hiệu quả trong Fusion (`FP` giảm từ `18/16` xuống `3–5`).

---

## 10. Candidate Recovery Failed Experiment
- Nới gate lấy candidate (`recover_causal_candidates`) tăng `mean_cands/frame` (`1.099 -> 1.193`), giữ nguyên coverage `38/56 (67.86%)` nhưng làm **giảm** Event F1 (`E2_B3_GRU`: `0.2469 -> 0.1795`; `E2_T0_agg`: `0.2000 -> 0.1772`). Giữ nguyên candidate generator `b2_motion_v2.json`.

---

## 11. Formal System Benchmark (NVIDIA RTX 3050 Ti Laptop GPU, FP32)
| Config | E2E FPS | Model FPS | P50 (ms) | P95 (ms) | RAM (MB) | Torch Alloc (MB) | CUDA Process (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B0` (`yolov8s@960`) | `41.43` | `50.25` | `21.46` | `28.46` | `1407.3` | `104.61` | `955.8` |
| `B1` | `42.39` | `50.74` | `21.45` | `28.37` | `1428.3` | `147.90` | `997.8` |
| `B2` (`yolov8n@640`) | `33.67` | `44.13` | `24.40` | `31.83` | `1431.9` | `72.34` | `997.8` |
| `T0_last_E3` | `36.09` | `43.32` | `25.15` | `32.94` | `1405.5` | `84.15` | `1007.8` |
| `B3_GRU_E3` | `31.81` | `40.10` | `24.66` | `45.75` | `1393.4` | `96.57` | `1019.8` |
| **`Final_Fusion_F0_B3_GRU_E3`** | **`20.65`** | **`22.80`** | **`44.41`** | **`60.07`** | `1444.3` | `197.21` | `1057.8` |

- **2-Stream Simulated Interleaved Replay:** Aggregate **`19.38 FPS`** (`9.69 FPS/stream`, `mean_pair_step=98.83 ms`, `p95=112.94 ms`, `cuda_process=1061.8 MB`), xác nhận **1 stream Fusion chạy gần real-time (~20.65 FPS)** trên RTX 3050 Ti FP32 và **cô lập stream tốt** (`stream_1=1 incident, stream_2=0`).

---

## 12. Model Selection Decision & Demo Command
- **Primary Selected:** `F0_AND__E3_B3_GRU__thr0.60` (`configs/final_fusion_system_v1.json`, khóa tại `configs/final_locked_evaluation_v1.json`).
- **Demo Command:**
  ```powershell
  .\.venv\Scripts\python.exe -X utf8 -B scripts/run_collision_system.py --source data_samples/cadp/cadp_001407_clean_display20fps.mp4 --stream-id cadp_001407_demo --max-frames 135
  ```

---

## 13. Trả lời 9 câu hỏi nghiên cứu cốt lõi
1. **Learned motion verification có tốt hơn handcrafted rules?** Có: `E3_B3_TimeAware` (`PR-AUC=0.8193, F1=0.7586`) và `E3_B3_GRU` (`PR-AUC=0.8089`) vượt rõ `B2` (`0.7070, F1=0.3824`), và `Event F1` tăng từ `0.1892/0.2574` lên `0.3304` (standalone) và `0.4359` (Fusion).
2. **Motion history có giúp cải thiện?** Có: `T0-agg` (`0.7692`) và `B3-GRU` (`0.8089`) vượt xa `T0-last` (`0.5752`) trên `v026` common val.
3. **GRU có lợi thế đáng tin cậy so với MLP?** Có trên tập giàu hard-negative `v026`: `B3-GRU` (`0.8089`) và `B3-TimeAware` (`0.8193`) vượt `T0-agg` (`0.7692`), và trong Fusion `F0_AND__E3_B3_GRU` đạt `Event F1=0.4359` cao nhất.
4. **Near-miss negatives có cải thiện phân biệt va chạm?** Có: `E3_B3_GRU` tăng `PR-AUC` trên `v026` từ `0.6920` (`E2`) lên `0.8089` (`E3`).
5. **Time-aware representation có giá trị?** Có: `E3_B3_TimeAware` đạt pair-level cao nhất (`0.8193`), và nhạy nhất với thứ tự thời gian (`-0.0747` khi shuffle).
6. **Fusion có cải thiện so với standalone branches?** Có: `F0_AND__E3_B3_GRU` đạt `Event F1=0.4359`, `Precision=0.7727`, vượt mọi nhánh đơn (`B0=0.0267`, `B1=0.0541`, `B2=0.2574`, `T0/B3=0.29–0.33`).
7. **Trade-off tốt nhất giữa accuracy và system cost?** `F0_AND__E3_B3_GRU` cho accuracy tốt nhất (`20.65 FPS` E2E trên RTX 3050 Ti); nếu cần `>30 FPS`, dùng `T0_last_E3` (`36.09 FPS`) hoặc `B3_GRU_E3` (`31.81 FPS`) standalone.
8. **Kết luận chỉ đúng trên development?** Các con số trên `75` dev videos (`v011` ACCIDENT có phơi nhiễm nguồn B0) và trọng số `F3_OOF_Logistic` là kết quả development.
9. **Kết luận cần final independent test?** Khả năng tổng quát hóa thực tế của `F0_AND__E3_B3_GRU` và `B0/B1` trên `50 reserved_project_eval` + `5 locked TAD/test/normal` (+ UA-DETRAC test bổ sung nếu cần đa dạng negative).

---

## 14. Hạn chế & Final Evaluation Readiness
- **Hạn chế:** `12/56` ca mất do chưa có candidate B2; `PairEpisodeDedup` làm mất `5` TP khi có cảnh báo sớm; `5` clip `TAD/test/normal` còn ít về độ đa dạng kịch bản âm; `2`-stream Fusion trên RTX 3050 Ti FP32 chưa đạt real-time (`9.69 FPS/stream`).
- **Readiness:** `READY_FOR_FINAL_EVALUATION` — toàn bộ cohort khóa vẫn nguyên vẹn; chạy `scripts/run_independent_final_eval.py --confirm-open-locked-cohort` **chỉ sau khi người dùng xác nhận mở tập đánh giá độc lập**.
