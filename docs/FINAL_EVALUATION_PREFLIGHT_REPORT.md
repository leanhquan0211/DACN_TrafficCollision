# Final Evaluation Preflight Report — DACN Traffic Collision Detection

**Ngày kiểm tra:** 26/11/2026 (`Asia/Bangkok`)  
**Trạng thái:** **`READY_FOR_BLIND_GROUND_TRUTH_REVIEW`** *(kèm khả năng chạy ngay `FINAL_INFERENCE` trên original GT nếu người dùng xác nhận bỏ qua blind GT review)*  
**Cấu hình chính đã khóa:** `F0_AND__E3_B3_GRU__thr0.60` (`configs/final_fusion_system_v1.json`)  
**Cấu hình đối chứng đã khóa:** `F3_OOF_Logistic__E3_T0_last__thr0.70`

---

## 1. Tính nhất quán của Báo cáo Development

### 1.1. Bảng kết quả đầy đủ trên Common Evaluation Protocol (`75` dev videos: `56` dương, `19` âm `225.08s`)
| Model / Variant | Decision | Thr | TP | FP | FN | Precision | Recall | Event F1 | Neg Videos FP | Delay (s) | Ghi chú |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `B0_only` | `SceneAlerts` | 0.27 | 1 | 18 | 55 | 0.0526 | 0.0179 | 0.0267 | — | 0.000 | `46` preexisting locks |
| `B1_only` | `SceneAlerts` | 3/5+EMA | 2 | 16 | 54 | 0.1111 | 0.0357 | 0.0541 | — | 0.270 | `35` preexisting locks |
| `B2_Motion_Rules` | `SceneAlerts` | 0.50 | 7 | 11 | 49 | 0.3889 | 0.1250 | 0.1892 | 5/19 | 0.259 | Baseline quy tắc cũ |
| `B2_Motion_Rules` | `PairEpisodeDedup` | 0.50 | 13 | 32 | 43 | 0.2889 | 0.2321 | 0.2574 | 9/19 | 0.253 | `829` sup. dups |
| `E2_T0_last` | `PairEpisode` | 0.50 | 18 | 40 | 38 | 0.3103 | 0.3214 | 0.3158 | 4/19 | 0.143 | `D0` (time-norm) |
| `E2_T0_last` | `PairEpisodeDedup` | 0.60 | 11 | 6 | 45 | 0.6471 | 0.1964 | 0.3014 | 2/19 | — | `D3` |
| `E3_T0_last` | `PairEpisode` (time-norm) | 0.50 | 15 | 30 | 41 | 0.3333 | 0.2679 | 0.2970 | 3/19 | 0.167 | Standalone E3 |
| `E3_T0_agg` | `PairEpisode` (time-norm) | 0.50 | 19 | 63 | 37 | 0.2317 | 0.3393 | 0.2754 | 4/19 | 0.183 | Standalone E3 |
| `E3_B3_GRU` | `PairEpisodeDedup` | 0.60 | — | — | — | — | — | — | — | — | Qua Fusion `F0_AND` bên dưới |
| `E3_B3_TimeAware` | `PairEpisode` (time-norm) | 0.60 | 15 | 30 | 41 | 0.3333 | 0.2679 | 0.2970 | 4/19 | — | Standalone E3 |
| **`F0_AND__E3_B3_GRU` (Primary)** | `PairEpisodeDedup` | **0.60** | **17** | **5** | **39** | **0.7727** | **0.3036** | **0.4359** | **2/19** | **0.201** | **Selected Primary** |
| **`F3_OOF_Logistic__E3_T0_last` (Alt)** | `PairEpisodeDedup` | **0.70** | **16** | **4** | **40** | **0.8000** | **0.2857** | **0.4211** | — | **0.206** | **Secondary High-Prec** |

### 1.2. Ma trận `5×4` đầy đủ (`outputs/shared_evaluations/v021_fair_decision_matrix/decision_matrix.json`, `thr=0.50`)
| Model | `scene` (TP/FP/F1) | `pair` (TP/FP/F1) | `pair_time_norm` (TP/FP/F1) | `pair_dedup` (TP/FP/F1) |
|---|---|---|---|---|
| `B2` | 7 / 11 / `0.1892` | 23 / 225 / `0.1513` | 23 / 180 / `0.1776` | 13 / 32 / `0.2574` |
| `T0-last` (`E2`) | 6 / 6 / `0.1765` | 19 / 40 / `0.3304` | 18 / 40 / `0.3158` | 10 / 12 / `0.2564` |
| `T0-agg` (`E2`) | 4 / 8 / `0.1176` | 21 / 83 / `0.2625` | 20 / 77 / `0.2614` | 9 / 15 / `0.2250` |
| `B3-GRU` (`E2`) | 4 / 11 / `0.1127` | 20 / 59 / `0.2963` | 18 / 52 / `0.2857` | 9 / 18 / `0.2169` |
| `B3-TimeAware` (`E2`) | 6 / 12 / `0.1622` | 22 / 72 / `0.2933` | 20 / 62 / `0.2899` | 10 / 20 / `0.2326` |

### 1.3. Bảng Pair-Level `E0 / E1 / E2 / E3` (phân biệt `3-seed mean ± std` và `selected-ckpt`)
- **3-seed `mean ± std` trên validation riêng từng phiên bản (`experiment.json`):**
  - `E0 (v021)`: `T0-last` PR-AUC `0.6399±0.0085`, `T0-agg` `0.7477±0.0178`, `B3-GRU` `0.7372±0.0177`, `B3-TimeAware` `0.6654±0.0176`.
  - `E1 (v023 no-preimp)`: `T0-last` `0.6542±0.0018`, `T0-agg` `0.7940±0.0151`, `B3-GRU` `0.7548±0.0028`, `B3-TimeAware` `0.7929±0.0275`.
  - `E3 (v026 +143 near-miss)`: `T0-last` `0.5700±0.0352`, `T0-agg` `0.7484±0.0318`, `B3-GRU` **`0.7827±0.0328`** (`shuffled: 0.7423±0.0474`), `B3-TimeAware` `0.7673±0.0537` (`shuffled: 0.6926±0.0296`).
- **Selected-checkpoint trên cùng `35` common val groups (`v024` GT, `phase1_and_ablation_report.json`):**
  - `B2`: Trap PR-AUC `0.8006`, `F1@0.5=0.4685` (5 mức rời rạc).
  - `E0_B3_GRU`: `0.5912` → `E2_B3_GRU`: **`0.7738`** (`vs_preimp = 0.9731`). `E2_T0_agg`: `0.7385` (`F1@0.5=0.7536`).
  - Trên `v026` common val: `E3_B3_TimeAware` **`0.8193`** (`F1@0.5=0.7586`), `E3_B3_GRU` **`0.8089`**, `E3_T0_agg` `0.7692` (vượt `B2 = 0.7070, F1@0.5=0.3824`).

### 1.4. Đối soát `D0–D3` & `FN` của Primary `F0_AND__E3_B3_GRU`
- **`D0–D3` (`E2_T0_last`, `preflight_report.json`):**
  - `D0 (0.50, no dedup)`: `TP=18, FP=40, F1=0.3158` (`339` pair episodes)
  - `D1 (0.50, dedup)`: `TP=10, FP=12, F1=0.2564` (`111` incidents, `228` suppressed)
  - `D2 (0.60, no dedup)`: `TP=16, FP=15, Prec=0.5161, F1=0.3678` (`209` pair episodes)
  - `D3 (0.60, dedup)`: `TP=11, FP=6, Prec=0.6471, F1=0.3014` (`81` incidents, `128` suppressed)
  - **Giải thích `18 → 11 TP`:** `gross_lost_tp = 8` (`67eBRe-YfEE_2_00`, `6mVcTFd5TzI_0_00`, `EN-JKUXkwPQ_2_00`, `IAhGJNVqs1M_10_00`, `Xu1KsH1j2iQ_1_00`, `YTOvt3Ac1z4_0_00`, `mOwuW8t6-GQ_2_00`, `mhQIf0yVU3g_1_00`), `gained_tp = 1` (`y4Evv5By6sg_1_00` — nâng ngưỡng lên `0.60` loại FP sớm trước onset giúp cảnh báo thật không bị dedup khóa), nên **net = `18 - 8 + 1 = 11 TP`**.
- **FN breakdown thực tế của Primary `F0_AND__E3_B3_GRU__thr0.60` (`39` FNs, không dùng số của `T0-last`):**
  - `motion_no_candidate_in_window`: `12`
  - `motion_below_thr (< 0.60)`: `7`
  - `early_or_dedup_locked`: `20`
  - `b0_b1_missed_in_window`: `0` *(trên dev cohort có phơi nhiễm nguồn B0)*.

---

## 2. Xác minh Final Model Lock & Demo `CADP_001407`
- **Hash Lock (`7/7` khớp SHA256 100%):** `system_config`, `B0_yolov8s_960`, `B2_yolov8n_640`, `E3_B3_GRU_v003` + scaler, `E3_T0_last_v003` + scaler đều trả về `true` sau khi sửa `collision_system.py`.
- **Đối chiếu Demo `CADP_001407` (`20.0 FPS`, `onset=96`, `orig_onset_s=4.80s`):**
  - Hệ thống mở cảnh báo tại **frame `88` (`4.40s`, `delta = -0.40s`)**, đúng cặp `[1, 26]`, `confidence = 0.7767`, `b0_max_conf = 0.9469`.
  - Theo `score_episode_window` (`expanded-dev-pts-v1`), frame `88` được xếp loại **`outside_window_before` (`unknown`)** — **không phải Event TP** dù bắt đúng cặp xe.

---

## 3. Final Cohort Metadata & Ground-Truth Readiness
- **Positive Cohort (`reserved_project_eval_manifest.json`):**
  - `50` video (`50` nguồn độc lập, `50/50` file MP4 có sẵn trên đĩa), `50` sự kiện dương có `accident_frame` & `author_bbox_norm`, `12,380` frame, `559.62s` (`25` day / `25` night; `14` head-on, `12` rear-end, `12` sideswipe, `12` t-bone).
  - **Overlap:** **`0` trùng** với `75` dev videos, `v011`, `Human Review`, và `E0–E3 (v021/v023/v024/v026)`. **Lưu ý minh bạch:** các video này nằm trong `ACCIDENT author-train` nên có tên trong `b0_*_asset_hashes.json` (B0 historical exposure).
- **Negative Cohort (`5 locked TAD/test/normal`):** `videox_test_F3/F4/F9/F10/F11.mp4` (`5/5` tồn tại trên đĩa). Đa dạng kịch bản âm còn hẹp (`5` clip).
- **Ground-Truth Reliability:** Human Review trên `ACCIDENT` từng phát hiện `11/23` ca lệch `> 0.5s` và `10/23` ca lệch `> 1.0s` (tới `11.333s`), đồng thời manifest chưa có track-ID pair GT để đo `correct-pair recall`.

---

## 4. Runner Readiness & Exact Commands
- Đã nâng cấp & chạy `--dry-run` thành công (`PASSED`, `7/7` hashes OK, smoke test `CADP_001407` 135 frames OK) trên [run_independent_final_eval.py](file:///n:/OneDrive/UIT/HK1/%C4%90ACN/DACN_TrafficCollision/scripts/run_independent_final_eval.py).
- **Trạng thái cuối:** **`READY_FOR_BLIND_GROUND_TRUTH_REVIEW`** *(do rủi ro lệch timestamp gốc tới `11.333s` trên `ACCIDENT` và thiếu pair GT; nếu bạn xác nhận chạy thẳng trên original GT, pipeline đã sẵn sàng 100%)*.
- **Lệnh chạy khi bạn xác nhận mở tập khóa:**
  ```powershell
  .\.venv\Scripts\python.exe -X utf8 -B scripts/run_independent_final_eval.py --confirm-open-locked-cohort
  ```
  *(Hoặc kèm `--corrected-gt <path_blind_gt.json>` sau khi hoàn tất blind GT review để xuất song song kết quả Original GT và Corrected GT).*
