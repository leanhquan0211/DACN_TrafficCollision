# Research Report Handoff (Thesis Writing Source Document)

> All metrics, dataset counts, and file paths below are verified from project artifacts on disk as of `2026-11-27`. Negative/unfavorable findings are preserved verbatim without selective filtering.

---

## 1. Research Overview
- **Topic:** *Traffic Collision Detection in Surveillance (CCTV) Videos* (`DACN_TrafficCollision`).
- **Problem & Motivation:** Frame-level accident detectors (`B0`) fire heavily on normal dense traffic (`94.74%` video-level false alarm rate on Cohort C negatives), while heuristic motion rules (`B2`) fire on overlapping/crossing non-colliding vehicles (`1,545 FP` on Cohort C). The project investigates whether causal pair-level temporal verifiers (`T0` MLP, `B3` GRU, `B3-TimeAware`) and appearance+motion fusion (`Primary F0_AND`, `Secondary F3_OOF_Logistic`) improve strict onset localization (`[t_impact, t_impact + 0.5s]`, `pre_impact_strict_zero=True`) and reduce false alarms per hour (`FP/hr`).
- **Contributions Implemented:**
  1. End-to-end causal multi-stage architecture (`YOLOv8s@960` appearance + `YOLOv8n@640` + `ByteTrack` + `20`-dim pair motion features + `T0/B3` temporal verifiers + `PairEpisodeDedupTracker`).
  2. Strict source-group-disjoint data governance (`v009` quarantine, `v020` causal temporal release, `v033` 408-video locked evaluation).
  3. Comprehensive failure & parity diagnostics (`v034` FP/FN decomposition, `v035` evaluation parity, `v036` uncapped B0/B1 Kaggle parity).
- **Key Limitations:** Severe domain shift & unbounded multi-pair re-arming (`1.50s` / `0.22` dist) on long dense `UA-DETRAC` clips (`89.30%` of Cohort C negative duration), low strict-event recall (`0.1154–0.1923` on Cohort C), and limited temporal training scale in `E3` (`184` groups / `536` windows).

---

## 2. System Architecture & Methodology (Implemented vs Proposed)
- **Implemented & Evaluated (`9` Locked Configurations in `configs/final_fusion_system_v1.json`):**
  1. `B0`: `YOLOv8s` (`imgsz=960`, `FP32`, `conf=0.27`, `iou=0.70`, `max_det=100`).
  2. `B1`: Causal temporal filter over `B0` (`3-of-5` window + EMA `alpha=0.40`).
  3. `B2`: `YOLOv8n` (`imgsz=640`) + `ByteTrack` + `MotionFeatures` (`configs/b2_motion_v2.json`).
  4. `E3_T0_last` / `E3_T0_agg`: Static/aggregated MLP pair verifiers (`outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/`).
  5. `E3_B3_GRU` / `E3_B3_TimeAware`: Causal GRU over `8`-step pair windows (`20` base features + `1` `observation_mask` = `21` input channels, `outputs/baselines/05_b3_gru/v003_hardneg_nearmiss/`).
  6. `Secondary_F3_OOF_T0_last_thr0.70`: Calibrated logistic fusion (`f3_weights=[0.4163, 2.2085, -0.9647]`, `thr=0.70`).
  7. `Primary_F0_AND_B3_GRU_thr0.60`: `B1_active AND (B3_GRU >= 0.60)`.
  - **Event Decision (`src/pair_event_decision.py`):** `PairEpisodeDedupTracker` (`confirm_frames=2`, `low_threshold=0.25`, `rearm_low_s=0.15s`, `missing_expire_s=1.0s`, `dedup_window_s=1.50s`, `max_center_dist_norm=0.22`).
- **Proposed Only (NOT Implemented):** `E4b` (Candidate Pair Refinement), `E4c` (Scene-level Event Decision Refinement), `E4d` (Combined), `B0` hard-negative retrain.

---

## 3. Dataset & Experimental Methodology
- **Datasets Used:** `ACCIDENT Real v9` (`1,377` MP4s), `TAD` (`120` MP4s, `64` normal), `UA-DETRAC` (`100` `MVI_*` sequences, `57` converted to 25fps MP4 for `v033`), `CADP` (`001407` clean debug/GT sequence).
- **v033 Locked Final Evaluation (`408` Unique Videos = `264` ACCIDENT + `87` TAD + `57` UA-DETRAC):**
  - **Cohort B Extended (`344` videos):** `250` car-to-car positives + `94` negatives (`37` TAD + `57` UA-DETRAC/B0).
  - **Cohort C Independent (`107` videos):** `31` video-level positives (`26` strict-event eligible) + `76` negatives (`19` TAD `391.89s` = `10.70%` + `57` UA-DETRAC `3,270.16s` = `89.30%`; total `3,662.05s`).
  - **Cohort E (`42` other-collision) & Cohort F (`37` aftermath + `17` edited stress test).**
- **Strict Protocol (`configs/temporal_eval_protocol_v1.json` + `src/expanded_event_evaluator.py`):**
  - On-time TP iff `t_impact <= t_alert <= t_impact + 0.5s` (`early_window_s=0.0`, `pre_impact_strict_zero=True`). Pre/post-impact alerts on positives are `unknown`; extra alerts inside window are `duplicate`; all alerts on negatives are `fp` (`FP/hr`).

---

## 4. Failure Analysis & Limitations (`v034`–`v036`)
1. **[PROVEN] Unbounded Multi-Pair & 1.5s Re-Arming (`PairEpisodeDedupTracker`):** `94.6%` of `E3_B3_TimeAware` Cohort C FPs (`1,533/1,621`) and `95.6%` of `Primary_F0` FPs (`765/800`) occur on 57 dense `UA-DETRAC` clips (up to `71` FPs on `MVI_40191`). `96.4%` (`1,562/1,621`) carry distinct `track_ids` (distinct tracker pairs, though ByteTrack ID switches may inflate distinct IDs).
2. **[PROVEN] `B0` Domain Shift + `v033` 1-Event Cap vs Uncapped Parity (`v036` Phase A):**
   - `B0` fires on `72/76 (94.74%)` negative videos (`B1`: `68/76 = 89.47%`).
   - In `v033`, `kaggle_final_eval_worker.py` (`inc_cnt == 0`) capped `B0`/`B1` at 1 event/video (`72`/`68` FP, `1` TP).
   - **v036 Phase A (`SceneAlerts('b1-only', 30)`, uncapped on all `107` Cohort C videos):** `B0_scene_quiet30` jumped to **`552 FP`** (`542.65 FP/hr`) and `B1_scene_quiet30` to **`523 FP`** (`514.14 FP/hr`), while strict `TP` remained **`1`** (`FN=25`, `Recall=0.0385`)! This proves removing the 1-event cap alone does **not** fix strict onset recall for appearance baselines.
3. **[LIMITATION] Missing Frame-Level Detector/Rejected-Pair Evidence in `v033`:** `predictions_b*.jsonl` omits raw YOLO boxes and rejected candidate pairs, so `3–4` zero-score Cohort C FNs cannot be partitioned into YOLO miss vs ByteTrack drop vs pair-filter miss without re-running detector cache.
