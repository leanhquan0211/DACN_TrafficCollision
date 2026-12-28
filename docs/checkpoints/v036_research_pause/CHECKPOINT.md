# Research Checkpoint: v036 — E4a Ready for GPU Pilot — Research Paused

- **Checkpoint Timestamp:** `2026-11-27T15:25:00+07:00` (`Asia/Bangkok`)
- **Project:** `DACN_TrafficCollision` (`N:\OneDrive\UIT\HK1\ĐACN\DACN_TrafficCollision`)
- **Pause Decision:** All development, E4a GPU extraction, training, tuning, and model changes are **PAUSED** at this checkpoint.

---

## 1. Component & Milestone Status Matrix

| Workstream | Status | Key Artifact / Evidence | Notes |
|---|---|---|---|
| **B0 (`yolov8s@960`) Baseline** | **COMPLETED** (Frozen) | `outputs/training/b0_s960_v1/weights/best.pt`, `configs/b0_s960_v1.json` | Trained 100 epochs on `b0_normal_expanded_v1` (`2,170` images). |
| **B1 (`3-of-5` + EMA) & B2 (`yolov8n@640` + ByteTrack)** | **COMPLETED** (Frozen) | `configs/b2_motion_v2.json`, `docs/B2_BASELINE_FINAL.md` | Operational baselines frozen before E3/v033. |
| **T0/B3 Temporal Learning (`E0–E3`)** | **COMPLETED** | `outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/`, `05_b3_gru/v003_hardneg_nearmiss/`, `outputs/data_audits/v020_kaggle_merged_release/` | `v020` has `184` groups, `536` windows (`105` pos / `431` neg). |
| **Temporal Ablation & Fusion Calibration** | **COMPLETED** | `outputs/shared_evaluations/v024_phase1_and_temporal_ablation/`, `v025_e3_event_calibration_fusion/` | Locked `Primary_F0_AND_B3_GRU_thr0.60` & `Secondary_F3_OOF_T0_last_thr0.70`. |
| **System Performance Benchmark** | **COMPLETED** | `outputs/shared_evaluations/v026_formal_system_benchmark/formal_system_benchmark.json` | Measured on RTX 3050 Ti Laptop GPU (`41.43 fps` E2E B0). |
| **Human Blind GT Annotation** | **COMPLETED** (Locked) | `data/reviews/blind_gt_review_v1.json`, `outputs/final_evaluation/v033_locked_final_results/locked_manifests/` | Reconciled car-to-car collision scope & aftermath/edited exclusions. |
| **v033 Final Evaluation (`408` videos, `9` configs)** | **COMPLETED** (Locked) | `outputs/final_evaluation/v033_locked_final_results/final_eval_aggregated_v033.json`, `COMPLETION_MARKER.txt` | `6/6` batches verified (`408/408` unique videos). |
| **v034 Post-Evaluation Failure Analysis** | **COMPLETED** | `outputs/final_evaluation/v034_post_evaluation_analysis/V034_POST_EVALUATION_REPORT.md`, `tests/test_v034_eval_correctness.py` (2/2) | Decomposed FP (`89.30%` Cohort C neg duration on UA-DETRAC) & FN. |
| **v035 Evaluation Parity & E4 Research Plan** | **COMPLETED** | `outputs/research_planning/v035_evaluation_parity_and_e4_plan/V035_EVALUATION_PARITY_AND_E4_PLAN.md` | Identified `inc_cnt == 0` 1-event cap divergence in `kaggle_final_eval_worker.py`. |
| **v036 Phase A — Corrected B0/B1 Parity** | **COMPLETED** | `outputs/research_planning/v036_parity_and_e4_preparation/phase_a_corrected_b0_b1_results.json` | Both `part-1` (`53` vid, `42.58 fps`) & `part-2` (`54` vid, `42.53 fps`) COMPLETE on T4. Uncapped `B0_scene_quiet30`: `1 TP / 552 FP`; `B1_scene_quiet30`: `1 TP / 523 FP`. |
| **v036 Phase B — E4 Dataset Manifests** | **COMPLETED** (Locked) | `outputs/research_planning/v036_parity_and_e4_preparation/manifests/` | `743` train / `122` val / `217` new independent test ACCIDENT + `27` TAD normal; `0` video/group overlaps. |
| **UA-DETRAC 43 Non-v033 Screening** | **PARTIALLY COMPLETED** | `manifests/e4_ua_detrac_screening.json` | `32` `v009_protected`, `3` `e3_v20`, **`8` unexposed pending visual normal-traffic screen** (**BLOCKER** for adding new UA-DETRAC). |
| **Cache Compatibility & Smoke Tests** | **COMPLETED** | `tests/test_v036_e4_readiness.py` (2/2), `tests/test_v036_b0_b1_parity.py` (3/3) | Isolated negative (`MVI_20011.mp4`, `664` fr) & positive (`-RE3XseZINA_00`, `cadp_001407`) smoke tests passed. |
| **E4a GPU Pilot (`4` videos)** | **READY** (Not Submitted) | `manifests/e4a_pilot_manifest.json`, `e4a_requirements.txt` | Ready to submit when research resumes. |
| **E4a Full Extraction (`8` batches, `706` videos)** | **PLANNED / NOT STARTED** | `manifests/e4a_extraction_batches.json` | `266,863` frames, `1,670.8 MB`, est. `~68.3 min` T4. |
| **E4a Training / E4b–E4d / B0 Retrain** | **NOT STARTED** | — | Explicitly paused. Note `E4a` = original E4 Data Scaling (`B0`, `T0/GRU` arch & recipe unchanged); `E4b/c/d` are optional post-v034 proposals. |
