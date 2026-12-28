# Evidence & Figures Inventory (Original Project Paths)

> Catalogs existing figures, tables, logs, and verification artifacts on disk (`10,457` image files across `outputs/`). No files were duplicated.

---

## 1. Model Training Curves & Detection Diagnostics
- **B0 (`YOLOv8s@960`) training curves, confusion matrix, PR curves & sample batches:**
  - `outputs/training/b0_s960_v1/results.csv`
  - `outputs/training/b0_s960_v1/cases_val/`
  - `outputs/training/b0_s960_v1/metrics_val/`
  - `outputs/training/b0_s960_v1/train_batches/`
  - `outputs/training/b0_s960_v1/operating_point_v1/`
- **B0 Pilot & Hard-Negative Diagnostics:**
  - `docs/b0_pilot_audit.md`
  - `docs/B0_HARD_NEGATIVE_AB.md`

## 2. Collision Evidence Images, Spot-Checks & Pair Audits
- **B2 Baseline Visual Evidence (`DETRAC` & `CADP`):**
  - `docs/B2_BASELINE_FINAL.md`
  - `docs/B2_COLLISION_VERIFIER.md`
  - `outputs/audits/b2_motion_v1/cadp_001407_pair_audit.json`
- **Pseudo-Label & Kaggle Batch Spot-Check Grids:**
  - `outputs/data_audits/v013_pair_temporal_pseudo/pseudo_label_spot_check.jpg`
  - `outputs/data_audits/v017_kaggle_batch1_release/batch1_spot_check.jpg`
  - `outputs/data_audits/v020_kaggle_merged_release/pseudo_label_spot_check.jpg`
- **ACCIDENT Frame Expansion Samples:**
  - `outputs/audits/accident_expansion/images/`

## 3. Evaluation Tables, Benchmarks & Human GT Evidence
- **Human Blind GT Review Storage:** `data/reviews/blind_gt_review_v1.json`
- **Independent Cohort Qualification:** `data/reviews/independent_cohort_qualification_v2.json`
- **Development Ablation & Fusion Calibration:**
  - `outputs/shared_evaluations/v024_phase1_and_temporal_ablation/phase1_and_ablation_report.json`
  - `outputs/shared_evaluations/v025_e3_event_calibration_fusion/e3_event_calibration_fusion_report.json`
- **System Latency & Throughput Benchmark:**
  - `outputs/shared_evaluations/v026_formal_system_benchmark/formal_system_benchmark.json`
- **v033 Locked Final Evaluation (`408` videos, `9` configs):**
  - `outputs/final_evaluation/v033_locked_final_results/FINAL_EVALUATION_REPORT_v033.md`
  - `outputs/final_evaluation/v033_locked_final_results/final_eval_aggregated_v033.json`
  - `outputs/final_evaluation/v033_locked_final_results/per_video_predictions_summary.csv`
  - `outputs/final_evaluation/v033_locked_final_results/COMPLETION_MARKER.txt`
- **v034 Failure Analysis & v036 Phase A Parity:**
  - `outputs/final_evaluation/v034_post_evaluation_analysis/V034_POST_EVALUATION_REPORT.md`
  - `outputs/final_evaluation/v034_post_evaluation_analysis/v034_analysis_data.json`
  - `outputs/research_planning/v036_parity_and_e4_preparation/phase_a_corrected_b0_b1_results.json`
  - `outputs/research_planning/v036_parity_and_e4_preparation/V036_PARITY_AND_E4_PREPARATION_REPORT.md`

## 4. Existing Progress Reports & Slides
- `docs/BAO_CAO_TIEN_DO_DACN.md` & `docs/BAO_CAO_TIEN_DO_DACN.pdf`
- `docs/SLIDE_TIEN_DO_DACN.pdf` & `docs/CHU_THICH_SLIDE_DACN.md`
