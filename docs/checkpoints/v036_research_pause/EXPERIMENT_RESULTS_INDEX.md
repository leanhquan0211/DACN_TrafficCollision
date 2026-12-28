# Experiment Results Index (Observed Metrics & Source Artifacts)

> All tables below link directly to verified artifacts on disk. Do not average or sum overlapping cohorts as unique video counts.

---

## 1. B0 Appearance Detector & System Benchmark
- **B0 (`YOLOv8s@960`, FP32):**
  - Config: [configs/b0_s960_v1.json](../../../configs/b0_s960_v1.json) (`100` epochs, `b0_normal_expanded_v1`: `1,841` train / `217` val / `112` legacy test).
  - Weights: [outputs/training/b0_s960_v1/weights/best.pt](../../../outputs/training/b0_s960_v1/weights/best.pt)
  - Training CSV: [outputs/training/b0_s960_v1/results.csv](../../../outputs/training/b0_s960_v1/results.csv)
- **System Performance Benchmark (RTX 3050 Ti Laptop GPU, FP32):**
  - Artifact: [outputs/shared_evaluations/v026_formal_system_benchmark/formal_system_benchmark.json](../../../outputs/shared_evaluations/v026_formal_system_benchmark/formal_system_benchmark.json)
  - `B0` (`imgsz=960`): `755` frames in `18.224s` -> **`41.43 fps` end-to-end** (`50.25 fps` model-only, `1.84x` realtime vs `22.43 fps` input).
- **Development Ablations & Fusion Calibration:**
  - Temporal ablation (`v024`): [outputs/shared_evaluations/v024_phase1_and_temporal_ablation/phase1_and_ablation_report.json](../../../outputs/shared_evaluations/v024_phase1_and_temporal_ablation/phase1_and_ablation_report.json)
  - Fusion calibration (`v025`): [outputs/shared_evaluations/v025_e3_event_calibration_fusion/e3_event_calibration_fusion_report.json](../../../outputs/shared_evaluations/v025_e3_event_calibration_fusion/e3_event_calibration_fusion_report.json)

---

## 2. v033 Locked Final Evaluation (`408` Unique Videos, `9` Configurations)
Source: [outputs/final_evaluation/v033_locked_final_results/final_eval_aggregated_v033.json](../../../outputs/final_evaluation/v033_locked_final_results/final_eval_aggregated_v033.json) & [FINAL_EVALUATION_REPORT_v033.md](../../../outputs/final_evaluation/v033_locked_final_results/FINAL_EVALUATION_REPORT_v033.md)

### 2.1 Cohort C Independent — Strict Event (`26` pos + `76` neg = `102` videos, `4,206.02s`)
| Config | TP | FP | FN | Precision | Recall | F1 | FP/hr |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B0` *(1-event cap)* | 1 | 72 | 25 | 0.0137 | 0.0385 | 0.0202 | 70.78 |
| `B1` *(1-event cap)* | 1 | 68 | 25 | 0.0145 | 0.0385 | 0.0211 | 66.85 |
| `B2` | 4 | 1545 | 22 | 0.0026 | 0.1538 | 0.0051 | 1518.82 |
| `E3_T0_last` | 3 | 1490 | 23 | 0.0020 | 0.1154 | 0.0039 | 1463.77 |
| `E3_T0_agg` | 4 | 1636 | 22 | 0.0024 | 0.1538 | 0.0048 | 1607.29 |
| `E3_B3_GRU` | 4 | 1630 | 22 | 0.0024 | 0.1538 | 0.0048 | 1601.40 |
| `E3_B3_TimeAware` | 5 | 1622 | 21 | 0.0031 | 0.1923 | 0.0060 | 1593.53 |
| `Secondary_F3_OOF_T0_last_thr0.70` | 3 | 385 | 23 | 0.0077 | 0.1154 | 0.0145 | 378.48 |
| `Primary_F0_AND_B3_GRU_thr0.60` | 4 | 800 | 22 | 0.0050 | 0.1538 | 0.0096 | 786.44 |

### 2.2 Cohort C Independent — Video-Level (`31` pos + `76` neg = `107` videos)
| Config | TP | FP | TN | FN | Precision | Recall | F1 | FA Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0` | 31 | 72 | 4 | 0 | 0.3010 | 1.0000 | 0.4627 | 0.9474 |
| `B1` | 29 | 68 | 8 | 2 | 0.2990 | 0.9355 | 0.4531 | 0.8947 |
| `B2` | 27 | 70 | 6 | 4 | 0.2784 | 0.8710 | 0.4219 | 0.9211 |
| `E3_T0_last` | 24 | 69 | 7 | 7 | 0.2581 | 0.7742 | 0.3871 | 0.9079 |
| `E3_T0_agg` | 26 | 69 | 7 | 5 | 0.2737 | 0.8387 | 0.4127 | 0.9079 |
| `E3_B3_GRU` | 27 | 69 | 7 | 4 | 0.2812 | 0.8710 | 0.4252 | 0.9079 |
| `E3_B3_TimeAware` | 26 | 70 | 6 | 5 | 0.2708 | 0.8387 | 0.4094 | 0.9211 |
| `Secondary_F3_OOF_T0_last_thr0.70` | 13 | 47 | 29 | 18 | 0.2167 | 0.4194 | 0.2857 | 0.6184 |
| `Primary_F0_AND_B3_GRU_thr0.60` | 19 | 61 | 15 | 12 | 0.2375 | 0.6129 | 0.3423 | 0.8026 |

---

## 3. v036 Phase A — Corrected Uncapped B0/B1 Parity (`SceneAlerts('b1-only', 30)`)
Source: [outputs/research_planning/v036_parity_and_e4_preparation/phase_a_corrected_b0_b1_results.json](../../../outputs/research_planning/v036_parity_and_e4_preparation/phase_a_corrected_b0_b1_results.json) (`107` Cohort C videos, `103,530` frames on 2 Kaggle Tesla T4 GPUs: `part1` `42.58 fps`, `part2` `42.53 fps`).

| Config | Cohort | TP | FP | FN | Precision | Recall | F1 | FP/hr |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `B0_scene_quiet30` | Strict Combined (`76` neg) | 1 | 552 | 25 | 0.0018 | 0.0385 | 0.0035 | 542.65 |
| `B0_scene_quiet30` | Strict Verified TAD (`19` neg) | 1 | 56 | 25 | 0.0175 | 0.0385 | 0.0241 | 514.43 |
| `B1_scene_quiet30` | Strict Combined (`76` neg) | 1 | 523 | 25 | 0.0019 | 0.0385 | 0.0036 | 514.14 |
| `B1_scene_quiet30` | Strict Verified TAD (`19` neg) | 1 | 48 | 25 | 0.0204 | 0.0385 | 0.0267 | 440.94 |
