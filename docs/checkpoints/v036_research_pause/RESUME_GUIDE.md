# Resume Guide — Continuing from Checkpoint `v036_research_pause`

> **Read this file + `CHECKPOINT.md` + `WORKLOG.md` first** instead of re-reading full conversation history or re-running global project audits.

---

## 1. Environments & Key Entrypoints
- **Main Python env:** `.venv\Scripts\python.exe` (`Python 3.12.10`, `torch==2.11.0+cu128`, `ultralytics==8.4.178`, `numpy==2.5.2`, `opencv-python==5.0.0.93`, `lap==0.5.13`).
- **Kaggle CLI env:** `.venv-kaggle\Scripts\python.exe -X utf8 -m kaggle ...` (account: `laqun0211`).
- **Dashboard env:** `.venv-dashboard\Scripts\python.exe` (see `frontend/README.md`).
- **Locked E4a Kaggle requirements:** `outputs/research_planning/v036_parity_and_e4_preparation/e4a_requirements.txt`.

## 2. Locked Checkpoints, Configs & Manifests (DO NOT MODIFY)
- **System Config (`9` Locked Configs):** `configs/final_fusion_system_v1.json`
- **Eval Protocol:** `configs/temporal_eval_protocol_v1.json`, `src/expanded_event_evaluator.py`
- **B0 Weights:** `outputs/training/b0_s960_v1/weights/best.pt`
- **E3 Temporal Checkpoints:** `outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/`, `outputs/baselines/05_b3_gru/v003_hardneg_nearmiss/`
- **v033 Locked Manifests & Results:** `outputs/final_evaluation/v033_locked_final_results/locked_manifests/` & `final_eval_aggregated_v033.json`
- **E4a Manifests (`outputs/research_planning/v036_parity_and_e4_preparation/manifests/`):**
  - `e4_training.json` (`743` ACCIDENT / `595` groups + `17` TAD normal)
  - `e4_validation.json` (`122` ACCIDENT / `100` groups + `3` TAD normal)
  - `e4_new_independent_test.json` (**LOCKED**: `217` ACCIDENT / `217` groups + `7` TAD normal; `0` B0/E3 exposure)
  - `e4_protected_excluded.json` (`408` `v033` + `31` `single` + `v009`)
  - `e4_ua_detrac_screening.json` (`32` `v009_protected`, `3` `e3_v20`, `8` pending visual screen)
  - `e4a_pilot_manifest.json` (`4` dev videos: `-RE3XseZINA_00`, `-i9bRJWMtTo_00`, `20220518_acci-bg56`, `20220518_acci-bg6`)
  - `e4a_extraction_batches.json` (`8` batches, `706` videos, `266,863` frames, `1,670.8 MB`)

## 3. Exact Ordered Steps When Resuming
1. **Verify readiness tests locally (fast, no GPU):**
   ```powershell
   .venv\Scripts\python.exe -X utf8 -c "import tests.test_v034_eval_correctness, tests.test_v036_b0_b1_parity, tests.test_v036_e4_readiness"
   ```
2. **Verify `(8, 20)` vs `(8, 21)` feature-to-model input alignment:**
   `extract_pair_windows` produces `(8, 20)` `features` + `8`-step `observation_mask`, which `PairTemporalDataset` (`src/pair_temporal_dataset.py` line 767) concatenates into `(8, 21)` for `T0`/`B3` checkpoints. Confirm `e4` training pipeline uses the exact same `make_pair_dataloaders` / `train_and_eval_temporal.py` path before launching training.
3. **(Optional) Visual Normal-Traffic Screen of `8` Unexposed `UA-DETRAC` Sequences:**
   Inspect `['MVI_39031', 'MVI_39211', 'MVI_39271', 'MVI_39311', 'MVI_39361', 'MVI_39371', 'MVI_39401', 'MVI_40701']` from `DETRAC-Images.zip` before adding any new UA-DETRAC clips to `e4_training` or `e4_new_independent_test`.
4. **Submit E4a 4-Video Kaggle GPU Pilot (`e4a_pilot_manifest.json`):**
   Use `kaggle_extract_b2_batch.py` (already smoke-tested in isolated bundle!), verify throughput, output-only export (no `repo/` or raw MP4 in `/kaggle/working/`), and `signals.jsonl` -> `extract_pair_windows` compatibility.
5. **Run Full E4a Extraction (`8` batches) -> Train E4a (`Data Scaling Only`, keeping `B0`, `T0/GRU` arch & recipe unchanged) -> Evaluate on `v033` Cohort C (comparison only) + `e4_new_independent_test.json`.**

## 4. Strict Prohibitions ("Never Do")
- Never use `v033` (`408` videos) or `v009` protected clips for E4 training.
- Never leak `e4_new_independent_test.json` (`217` ACCIDENT + `7` TAD) into training, threshold tuning, or smoke tests.
- Never export `/kaggle/working/repo` or raw MP4s from Kaggle notebooks.
- Never store orchestrator lock/status/staging inside `OneDrive` (always use `%LOCALAPPDATA%`).
- Never use LLM polling loops for Kaggle jobs.
