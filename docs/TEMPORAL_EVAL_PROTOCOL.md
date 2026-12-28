# Formal Training & Evaluation Protocol (`temporal-eval-protocol-v1`)

1. **Models under comparison (same candidate pool, same group split, same causal target):**
   - `B2 Motion Rules` (frozen baseline `b2_baseline_freeze_v1.json`)
   - `T0-last MLP` (single-frame causal vector + observation mask `[21]`)
   - `T0-aggregate MLP` (window summary stats + valid ratio + PTS duration `[67]`)
   - `B3-GRU` (causal sequence `[T, 21]` with left-padded packed masking)
   - `Shortcut-only` (6 metadata features only: `valid_obs_count`, `padding_ratio`, `mean_track_age`, `fps_est`, `window_duration_s`, `missing_obs_ratio`)

2. **Required Ablations:**
   - **Circular supervision check:** `Gold-only` (manually verified + VATIC GT) vs `Gold + Pseudo-label` evaluated strictly on the **same Gold validation split**.
   - **Temporal order check:** Shuffling time steps inside `B3-GRU` windows to verify sequence order actually contributes beyond `T0-aggregate`.
   - **Learning curves:** Performance vs number of independent training events (`30, 50, 100, ...`).

3. **Metrics:**
   - **Pair/Window level:** Precision, Recall, F1, PR-AUC.
   - **Event level:** Correct-pair event recall, candidate coverage, Event TP/FP/FN, FP/hour on negative clips, detection delay (s), full-pipeline latency (ms/frame), and per-camera/source breakdown.
