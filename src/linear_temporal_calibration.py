"""Frozen spatial score temporal contrast; no B0, learned clock, fitting or GT inputs."""
from __future__ import annotations
import math
from src.causal_score_contrast import contrast_scores


def temporal_bank(records, streams):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    if set(records) != set(streams):
        raise ValueError('Whole source populations differ')
    bank = {name: {} for name in ['raw', 'contrast0.5', 'contrast1.0', 'contrast2.0', 'contrast4.0', 'constant_reference']}
    maximum_roundtrip_delta = 0.
    for vid, record in records.items():
        rows = streams[vid]
        if len(rows) != len(record['timestamps_s']) or any(row['frame_index'] != frame or abs(row['timestamp_s'] - t) > 1e-6 for row, frame, t in zip(rows, record['frame_indices'], record['timestamps_s'])):
            raise ValueError('Full prefix frame/native clock differs')
        seeds = [[], [], []]
        raw = []
        for row in rows:
            values = row['seed_probabilities']
            if len(values) != 3 or any(not math.isfinite(p) or not 0 <= p <= 1 for p in values):
                raise ValueError('Exactly three finite valid frozen probabilities required')
            if abs(row['mean_probability'] - sum(values) / 3) > 1e-12:
                raise ValueError('Frozen seed mean changed')
            raw.append(row['mean_probability'])
            for i, value in enumerate(values):
                clipped = min(1 - 1e-7, max(1e-7, value))
                logit = math.log(clipped) - math.log1p(-clipped)
                restored = 1 / (1 + math.exp(-logit))
                maximum_roundtrip_delta = max(maximum_roundtrip_delta, abs(restored - value))
                seeds[i].append(logit)
        bank['raw'][vid] = dict(probabilities=raw, phase_s=None)
        bank['constant_reference'][vid] = dict(probabilities=[.5] * len(raw), phase_s=None)
        for tau in [.5, 1., 2., 4.]:
            transformed = [contrast_scores(z, record['timestamps_s'], tau) for z in seeds]
            bank['contrast' + str(tau)][vid] = dict(probabilities=[sum(values) / 3 for values in zip(*transformed)], phase_s=None)
    if maximum_roundtrip_delta > 1.00000001e-7:
        raise ValueError('Declared probability/logit clipping roundtrip exceeded')
    definitions = {name: dict(operator='raw' if name == 'raw' else 'causal_positive_logit_ema_contrast' if name.startswith('contrast') else 'constant_diagnostic', tau_s=float(name.removeprefix('contrast')) if name.startswith('contrast') else None, eligible_primary=name != 'constant_reference', eligible_secondary=name != 'constant_reference', mature_observations=None, seed_order=[42, 123, 2026], probability_inverse_clip=1e-7, first_contrast_score=0., startup_blind_window=False, B0_inputs_or_gate=False) for name in bank}
    return bank, definitions, dict(max_probability_roundtrip_delta=maximum_roundtrip_delta, declared_clip_bound=1e-7, new_fits=0, no_future_or_GT_inputs=True)
