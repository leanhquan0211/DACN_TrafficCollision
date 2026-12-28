"""Prospective pointwise score alternatives; no fitted parameters or source switches."""
from __future__ import annotations
import math


def fusion_bank(spatial, context, records):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    names = ['context_primary', 'context_secondary']
    if set(context) != set(names):
        raise ValueError('Exactly the two frozen v101 VAL-selected context streams required')
    if set(spatial) != set(records) or any(set(context[n]) != set(records) for n in names):
        raise ValueError('Score source populations differ')
    bank = {n: {} for n in ['spatial', *names, 'constant_reference']}
    for n in names:
        for operator in ['mean25', 'mean50', 'mean75', 'minimum']:
            bank['spatial_' + operator + '_' + n] = {}
    for vid, record in records.items():
        length = len(record['timestamps_s'])
        streams = {'spatial': spatial[vid]['probabilities'], **{n: context[n][vid]['probabilities'] for n in names}}
        for name, values in streams.items():
            if len(values) != length or any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
                raise ValueError('Nonfinite/out-of-range/misaligned canonical score stream')
            bank[name][vid] = dict(probabilities=list(values), phase_s=None)
        bank['constant_reference'][vid] = dict(probabilities=[.5] * length, phase_s=None)
        for name in names:
            for percent in [25, 50, 75]:
                alpha = percent / 100
                bank[f'spatial_mean{percent}_' + name][vid] = dict(probabilities=[alpha * a + (1 - alpha) * b for a, b in zip(streams['spatial'], streams[name])], phase_s=None)
            bank['spatial_minimum_' + name][vid] = dict(probabilities=[min(a, b) for a, b in zip(streams['spatial'], streams[name])], phase_s=None)
    definitions = {name: dict(operator='raw', mature_observations=None, eligible_primary=name != 'constant_reference', eligible_secondary=name != 'constant_reference', scope='Fixed prospective pointwise visual fusion' if name != 'constant_reference' else 'Untrained diagnostic excluded from P/S', B0_inputs_or_gate=False) for name in bank}
    if len(bank) != 12 or sum(v['eligible_primary'] for v in definitions.values()) != 11:
        raise ValueError('Prospective candidate population changed')
    return bank, definitions
