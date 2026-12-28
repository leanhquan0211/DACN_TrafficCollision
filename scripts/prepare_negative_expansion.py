"""Phase 4: Audit local negative pool, separate eval negatives, and report provenance."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    v011 = json.loads((ROOT / 'outputs/shared_evaluations/v011_development_batch/development_report.json').read_text(encoding='utf-8'))
    v011_negs = [v for v in v011['videos'] if v['label'] == 'negative']
    v011_ids = {v['id'] for v in v011_negs}

    extra_train_normal = sorted(
        p for p in (ROOT / 'data_raw/tad/public_selected/TAD-benchmark/train/normal').glob('*.mp4')
        if p.stem not in v011_ids
    )
    reserved_test_normal = sorted((ROOT / 'data_raw/tad/public_selected/TAD-benchmark/test/normal').glob('*.mp4'))

    report = {
        'v011_cached_negatives': {
            'total': len(v011_negs),
            'ua_detrac_full_clip_verified': sum(1 for v in v011_negs if v['dataset'] == 'UA-DETRAC'),
            'tad_train_normal_cached': sum(1 for v in v011_negs if v['dataset'] == 'TAD'),
            'total_duration_s': round(sum(float(v.get('duration_seconds') or 0.0) for v in v011_negs), 2),
        },
        'extra_local_tad_train_normal_uncached': {
            'count': len(extra_train_normal),
            'total_mb': round(sum(p.stat().st_size for p in extra_train_normal) / (1024 * 1024), 2),
            'files': [p.name for p in extra_train_normal],
            'note': 'Not included in dacn_kaggle_bundle_v1.zip or picekl/accident; extract locally or upload separately if needed.',
        },
        'reserved_eval_negatives': {
            'count': len(reserved_test_normal),
            'files': [p.name for p in reserved_test_normal],
            'policy': 'Reserved strictly for event-level FP/hour evaluation; excluded from training.',
        },
        'isolated_cohort_v009': 'Excluded and untouched.',
    }
    out = ROOT / 'outputs/data_audits/v015_kaggle_manifests/negative_expansion_plan.json'
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
