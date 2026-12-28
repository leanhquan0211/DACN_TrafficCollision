"""Package all required files for Kaggle GPU execution into a single ZIP bundle."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FROZEN_YOLOV8N_SHA256 = 'f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36'


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    out_dir = ROOT / 'outputs/data_audits/v015_kaggle_manifests'
    bundle_zip = out_dir / 'dacn_kaggle_bundle_v1.zip'

    weights = ROOT / 'yolov8n.pt'
    if not weights.is_file() or _sha256(weights) != FROZEN_YOLOV8N_SHA256:
        raise RuntimeError('yolov8n.pt missing or SHA mismatch')

    files = [
        ('kaggle/b2_temporal_batch_extraction.ipynb', 'b2_temporal_batch_extraction.ipynb'),
        ('scripts/kaggle_extract_b2_batch.py', 'scripts/kaggle_extract_b2_batch.py'),
        ('src/motion_features.py', 'src/motion_features.py'),
        ('src/pseudo_label_pairs.py', 'src/pseudo_label_pairs.py'),
        ('src/data_preparation.py', 'src/data_preparation.py'),
        ('configs/b2_motion_v2.json', 'configs/b2_motion_v2.json'),
        ('yolov8n.pt', 'yolov8n.pt'),
        ('outputs/data_audits/v015_kaggle_manifests/preflight_manifest.json', 'preflight_manifest.json'),
        ('outputs/data_audits/v015_kaggle_manifests/positive_batch_001_manifest.json', 'positive_batch_001_manifest.json'),
        ('outputs/data_audits/v015_kaggle_manifests/negative_batch_001_manifest.json', 'negative_batch_001_manifest.json'),
        ('docs/KAGGLE_PAIR_BATCH_GUIDE.md', 'KAGGLE_PAIR_BATCH_GUIDE.md'),
    ]

    with zipfile.ZipFile(bundle_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for src_rel, arc_name in files:
            src_p = ROOT / src_rel
            if not src_p.is_file():
                raise FileNotFoundError(f'Missing bundle file: {src_p}')
            zf.write(src_p, arcname=arc_name)
        zf.writestr('requirements_kaggle.txt', 'ultralytics==8.4.178\nlap==0.5.13\n')

    info = {
        'bundle_zip': bundle_zip.relative_to(ROOT).as_posix(),
        'size_mb': round(bundle_zip.stat().st_size / (1024 * 1024), 2),
        'sha256': _sha256(bundle_zip),
        'members': [arc for _, arc in files] + ['requirements_kaggle.txt'],
    }
    (out_dir / 'bundle_manifest.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
