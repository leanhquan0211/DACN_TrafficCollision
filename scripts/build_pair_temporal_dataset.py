"""Build reproducible Pair & Temporal Dataset release for T0 (MLP) and B3 (GRU)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pair_temporal_dataset import build_dataset_release, save_dataset_release
from src.storage_paths import output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', default='v012_pair_temporal_dataset', help='Canonical data_audit version (vNNN_short_description)')
    parser.add_argument('--window-frames', type=int, default=8)
    parser.add_argument('--max-neg-per-video', type=int, default=12)
    parser.add_argument('--include-pseudo-labels', action='store_true', help='Include 4-gate high-precision pseudo-labels for unreviewed positives')
    parser.add_argument('--balance-events', action='store_true', help='Apply event-balanced window capping and min_obs filtering')
    parser.add_argument('--overwrite', action='store_true', help='Allow updating an existing version directory')
    args = parser.parse_args()

    release_dir = output_path(ROOT, 'data_audit', args.version)
    if release_dir.exists() and not args.overwrite:
        raise FileExistsError(f'Release directory already exists: {release_dir}. Pass --overwrite or a new --version.')

    bundle = build_dataset_release(
        ROOT,
        window_frames=args.window_frames,
        max_neg_per_video=args.max_neg_per_video,
        include_pseudo_labels=args.include_pseudo_labels,
        balance_events=args.balance_events,
    )
    manifest = save_dataset_release(ROOT, release_dir, bundle)
    print(json.dumps({
        'release_dir': release_dir.relative_to(ROOT).as_posix(),
        'counts': manifest['counts'],
        'can_train_pilot': manifest['can_train_pilot'],
        'readiness_blockers': manifest['readiness_blockers'],
        'pending_failure_reasons': manifest['pending_failure_reasons'],
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
