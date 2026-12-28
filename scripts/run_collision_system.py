"""Phase 6: Unified Runnable Collision Detection System CLI (MP4 & Camera Stream)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.collision_system import CausalCollisionStreamProcessor, run_video_or_stream
from src.storage_paths import output_path


def main() -> None:
    parser = argparse.ArgumentParser(description='Run causal traffic collision detection system.')
    parser.add_argument('--config', default='configs/final_fusion_system_v1.json', help='System config JSON path')
    parser.add_argument('--source', required=True, help='MP4 path or camera stream index (e.g. 0)')
    parser.add_argument('--stream-id', default='demo_stream', help='Unique stream identifier')
    parser.add_argument('--mode', choices=['b0', 'b1', 'b2', 't0', 'b3', 'fusion'], default=None, help='Override mode')
    parser.add_argument('--max-frames', type=int, default=None, help='Optional frame cap')
    parser.add_argument('--out-dir', default=None, help='Output directory for events & evidence')
    args = parser.parse_args()

    cfg = json.loads((ROOT / args.config).read_text(encoding='utf-8'))
    if args.mode:
        cfg['mode'] = args.mode
    out_dir = Path(args.out_dir) if args.out_dir else (output_path(ROOT, 'system_evidence', 'v032_final_fusion_demo'))
    src: str | int = int(args.source) if args.source.isdigit() else args.source

    proc = CausalCollisionStreamProcessor(cfg, ROOT)
    res = run_video_or_stream(src, args.stream_id, proc, out_dir, max_frames=args.max_frames, save_evidence=True)
    print(json.dumps({
        'stream_id': res['stream_id'],
        'mode': cfg['mode'],
        'frames_processed': res['frames_processed'],
        'events_detected': len(res['events']),
        'suppressed_duplicates': res['suppressed_duplicates'],
        'events': res['events'],
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
