"""CPU inference backfill from manifest tail, safely ahead of active front shards.

Never changes the live extractors' code, frozen feature contract or frame order.
Stops before their frontier and supports a scratch stop flag between videos.
"""
from __future__ import annotations
import datetime
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import write_new,sha
from src.scene_visual_features import FrozenSceneEncoder
from scripts.maintenance.extract_scene_visual_features import extract


def main():
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import psutil
    output=ROOT/'outputs/system_evidence/v065_scene_visual_development_features'
    stage=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/scene_visual_v065'
    rows=json.loads((output/'development_manifest.json').read_text(encoding='utf-8'))['records'];positions={r['video_id']:i for i,r in enumerate(rows)}
    encoder=FrozenSceneEncoder(stage.parent/'kaggle_pilot_recovery_v056/isolated_runtime/code/yolov8n.pt',threads=4)
    identity=dict(pid=os.getpid(),create_time=psutil.Process().create_time(),source_sha256=sha(Path(__file__)))
    write_new(stage/'backfill_identity.json',identity);done=[];started=time.monotonic()
    for item in reversed(rows):
        if (stage/'backfill_stop_requested').exists():break
        target=output/'features'/(item['video_id']+'.jsonl.gz')
        if target.exists():continue
        states=[json.loads((stage/f'development_shard{i}_state.json').read_text()) for i in [0,1]]
        if any(not psutil.pid_exists(r['pid']) for r in states):break
        frontier=max(positions[r['last']['video_id']] for r in states)
        if positions[item['video_id']]<=frontier+50:break
        result=extract(item,encoder,target,size=640);done.append(result)
        state=dict(at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=7))).isoformat(timespec='seconds'),**identity,
            new_completed=len(done),last=result,elapsed_s=time.monotonic()-started,training=False,device='cpu',frontier_margin_minimum=50)
        temp=stage/'backfill_state.tmp';temp.write_text(json.dumps(state,indent=2),encoding='utf-8');os.replace(temp,stage/'backfill_state.json')
        print('BACKFILLED',item['video_id'],result['frames'],'frames',flush=True)
    write_new(output/'full_backfill_summary.json',dict(status='SAFE_TAIL_BACKFILL_STOPPED_OR_COMPLETE',training=False,new_videos=len(done),new_frames=sum(r['frames'] for r in done),elapsed_s=time.monotonic()-started,source_identity=identity,records=done))


if __name__=='__main__':main()
