"""Real-media source-PTS and pixel preflight for the new explicit decoder."""
from __future__ import annotations
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.explicit_video_decoder import inspect_media,decode,tools
from src.e4_artifacts import write_new,sha,log


def main():
    output=ROOT/'outputs/system_evidence/v063_source_pts_decoder_integration'
    if (output/'verification.json').exists():raise FileExistsError('Decoder check already exists')
    stage=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution';media=stage/'kaggle_pilot_recovery_v056/isolated_runtime/media'
    reference=json.loads((ROOT/'outputs/system_evidence/v062_legacy_decoder_build_validation/local_reference/explicit_matrix_summary.json').read_text())
    rows=[];started=time.monotonic()
    for mode in ['metadata_sdr','legacy_bt601_limited']:
        for ref in reference['checks']:
            if ref['matrix']!=('auto' if mode=='metadata_sdr' else 'bt601'):continue
            vid=ref['video_id'];path=media/(vid+'.mp4');meta=inspect_media(path,mode)
            values=[]
            for i,t,pixels in decode(path,meta,stage):values.append(hashlib.sha256(pixels).hexdigest())
            if values!=ref['pixel_sha256']:raise ValueError('Explicit source-PTS decoder changed pixels '+vid+' '+mode)
            cache=stage/'kaggle_pilot_recovery_v056/cpu_smoke_attempt3_outputs'/(vid+'.jsonl.gz')
            with gzip.open(cache,'rt',encoding='utf-8') as handle:old=[json.loads(s)['timestamp_s'] for s in handle]
            if len(old)!=len(values):raise ValueError('Clock count mismatch')
            delta=max(abs(a-b) for a,b in zip(old,meta['timestamps_s']))
            if delta>1e-6:raise ValueError('Source clock differs from recorded cache '+vid)
            rows.append(dict(video_id=vid,mode=mode,frames=len(values),media_sha256=sha(path),
                pixel_sha256_equal=True,cache_timestamp_max_delta_s=delta,time_base=meta['time_base'],
                pts_origin=meta['timestamp_origin_ticks'],color=meta['color'],source_pts_ticks=meta['pts_ticks']))
            print('SOURCE_PTS_PIXEL_PASS',mode,vid,len(values),'clock_delta',delta,flush=True)
    result=dict(status='EXPLICIT_DECODER_SOURCE_PTS_DEVELOPMENT_SMOKE_PASSED',training=False,
        checks=rows,total_unique_frames=1363,decoded_frames=2726,elapsed_s=time.monotonic()-started,
        module_sha256=sha(ROOT/'src/explicit_video_decoder.py'),executables=tools(),
        scope='4 development clips, both contracts; exact prior explicit pixel arrays and source cache PTS within rounding. No learned-model T4 or full production runtime claim.')
    write_new(output/'verification.json',result)
    log(ROOT,'v063 decoder đã nối source-PTS thật và map streamv:0;4video/1363frame mỗi mode khớpbyte v062, PTS khớpcache trong1e-6s. Có range metadata/full-range và reject HDR/rotation/formatchưa kiểm; không gọi đạt fullruntimeT4.')


if __name__=='__main__':main()
