"""Unit/import/4 real TRAIN-cache forward-backward gates before v101 fitting."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys


def run(args):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    if args.out.exists():raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    units=subprocess.run([sys.executable,'-m','unittest','tests.test_masked_generic_event','tests.test_window_event_loss','tests.test_scene_visual_model','-v'],capture_output=True,text=True);(args.out/'unit_tests.log').write_text(units.stdout+units.stderr)
    if units.returncode:raise RuntimeError('Masked study unit gates failed')
    probe=subprocess.run([sys.executable,'-I','-c',"import sys;sys.path.insert(0,sys.argv[1]);import scripts.maintenance.train_masked_motion_heads;import src.masked_generic_event;import src.research_state_codec;assert 'torch' not in sys.modules;print('ISOLATED_MASKED_IMPORT_PASS')",str(Path.cwd())],capture_output=True,text=True);(args.out/'isolated_import.log').write_text(probe.stdout+probe.stderr)
    if probe.returncode:raise RuntimeError('Masked bundle import failed')
    import torch
    import numpy as np
    if torch.__version__!='2.11.0+cpu' or np.__version__!='2.1.3':raise RuntimeError('Registered CPU runtime changed; investigate instead of silent backend variation')
    from scripts.maintenance.train_masked_motion_heads import load_data
    from src.masked_generic_event import make_head,confidence_losses
    from src.window_event_loss import joint_window_nll
    from src.research_state_codec import encode,decode
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);d=load_data(args,smoke=True);rows=[]
    for mask in ['appearance','combined','none']:
        torch.manual_seed(42);m=make_head(mask);o=torch.optim.AdamW(m.parameters(),lr=.001);x,labels,pairs,window,bg,lengths=d['batch'](d['train'])
        for _ in range(2):
            o.zero_grad();z=m(x);p,b=confidence_losses(z,labels,bg);loss=joint_window_nll(z,pairs,window,labels>=0,'balanced')+.5*p+.5*b;loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True);o.step()
            if not torch.isfinite(loss):raise ValueError('Real TRAIN cache objective nonfinite')
        state=decode(encode(m.state_dict()))
        if any(not torch.equal(v,state[k]) for k,v in m.state_dict().items()):raise ValueError('Real cache state roundtrip failed')
        rows.append(dict(mask=mask,parameter_count=sum(p.numel() for p in m.parameters()),loss=float(loss.detach()),sparse_bg_points=int(bg.sum()),videos=len(d['train']),optimizer_steps=2))
    result=dict(status='MASKED_MOTION_UNITS_IMPORT_REAL_TRAIN_CACHE_PASS',platform='Kaggle CPU',runtime=dict(torch=torch.__version__,numpy=np.__version__,python=sys.version),comparisons=rows,videos=[r['video_id'] for r in d['records']],protected_feature_reads=0,new_experiment_fits=0,scope='Engineering only; 3 reviewed BG-positive TRAIN clips plus1 author-normal TRAIN clip. No accuracy/quality claim, no validation/test reads.')
    (args.out/'preflight_complete.json').write_text(json.dumps(result,indent=2));print('MASKED_PREFLIGHT_PASS',json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['features','manifest','index','input-hashes','background','out']:p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
