"""E4a data-only training: frozen E3 architecture/recipe, 3 seeds, epoch logging."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import copy

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import reserve,write_new,sha,log
from scripts.train_and_eval_temporal import train_and_eval,DEFAULT_SEEDS,_aggregate_seed_runs
from src.temporal_diagnostics import compute_event_weights
from src.e4_active_scope import TEMPORAL_RELEASE,CONTROL_VERSION,E4A_VERSION


def train_family(records,data,version,family,record_filter):
    from src.training_platform_guard import require_kaggle_training
    require_kaggle_training()
    import torch
    t0=reserve(ROOT,'baseline',version,baseline='T0',source=family+'; same E3 implementation/architectures/three seeds; '+record_filter)
    b3=reserve(ROOT,'baseline',version,baseline='B3',source=family+'; same E3 implementation/architectures/three seeds; '+record_filter)
    recipe=dict(epochs=40,early_stopping_start=21,patience=10,lr=.001,batch_size=32,event_balanced=True)
    for out in [t0,b3]:write_new(out/'config.json',dict(recipe=recipe,seeds=DEFAULT_SEEDS,data_sha256=sha(data),record_filter=record_filter,
        records=len(records),family=family,source='E3 run_e3_retraining.py',architecture_changed=False))
    all_results={}
    for mode in ['t0_last','t0_agg','b3_gru','b3_gru_time_aware']:
        out=t0 if mode.startswith('t0') else b3;runs=[]
        for seed in DEFAULT_SEEDS:
            def callback(info):
                line=dict(family=family,mode=mode,seed=seed,**info)
                with (out/'epochs.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(line)+'\n')
                print(f'{family}/{mode} seed={seed} epoch={info["epoch"]:02d} val_bce={info["val_bce"]:.6f} best={info["best_epoch"]} stale={info["stale"]}',flush=True)
            result=train_and_eval(records,mode,seed=seed,**recipe,epoch_callback=callback)
            torch.save(result['_state_dict'],out/f'{mode}_seed{seed}.pt')
            write_new(out/f'{mode}_seed{seed}_scaler.json',result['_scaler_state']);runs.append(result)
        best=max(runs,key=lambda r:(r['val_pr_auc'],-r['best_val_bce']))
        torch.save(best['_state_dict'],out/f'{mode}_best.pt');write_new(out/f'{mode}_scaler.json',best['_scaler_state'])
        aggregate=_aggregate_seed_runs(runs);aggregate['selected_seed']=best['seed'];aggregate['checkpoint_sha256']=sha(out/f'{mode}_best.pt')
        write_new(out/f'{mode}_training_summary.json',aggregate);all_results[mode]=aggregate
    write_new(t0/'experiment.json',{k:v for k,v in all_results.items() if k.startswith('t0')})
    write_new(b3/'experiment.json',{k:v for k,v in all_results.items() if not k.startswith('t0')})
    log(ROOT,f'{family} hoàn tất 4 mô hình × 3 seeds; E3 architecture/recipe, stopping epoch 21/patience 10; checkpoints T0/B3 {version}. Seed chọn bằng validation PR-AUC/BCE; không dùng test.')


def main():
    import torch
    torch.set_num_threads(1)
    data=TEMPORAL_RELEASE/'temporal_data.json'
    records=json.loads(data.read_text(encoding='utf-8'))['records']
    # This new reference separates source/split repair from adding training data.
    # It is explicitly not the historical frozen E3 checkpoint.
    control=copy.deepcopy([r for r in records if r['split']=='val' or r.get('e4_reused_curated_record')])
    for row,weight in zip(control,compute_event_weights(control)):row['event_balance_weight']=weight
    train_family(control,data,CONTROL_VERSION,'E3Control','camera-safe common validation; curated historical training records only, all UA development excluded')
    train_family(records,data,E4A_VERSION,'E4a','camera-safe curated and added E4 train/validation records, all UA development excluded')


if __name__=='__main__':main()
