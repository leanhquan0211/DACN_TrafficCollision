"""Repair the missing input of FAILED v038 pilot v1; refuses active/completed runs."""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.kaggle_manager import _run_kaggle
from scripts.kaggle_extract_b2_batch import _sha256
from src.storage_paths import output_path


def main():
    kernel='laqun0211/dacn-e4a-pilot-v038';dataset=kernel+'-input'
    stage=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/v038_e4a_extraction_pilot'
    out=output_path(ROOT,'system_evidence','v038_e4a_extraction_pilot')
    state=_run_kaggle(['kernels','status',kernel]);print(state.stdout,flush=True)
    if 'kernelworkerstatus.error' not in state.stdout.lower():
        print('NO_ACTION: only a confirmed ERROR may be repaired',flush=True);return
    first=json.loads((out/'submission_receipt.json').read_text())
    if 'not valid dataset sources' not in first['stdout'].lower():raise RuntimeError('Not the known input-attachment failure')
    if (out/'submission_repair_receipt.json').exists() or (stage/'repair_intent.json').exists():
        raise FileExistsError('Repair already attempted; inspect status/output')
    if _run_kaggle(['datasets','status',dataset]).stdout.strip().lower()!='ready':raise RuntimeError('Input dataset not ready')
    for p,digest in json.loads((out/'bundle_hashes.json').read_text()).items():
        if _sha256(stage/'code'/p)!=digest:raise RuntimeError('Tested bundle changed')
    with (stage/'repair_intent.json').open('x',encoding='utf-8') as f:
        json.dump(dict(failed_status=state.stdout,reason='attach now-ready input after asynchronous creation'),f,indent=2)
    result=_run_kaggle(['kernels','push','-p',str(stage/'kernel'),'--accelerator','NvidiaTeslaT4','-t','1800'],check=False)
    with (out/'submission_repair_receipt.json').open('x',encoding='utf-8') as f:
        json.dump(dict(kernel=kernel,dataset=dataset,previous_status=state.stdout,
            returncode=result.returncode,stdout=result.stdout,stderr=result.stderr),f,indent=2)
    print(result.stdout,result.stderr,flush=True)
    if result.returncode or 'not valid dataset sources' in result.stdout.lower():raise RuntimeError('Repair push failed/uncertain; no automatic retry')


if __name__=='__main__':main()
