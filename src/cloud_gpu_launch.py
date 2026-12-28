"""Explicit contract for legacy launcher physical-device isolation."""
from __future__ import annotations


def run_cuda_workers(commands,out):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    # The existing launcher sets CUDA_VISIBLE_DEVICES=str(worker_index).
    # Thus the isolated physical device is ALWAYS logical cuda:0 in the child.
    for command in commands:
        if '--device' not in command or command[command.index('--device')+1]!='cuda:0':raise ValueError('Isolated CUDA workers must receive logical cuda:0; launcher owns physical CUDA_VISIBLE_DEVICES mapping')
    from scripts.maintenance.kaggle_multimodal_pipeline import spawn_and_wait
    return spawn_and_wait(commands,out)
