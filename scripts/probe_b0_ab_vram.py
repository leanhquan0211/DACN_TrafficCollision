"""Measure one synthetic YOLO forward/backward, with no optimizer or data loading."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.evaluate_development_batch import read
from scripts.run_collision_mvp import write_json
from src.data_preparation import sha256_file
from src.storage_paths import artifact_path, output_path


def probe(net, batch_size, image_size):
    import torch
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    img = torch.zeros(batch_size,3,image_size,image_size,device='cuda')
    batch = dict(img=img, cls=torch.zeros(batch_size,1,device='cuda'),
                 bboxes=torch.tensor([[.5,.5,.2,.2]],device='cuda').repeat(batch_size,1),
                 batch_idx=torch.arange(batch_size,device='cuda'))
    losses,_ = net(batch)
    loss = losses.sum()
    if not torch.isfinite(loss):
        raise ValueError('Loss tổng hợp không hữu hạn.')
    loss.backward()
    torch.cuda.synchronize()
    return dict(batch=batch_size,status='synthetic_backward_ok',
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',required=True)
    args = parser.parse_args()
    target = output_path(ROOT,'data_audit',args.version)
    if not target.is_dir() or (target/'vram_probe.json').exists():
        raise ValueError('Cần thư mục audit mới, không ghi đè phép đo đã có.')
    os.environ['YOLO_CONFIG_DIR'] = str(ROOT/'.tmp/ultralytics')
    os.environ['YOLO_OFFLINE'] = 'true'
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    config = read(ROOT/'configs/b0_hardneg_ab_v1.json')
    op = read(ROOT/config['operating_point'])
    checkpoint = artifact_path(ROOT,op['checkpoint'])
    if sha256_file(checkpoint)!=op['checkpoint_sha256']:
        raise ValueError('Checkpoint B0 sai SHA.')
    if not torch.cuda.is_available() or ultralytics.__version__!=op['ultralytics_version']:
        raise RuntimeError('Thiếu CUDA hoặc Ultralytics sai phiên bản khóa.')
    results = []
    for size in (config['batch'],config['fallback_batch']):
        wrapper = YOLO(str(checkpoint))
        net = wrapper.model.cuda().float().train()
        net.requires_grad_(True)
        net.args = get_cfg()
        try:
            results.append(probe(net,size,config['imgsz']))
        except torch.cuda.OutOfMemoryError:
            results.append(dict(batch=size,status='cuda_oom'))
        if results[-1]['status']=='synthetic_backward_ok':
            break
        del net,wrapper
    write_json(target/'vram_probe.json',dict(
        device=torch.cuda.get_device_name(),torch=torch.__version__,ultralytics=ultralytics.__version__,
        checkpoint_sha256=sha256_file(checkpoint),imgsz=config['imgsz'],amp=False,probes=results,
        scope='Synthetic batch only. No optimizer, parameter step, samples or new checkpoint.',
        limitation='Peak excludes optimizer state, dataloader, validation and full training process.'))


if __name__=='__main__':
    main()
