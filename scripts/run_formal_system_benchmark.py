"""Phase 7: Formal System Benchmark (B0, B1, B2, E3 T0-last, E3 B3-GRU, Final Fusion) + 1-vs-2 Stream Test."""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time

import cv2
import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.collision_system import CausalCollisionStreamProcessor, run_video_or_stream
from src.storage_paths import output_path


def _percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    return float(np.percentile(np.array(vals, dtype=np.float64), q))


def _gpu_mem_info() -> dict:
    if not torch.cuda.is_available():
        return {'cuda_available': False}
    free_b, total_b = torch.cuda.mem_get_info()
    return {
        'cuda_available': True,
        'gpu_name': torch.cuda.get_device_name(0),
        'torch_max_allocated_mb': round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2),
        'torch_max_reserved_mb': round(torch.cuda.max_memory_reserved() / (1024 ** 2), 2),
        'cuda_process_used_mb': round((total_b - free_b) / (1024 ** 2), 2),
        'cuda_total_mb': round(total_b / (1024 ** 2), 2),
    }


def _summarize_run(cfg_name: str, per_vid: list[dict], wall_s: float, cpu_pct: float, ram_mb: float, gpu_mem: dict) -> dict:
    all_t = [t for r in per_vid for t in r['timings_ms']]
    n_frames = len(all_t)
    tot_ms = [t['total'] + t.get('decode', 0.0) for t in all_t]
    model_ms = [t['app'] + t['det_track'] + t['clf'] for t in all_t]
    src_fps_mean = statistics.mean(r['source_fps'] for r in per_vid) if per_vid else 25.0
    e2e_fps = n_frames / wall_s if wall_s > 0 else 0.0
    return {
        'config': cfg_name,
        'frames_processed': n_frames,
        'wall_seconds': round(wall_s, 3),
        'mean_e2e_fps': round(e2e_fps, 2),
        'mean_model_only_fps': round(1000.0 / max(1e-6, statistics.mean(model_ms)), 2),
        'input_video_fps_mean': round(src_fps_mean, 2),
        'realtime_factor': round(e2e_fps / max(1e-6, src_fps_mean), 3),
        'latency_e2e_ms': {
            'mean': round(statistics.mean(tot_ms), 3),
            'p50': round(_percentile(tot_ms, 50), 3),
            'p95': round(_percentile(tot_ms, 95), 3),
        },
        'stage_mean_ms': {
            'decode': round(statistics.mean(t.get('decode', 0.0) for t in all_t), 3),
            'appearance_b0_b1': round(statistics.mean(t['app'] for t in all_t), 3),
            'vehicle_det_track': round(statistics.mean(t['det_track'] for t in all_t), 3),
            'motion_features': round(statistics.mean(t['motion'] for t in all_t), 3),
            'learned_classifier': round(statistics.mean(t['clf'] for t in all_t), 3),
            'fusion': round(statistics.mean(t['fusion'] for t in all_t), 3),
            'event_decision': round(statistics.mean(t['decision'] for t in all_t), 3),
        },
        'evidence_overhead_ms_total': round(sum(r['evidence_overhead_ms_total'] for r in per_vid), 2),
        'events_detected': sum(len(r['events']) for r in per_vid),
        'suppressed_duplicates': sum(r['suppressed_duplicates'] for r in per_vid),
        'cpu_percent': round(cpu_pct, 1),
        'ram_rss_mb': round(ram_mb, 1),
        'gpu_memory': gpu_mem,
    }


def main() -> None:
    os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'configs/ultralytics'))
    base_cfg = json.loads((ROOT / 'configs/final_fusion_system_v1.json').read_text(encoding='utf-8'))

    mp4s = [
        {'id': 'CADP_001407', 'path': 'data_samples/cadp/cadp_001407_clean_display20fps.mp4', 'max_frames': 135},
        {'id': 'MVI_20011', 'path': 'data_samples/ua_detrac/MVI_20011.mp4', 'max_frames': 150},
        {'id': 'D2AHpCitweI_0_00', 'path': 'data_raw/accident/public_selected/real_videos/D2AHpCitweI_0_00.mp4', 'max_frames': 120},
        {'id': '9fKAb-gGLRM_0_00', 'path': 'data_raw/accident/public_selected/real_videos/9fKAb-gGLRM_0_00.mp4', 'max_frames': 200},
        {'id': '20230818_acci-bg_115', 'path': 'data_raw/tad/public_selected/TAD-benchmark/train/normal/20230818_acci-bg_115.mp4', 'max_frames': 150},
    ]
    active_mp4s = [m for m in mp4s if (ROOT / m['path']).is_file()]

    configs = [
        ('B0', {**base_cfg, 'mode': 'b0'}),
        ('B1', {**base_cfg, 'mode': 'b1'}),
        ('B2', {**base_cfg, 'mode': 'b2'}),
        ('T0_last_E3', {
            **base_cfg, 'mode': 't0', 'verifier_mode': 't0_last',
            'verifier_checkpoint': 'outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/t0_last_best.pt',
            'verifier_scaler': 'outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/t0_last_scaler.json',
        }),
        ('B3_GRU_E3', {**base_cfg, 'mode': 'b3'}),
        ('Final_Fusion_F0_B3_GRU_E3', {**base_cfg, 'mode': 'fusion', 'fusion_mode': 'F0_AND'}),
    ]

    proc = psutil.Process(os.getpid())
    out_tmp = ROOT / '.tmp/formal_bench_evidence'
    out_tmp.mkdir(parents=True, exist_ok=True)
    results = []

    for cname, cfg in configs:
        sys_proc = CausalCollisionStreamProcessor(cfg, ROOT)
        # Warm-up 5 frames on first video
        cap = cv2.VideoCapture(str(ROOT / active_mp4s[0]['path']))
        for wi in range(5):
            ok, fr = cap.read()
            if ok:
                sys_proc.step_frame('warmup', wi, wi * 0.04, fr)
        cap.release()
        sys_proc.reset()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        proc.cpu_percent(interval=None)
        t_start = time.perf_counter()
        per_vid = [
            run_video_or_stream(str(ROOT / m['path']), f'{cname}_{m["id"]}', sys_proc, out_tmp, max_frames=m['max_frames'], save_evidence=True)
            for m in active_mp4s
        ]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t_start
        cpu_pct = proc.cpu_percent(interval=None)
        ram_mb = proc.memory_info().rss / (1024 ** 2)
        results.append(_summarize_run(cname, per_vid, wall_s, cpu_pct, ram_mb, _gpu_mem_info()))

    # Single-stream vs 2-stream simulated concurrent interleaved replay on Final Fusion
    # Tests stream isolation, latency accumulation, and alert consistency vs single-stream
    multi_stream = {}
    fus_proc_1 = CausalCollisionStreamProcessor(base_cfg, ROOT)
    fus_proc_2 = CausalCollisionStreamProcessor(base_cfg, ROOT)
    s1_mp4 = ROOT / active_mp4s[0]['path']
    s2_mp4 = ROOT / active_mp4s[1]['path']
    cap1 = cv2.VideoCapture(str(s1_mp4))
    cap2 = cv2.VideoCapture(str(s2_mp4))
    lat_12 = []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    tm0 = time.perf_counter()
    f_idx = 0
    ev1, ev2 = [], []
    while f_idx < 100:
        ok1, fr1 = cap1.read()
        ok2, fr2 = cap2.read()
        if not ok1 or not ok2:
            break
        t_s = f_idx / 20.0
        ts0 = time.perf_counter()
        r1 = fus_proc_1.step_frame('stream_1', f_idx, t_s, fr1)
        r2 = fus_proc_2.step_frame('stream_2', f_idx, t_s, fr2)
        lat_12.append((time.perf_counter() - ts0) * 1000.0)
        ev1.extend(r1['new_incidents'])
        ev2.extend(r2['new_incidents'])
        f_idx += 1
    cap1.release()
    cap2.release()
    wall_2s = time.perf_counter() - tm0
    multi_stream = {
        'scope': 'Simulated 2-stream interleaved replay on local GPU (file replay, not live RTSP)',
        'frames_per_stream': f_idx,
        'total_frames_both_streams': f_idx * 2,
        'aggregate_fps': round((f_idx * 2) / max(1e-6, wall_2s), 2),
        'per_stream_fps': round(f_idx / max(1e-6, wall_2s), 2),
        'mean_pair_step_latency_ms': round(statistics.mean(lat_12), 2) if lat_12 else 0.0,
        'p95_pair_step_latency_ms': round(_percentile(lat_12, 95), 2),
        'stream_1_incidents': len(ev1),
        'stream_2_incidents': len(ev2),
        'gpu_memory_2streams': _gpu_mem_info(),
    }

    env = {
        'os': platform.platform(),
        'cpu_count_logical': os.cpu_count(),
        'ram_total_gb': round(psutil.virtual_memory().total / (1024 ** 3), 2),
        'python': platform.python_version(),
        'torch': torch.__version__,
        'cuda_version': torch.version.cuda,
        'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        'cv2': cv2.__version__,
        'b0_imgsz': base_cfg['b0_imgsz'],
        'b2_imgsz': 640,
        'precision_mode': 'fp32',
    }

    out_dir = output_path(ROOT, 'shared_evaluation', 'v026_formal_system_benchmark')
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {'environment': env, 'single_stream_configs': results, 'multi_stream_2x': multi_stream}
    (out_dir / 'formal_system_benchmark.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({
        'environment': env,
        'configs': [
            {
                'config': r['config'], 'e2e_fps': r['mean_e2e_fps'], 'model_fps': r['mean_model_only_fps'],
                'p50_ms': r['latency_e2e_ms']['p50'], 'p95_ms': r['latency_e2e_ms']['p95'],
                'ram_mb': r['ram_rss_mb'], 'gpu_alloc_mb': r['gpu_memory'].get('torch_max_allocated_mb'),
                'gpu_proc_mb': r['gpu_memory'].get('cuda_process_used_mb'),
            }
            for r in results
        ],
        'multi_stream_2x': multi_stream,
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
