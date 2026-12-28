"""Actual VAL pixels/FP32 inputs/P3 maps/F16 derivatives/scores on the same T4 backend."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path


def diagnose(args, model_root, checkpoints, work):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import torch
    import numpy as np
    from src.cloud_media_sources import MediaResolver, get_asset
    from src.scene_visual_features import selected_frames
    from src.spatial_scene_probe import FrozenP3
    from src.local_spatial_training import read_pack, pair_map, normalize_map
    from src.linear_spatial_probe import make_head
    from src.research_state_codec import decode
    from src.feature_clock_policy import frozen_feature_time
    import scripts.maintenance.kaggle_multimodal_pipeline as p
    spec = json.loads(Path('feature_clock_diagnostic_manifest.json').read_text())
    cases = spec['cases']
    if len(cases) != 4:
        raise ValueError('Exactly four predeclared VAL cases required')
    lookup = {i['video_id']: i for i in json.loads(args.development.read_text())['records']}
    meta = json.loads((model_root / 'point_cache_provenance.json').read_text())
    source_specs = json.loads(args.sources.read_text())['full_sources']
    packs = {}
    for source in source_specs:
        owner, slug = source['kernel'].split('/')
        directory = args.input / 'notebooks' / owner / slug / 'results/framepack'
        if not directory.is_dir():
            directory = args.input / slug / 'results/framepack'
        if p.sha(directory / 'summary.json') != source['summary_sha256']:
            raise ValueError('Framepack source changed')
        for row in json.loads((directory / 'summary.json').read_text())['records']:
            if row['video_id'] in {c['video_id'] for c in cases}:
                packs[row['video_id']] = (directory / row['framepack_relative_path'], row['framepack_sha256'])
    weight = get_asset('yolov8n.pt', 'f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36', args.input, work)
    encoder = FrozenP3(weight, 'cuda:0')
    resolver = MediaResolver(args.input, work / 'diagnostic_media')
    models = {}
    for c in checkpoints:
        model = make_head('local').cuda().eval()
        model.load_state_dict(decode(c['state']))
        models[c['seed']] = (model, torch.tensor(c['mean_fp32'], device='cuda:0'), torch.tensor(c['scale_fp32'], device='cuda:0'))
    result = []
    reproduced = 0
    for case in cases:
        vid = case['video_id']; item = lookup[vid]
        if item['role'] != 'validation':
            raise ValueError('Diagnostic may only use VAL, never held sources')
        row = next(r for r in meta['rows'] if r['id'] == case['example_id'])
        header, png_frames = read_pack(*packs[vid])
        if header['media_sha256'] != item['declared_media_sha256']:
            raise ValueError('PNG source media changed')
        wanted = {row['native_frame_index'], row['previous_native_frame_index']}
        canonical = p.lines(args.source / 'development/features' / (vid + '.jsonl.gz'))[0]
        frames = {}; native_times = {}; pixel = hashlib.sha256(); observed = []
        for frame, t, raw, metadata in selected_frames(resolver.get(item), size=960):
            observed.append(frame); pixel.update(raw)
            if frame in wanted:
                frames[frame] = raw; native_times[frame] = t
        if observed != canonical['frame_indices'] or pixel.hexdigest() != canonical['resized_bgr_concat_sha256'] or set(frames) != wanted:
            raise ValueError('Actual diagnostic full-prefix pixels/native indices changed')
        for frame in wanted:
            if frames[frame] != png_frames[frame]:
                raise ValueError('Actual MP4 pixels differ from lossless PNG framepack')
        current = row['native_frame_index']; previous = row['previous_native_frame_index']
        def rgb(raw):
            return torch.from_numpy(np.frombuffer(raw, np.uint8).reshape(960, 960, 3).copy()).permute(2, 0, 1).flip(0).float().div(255.)[None]
        input_equal = all(torch.equal(rgb(frames[f]), rgb(png_frames[f])) for f in wanted)
        a = encoder(png_frames[current], 960); b = encoder(png_frames[previous], 960)
        with torch.inference_mode():
            stream_a = encoder(frames[current], 960); stream_b = encoder(frames[previous], 960)
        cached = pair_map(a, b, row['timestamp_s'], row['previous_timestamp_s'])
        native = pair_map(stream_a, stream_b, native_times[current], native_times[previous])
        fixed = pair_map(stream_a, stream_b, frozen_feature_time(native_times[current]), frozen_feature_time(native_times[previous]))
        comparisons = []
        for seed, (model, mean, scale) in models.items():
            with torch.inference_mode():
                def probability(value):
                    return float(torch.sigmoid(model(normalize_map(value, mean, scale)[None]).amax()))
                cache_p, native_p, fixed_p = [probability(x) for x in [cached, native, fixed]]
            reference = case['by_seed'][str(seed)]
            if abs(fixed_p - reference['training_probability']) > 1e-5 or abs(cache_p - reference['training_probability']) > 1e-5 or abs(native_p - reference['native_stream_probability']) > 1e-5:
                raise ValueError('Clock hypothesis failed actual score reproduction; preserve evidence, never widen tolerance')
            if abs(native_p - reference['training_probability']) > 1e-5:
                reproduced += 1
            comparisons.append(dict(seed=seed, original_training_probability=reference['training_probability'], png_cached_clock_probability=cache_p, mp4_native_clock_probability=native_p, mp4_fixed_feature_clock_probability=fixed_p, fixed_probability_delta=abs(fixed_p-reference['training_probability'])))
        result.append(dict(video_id=vid, example_id=row['id'], direct_mp4_png_pixels_equal=True, fixed_fp32_rgb_tensors_equal=input_equal, prefix_nograd_inference_mode_max_delta=max(float((a-stream_a).abs().max()),float((b-stream_b).abs().max())), native_dt=native_times[current]-native_times[previous], cached_feature_dt=row['timestamp_s']-row['previous_timestamp_s'], cached_fixed_f16_tensors_equal=torch.equal(cached,fixed), native_fixed_f16_changed_values=int((native!=fixed).sum()), native_fixed_f16_max_delta=float((native.float()-fixed.float()).abs().max()), comparisons=comparisons))
        if not input_equal:
            raise ValueError('Fixed FP32 pixel preprocessing differed')
    if reproduced < 1:
        raise ValueError('Original failure not reproduced; do not claim clock repair')
    p.new_json(args.out / 'feature_clock_root_cause_diagnostic.json', dict(status='FOUR_REAL_VAL_FIXED_PIXELS_TENSORS_AND_CLOCK_SCORE_REPAIR_PASS', records=result, reproduced_native_clock_failures=reproduced, tolerance=1e-5, new_fits=0, held_reads=0, native_GT_and_event_clock_changed=False, feature_clock='round(nativePTS,6), matching frozen historical cache timestamps'))
    print('FEATURE_CLOCK_REAL_PIXEL_TENSOR_SCORE_DIAGNOSTIC_PASS', flush=True)
