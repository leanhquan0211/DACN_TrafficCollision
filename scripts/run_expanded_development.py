"""Chạy inference development theo manifest đã khóa và lưu trạng thái từng video để tiếp tục."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_development_batch import cache, profile, read
from scripts.run_collision_mvp import run_video, write_json
from src.data_preparation import sha256_file
from src.expanded_event_evaluator import REFERENCE_ROLES
from src.storage_paths import output_path, storage_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--version', required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    manifest_path = output_path(ROOT, 'data_audit', args.manifest)/'manifest.json'
    manifest = read(manifest_path)
    for item in manifest['files']:
        if sha256_file(ROOT/item['path']) != item['sha256']:
            raise ValueError(f"Nguồn manifest đã thay đổi: {item['path']}")
    target = output_path(ROOT, 'shared_evaluation', args.version)
    evidence = storage_root(ROOT, 'system_evidence')
    policy = profile()
    criteria = dict(**policy, b0_checkpoint_sha256=policy['b0_policy']['checkpoint_sha256'],
                    b2_checkpoint_sha256=sha256_file(ROOT/policy['b2_config']['model']))
    provenance = dict(manifest=manifest_path.relative_to(ROOT).as_posix(),
                      manifest_sha256=sha256_file(manifest_path), criteria=criteria, device=args.device,
                      pipeline_sha256=sha256_file(ROOT/'scripts/run_collision_mvp.py'))
    state_file = target/'inference_status.json'
    if args.resume:
        if (target/'development_report.json').exists():
            raise FileExistsError('Báo cáo đã hoàn thành. Cấp version mới nếu cần chạy lại.')
        if read(target/'batch_manifest.json') != provenance:
            raise ValueError('Provenance đã đổi. Cấp version mới.')
        state = read(state_file)
        state['finished'] = False
    else:
        target.mkdir(parents=True, exist_ok=False)
        write_json(target/'batch_manifest.json', provenance)
        write_json(target/'artifact_identity.json', dict(name='Đánh giá development mở rộng', kind='shared_evaluation'))
        state = dict(completed={}, errors={})
        write_json(state_file, state)
    for index, spec in enumerate(manifest['videos'], 1):
        ident = spec['id']
        print(f'[{index}/{len(manifest["videos"])}] {ident}', flush=True)
        state['current'] = ident
        write_json(state_file, state)
        try:
            source = ROOT/spec['path']
            if sha256_file(source) != spec['sha256']:
                raise ValueError('SHA video khác hồ sơ nguồn.')
            found = cache(evidence, spec, criteria)
            reused = found is not None
            if found:
                folder, report = found
            else:
                if spec['role'] in REFERENCE_ROLES:
                    raise ValueError('Clip tham chiếu lịch sử thiếu cache, không chạy lại.')
                used = [int(path.name[1:4]) for path in evidence.glob('v[0-9][0-9][0-9]_*')]
                folder = run_video(source, f'v{max(used, default=0)+1:03d}_collision_mvp',
                                   device=args.device, verbose=False)
                report = read(folder/'events.json')
                if report['source_sha256'] != spec['sha256'] or report['frames'] != spec['count']:
                    raise ValueError('Inference khác SHA hoặc số frame manifest.')
            if not all(report.get(key) == value for key, value in criteria.items()):
                raise ValueError('Inference khác cấu hình đã khóa.')
            signal_sha = sha256_file(folder/'signals.jsonl')
            previous = state['completed'].get(ident)
            if previous and (previous['signal_sha256'], previous['run']) != (signal_sha, folder.name):
                raise ValueError('Cache đã khác kết quả được ghi ở lượt trước.')
            state['completed'][ident] = previous or dict(run=folder.name, signal_sha256=signal_sha, reused=reused)
            state['errors'].pop(ident, None)
            print(f'  {"cache" if reused else "inference"} {folder.name}', flush=True)
        except Exception as exc:
            state['completed'].pop(ident, None)
            state['errors'][ident] = dict(type=type(exc).__name__, message=str(exc))
            print(f'  Bỏ qua: {type(exc).__name__}: {exc}', flush=True)
        write_json(state_file, state)
    state.update(current=None, finished=True)
    write_json(state_file, state)
    print(f'{len(state["completed"])} thành công, {len(state["errors"])} lỗi', flush=True)
    return 0 if state['completed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
