"""Kaggle CLI/API automation manager for datasets, kernels, monitoring, and output retrieval.

Uses isolated `.venv-kaggle` CLI without ever logging or storing credentials in the repo.
Tracks submitted jobs in `outputs/system_evidence/kaggle_jobs/registry.json` to prevent
duplicate submissions and enable cross-session recovery.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
KAGGLE_PY = ROOT / '.venv-kaggle/Scripts/python.exe'
JOB_REGISTRY = ROOT / 'outputs/system_evidence/kaggle_jobs/registry.json'


def _decode_subprocess_bytes(raw: bytes | None) -> str:
    """Decode diagnostic stdout/stderr bytes safely on Windows without crashing on 0x97/cp1252."""
    if not raw:
        return ''
    for enc in ('utf-8', 'cp1252'):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode('utf-8', errors='replace')


def _run_kaggle(args: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    if not KAGGLE_PY.is_file():
        raise FileNotFoundError(f'Missing isolated Kaggle env: {KAGGLE_PY}')
    cmd = [str(KAGGLE_PY), '-X', 'utf8', '-m', 'kaggle', *args]
    env = {**os.environ, 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8'}
    raw_proc = subprocess.run(cmd, capture_output=True, text=False, env=env)
    proc = subprocess.CompletedProcess(
        args=raw_proc.args,
        returncode=raw_proc.returncode,
        stdout=_decode_subprocess_bytes(raw_proc.stdout),
        stderr=_decode_subprocess_bytes(raw_proc.stderr),
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f'Kaggle CLI failed ({proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}')
    return proc


def _load_registry() -> dict:
    if not JOB_REGISTRY.is_file():
        return {'schema_version': 1, 'jobs': []}
    return json.loads(JOB_REGISTRY.read_text(encoding='utf-8'))


def _save_registry(reg: dict) -> None:
    JOB_REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    JOB_REGISTRY.write_text(json.dumps(reg, indent=2, ensure_ascii=False), encoding='utf-8')


def cmd_auth_status() -> dict:
    ver = _run_kaggle(['--version'], check=False)
    probe = _run_kaggle(['kernels', 'list', '--mine', '--page-size', '1'], check=False)
    authed = probe.returncode == 0
    return {
        'kaggle_cli_version': (ver.stdout or ver.stderr).strip(),
        'authenticated': authed,
        'account_expected': 'laqun0211',
        'next_step_if_unauthenticated': 'Run `.\\.venv-kaggle\\Scripts\\python.exe -m kaggle auth login` in terminal (or place kaggle.json in %USERPROFILE%\\.kaggle\\).',
    }


def cmd_submit_explicit_gpu(kernel_dir: Path) -> dict:
    """Use the project's established explicit SAVE_AND_RUN_ALL GPU request.

    Invoke with .venv-kaggle Python. This handler writes no legacy job state.
    """
    import re
    import kaggle
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
    meta=json.loads((kernel_dir/'kernel-metadata.json').read_text(encoding='utf-8'))
    if meta.get('is_private') is not True or meta.get('enable_gpu') is not True:
        raise ValueError('Explicit E4 submit requires private GPU metadata')
    if not meta['id'].startswith('laqun0211/dacn-e4'):
        raise ValueError('This handler is scoped to the current E4 notebooks')
    api=kaggle.api;api.authenticate()
    quota=json.loads(api.quota_view().to_json())
    duration=lambda x:float(re.match(r'[0-9]+(?:\.[0-9]+)?',str(x))[0])
    gpu=quota['gpuQuota'];remaining=duration(gpu['totalTimeAllowed'])-duration(gpu.get('timeUsed','0s'))-duration(gpu.get('timeReserved','0s'))
    if gpu.get('isPayToScaleEnabled',False):raise RuntimeError('Free-only E4 submit refuses enabled paid scaling')
    if remaining<600:raise RuntimeError('FREE_GPU_QUOTA_EXHAUSTED: fewer than 600 free seconds remain')
    request=ApiSaveKernelRequest();request.slug=meta['id'];request.new_title=meta['title']
    request.text=json.dumps(json.loads((kernel_dir/meta['code_file']).read_text(encoding='utf-8')))
    request.language='python';request.kernel_type='notebook';request.is_private=True
    request.enable_gpu=True;request.enable_tpu=False;request.enable_internet=True
    request.machine_shape='NvidiaTeslaT4';request.dataset_data_sources=meta['dataset_sources']
    # Same known GPU image and explicit execution type as the successful B0 helper.
    request.docker_image='gcr.io/kaggle-gpu-images/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435'
    request.docker_image_pinning_type='original'
    request.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
    request.session_timeout_seconds=7200
    with api.build_kaggle_client() as client:result=client.kernels.kernels_api_client.save_kernel(request)
    if result is None or result.error:raise RuntimeError('Kaggle explicit submit rejected: '+str(getattr(result,'error',None)))
    invalid=getattr(result,'invalid_dataset_sources',None) or getattr(result,'invalidDatasetSources',None)
    response=dict(kernel=meta['id'],version=getattr(result,'version_number',None),
        execution_type='SAVE_AND_RUN_ALL',machine_shape='NvidiaTeslaT4',free_gpu_seconds_before=remaining,
        quota_snapshot=quota,invalid_dataset_sources=invalid)
    if invalid:raise RuntimeError('Explicit submit accepted with invalid input; inspect before retry')
    return response


def cmd_upload_dataset(folder: Path, owner: str, slug: str, title: str, message: str) -> dict:
    meta_path = folder / 'dataset-metadata.json'
    if not meta_path.is_file():
        meta_path.write_text(json.dumps({
            'title': title,
            'id': f'{owner}/{slug}',
            'licenses': [{'name': 'CC0-1.0'}],
        }, indent=2), encoding='utf-8')
    exists = _run_kaggle(['datasets', 'status', f'{owner}/{slug}'], check=False).returncode == 0
    if exists:
        res = _run_kaggle(['datasets', 'version', '-p', str(folder), '-m', message, '--dir-mode', 'zip'])
        action = 'new_version'
    else:
        res = _run_kaggle(['datasets', 'create', '-p', str(folder), '--dir-mode', 'zip'])
        action = 'created_private'
    return {'action': action, 'dataset': f'{owner}/{slug}', 'stdout': res.stdout.strip()}


def cmd_submit_kernel(kernel_dir: Path, manifest_sha: str = '') -> dict:
    meta_path = kernel_dir / 'kernel-metadata.json'
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    if not meta.get('is_private', True):
        raise ValueError('Refusing to push non-private kernel')
    kernel_id = meta['id']

    reg = _load_registry()
    for job in reg['jobs']:
        if job['kernel_id'] == kernel_id and job.get('manifest_sha256') == manifest_sha and job.get('status') in ('queued', 'running'):
            return {'skipped_duplicate': True, 'job': job}

    res = _run_kaggle(['kernels', 'push', '-p', str(kernel_dir)])
    job = {
        'kernel_id': kernel_id,
        'submitted_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'manifest_sha256': manifest_sha,
        'status': 'submitted',
        'push_output': res.stdout.strip(),
    }
    reg['jobs'].append(job)
    _save_registry(reg)
    return {'skipped_duplicate': False, 'job': job}


def cmd_monitor(kernel_id: str, out_dir: Path, poll_s: int = 30, max_polls: int = 60) -> dict:
    final_status = 'unknown'
    for i in range(max_polls):
        res = _run_kaggle(['kernels', 'status', kernel_id], check=False)
        txt = (res.stdout + ' ' + res.stderr).lower()
        if 'complete' in txt:
            final_status = 'complete'
            break
        if 'error' in txt or 'cancel' in txt:
            final_status = 'error'
            break
        final_status = 'running'
        if i < max_polls - 1:
            time.sleep(poll_s)

    if final_status == 'complete':
        out_dir.mkdir(parents=True, exist_ok=True)
        _run_kaggle(['kernels', 'output', kernel_id, '-p', str(out_dir)])
    reg = _load_registry()
    for job in reversed(reg['jobs']):
        if job['kernel_id'] == kernel_id:
            job['status'] = final_status
            job['output_dir'] = str(out_dir) if final_status == 'complete' else None
            break
    _save_registry(reg)
    return {'kernel_id': kernel_id, 'status': final_status, 'output_dir': str(out_dir)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('auth-status')

    up = sub.add_parser('upload-dataset')
    up.add_argument('--dir', type=Path, required=True)
    up.add_argument('--owner', default='laqun0211')
    up.add_argument('--slug', required=True)
    up.add_argument('--title', required=True)
    up.add_argument('--message', default='Automated update')

    sk = sub.add_parser('submit-kernel')
    sk.add_argument('--kernel-dir', type=Path, required=True)
    sk.add_argument('--manifest', type=Path, default=None)
    explicit = sub.add_parser('submit-explicit-gpu')
    explicit.add_argument('--kernel-dir', type=Path, required=True)

    mn = sub.add_parser('monitor')
    mn.add_argument('--kernel', required=True)
    mn.add_argument('--out-dir', type=Path, required=True)
    mn.add_argument('--poll-s', type=int, default=30)
    mn.add_argument('--max-polls', type=int, default=60)

    args = p.parse_args()
    if args.cmd == 'auth-status':
        print(json.dumps(cmd_auth_status(), indent=2))
    elif args.cmd == 'upload-dataset':
        print(json.dumps(cmd_upload_dataset(args.dir, args.owner, args.slug, args.title, args.message), indent=2))
    elif args.cmd == 'submit-kernel':
        m_sha = hashlib.sha256(args.manifest.read_bytes()).hexdigest() if args.manifest and args.manifest.is_file() else ''
        print(json.dumps(cmd_submit_kernel(args.kernel_dir, m_sha), indent=2))
    elif args.cmd == 'submit-explicit-gpu':
        print(json.dumps(cmd_submit_explicit_gpu(args.kernel_dir), indent=2))
    elif args.cmd == 'monitor':
        print(json.dumps(cmd_monitor(args.kernel, args.out_dir, args.poll_s, args.max_polls), indent=2))


if __name__ == '__main__':
    main()
