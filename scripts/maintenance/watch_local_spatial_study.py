"""Read-only, bounded cloud monitoring and verified output collection; no local ML."""
from __future__ import annotations
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.storage_paths import output_path
from src.e4_artifacts import log, write_new, sha


def main(version='v110_local_spatial_mil', phase='full'):
    import kaggle
    import requests
    from kagglesdk.kaggle_http_client import KaggleHttpClient
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

    original = KaggleHttpClient._init_session

    def bounded(self):
        result = original(self)
        if not getattr(self, '_spatial_bounded', False):
            send = self._session.send

            def safe(request, **kwargs):
                kwargs.setdefault('timeout', (5, 40))
                return send(request, **kwargs)

            self._session.send = safe
            self._spatial_bounded = True
        return result

    KaggleHttpClient._init_session = bounded
    out = output_path(ROOT, 'system_evidence' if version == 'v119_linear_spatial_preflight' else 'shared_evaluation', version)
    if version == 'v115_spatial_context_score_fusion':
        out = out / phase
    receipt = json.loads((out / ('attempt1/submission_receipt.json' if version == 'v119_linear_spatial_preflight' else 'submission_receipt.json')).read_text())
    ref = receipt['actual_ref'].removeprefix('/code/')
    kernel_version = str(receipt['version'])
    full_ref = ref + '/' + kernel_version
    relative_runtime = {'v110_local_spatial_mil': 'local_spatial_study_v110/revision3/full_monitor', 'v118_linear_spatial_mil': 'linear_spatial_study_v118/revision1/full_monitor', 'v119_linear_spatial_preflight': 'linear_spatial_study_v118/revision1/preflight_monitor', 'v127_temporal_spatial_context_fusion': 'temporal_context_fusion_v127/full_monitor'}.get(version, 'spatial_context_fusion_v115/' + phase + '_monitor')
    runtime = Path(os.environ['LOCALAPPDATA']) / 'DACN_E4_execution' / relative_runtime
    runtime.mkdir(parents=True, exist_ok=True)
    events = queue.Queue()
    stop = threading.Event()
    start = time.monotonic()

    def reader():
        while not stop.is_set():
            try:
                for event in kaggle.api.kernels_logs_stream(full_ref):
                    events.put(event)
                    if stop.is_set():
                        return
                stop.wait(15)
            except Exception as exc:
                events.put({'reader_retry': type(exc).__name__})
                stop.wait(15)

    threading.Thread(target=reader, daemon=True).start()
    last_status = 0
    previous = None
    seen = set()
    status = None
    while time.monotonic() - start < 14400:
        try:
            event = events.get(timeout=1)
            fingerprint = hashlib.sha256(json.dumps(event, sort_keys=True).encode()).hexdigest()
            if fingerprint not in seen:
                seen.add(fingerprint)
                with (runtime / 'events.jsonl').open('a', encoding='utf-8') as f:
                    f.write(json.dumps(event) + '\n')
                data = event.get('data', '')
                if isinstance(data, str) and data.startswith('{'):
                    try:
                        data = json.loads(data).get('data', data)
                    except (ValueError, AttributeError):
                        pass
                for line in str(data).splitlines():
                    if 'SPATIAL_POINT_CACHE ' in line:
                        fields = line.split()
                        if fields[1].isdigit() and (int(fields[1]) % 100 < 4 or fields[1] == fields[2]):
                            print(line[:1500], flush=True)
                    elif any(s in line for s in ['EPOCH ', 'RUN_COMPLETE', 'Traceback', 'Error:', 'VALIDATION_LOCKED', 'EXECUTION_COMPLETE', 'FUSION_ENGINEERING_PREFLIGHT_PASS', 'FINAL_COMPLETE']):
                        print(line[:2000], flush=True)
        except queue.Empty:
            pass
        if time.monotonic() - last_status < 45:
            continue
        last_status = time.monotonic()
        try:
            status = json.loads(kaggle.api.kernels_status(full_ref).to_json()).get('status', 'QUEUED')
            (runtime / 'state.json').write_text(json.dumps(dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(), pid=os.getpid(), ref=full_ref, status=status, local_heavy_compute=False), indent=2))
            print('LOCAL_SPATIAL_REMOTE_STATUS', status, flush=True)
            if status != previous:
                log(ROOT, version.split('_')[0] + ' ' + phase + ' Kaggle status=' + status + ' (' + full_ref + '). Đây là trạng thái API, chưa phải xác nhận chất lượng; laptop chỉ network/metadata.')
                previous = status
            if status in ['COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED']:
                break
        except Exception as exc:
            print('SAFE_STATUS_RETRY', type(exc).__name__, flush=True)
    stop.set()
    if status not in ['COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED']:
        print('MONITOR_BOUND_REACHED_REMOTE_UNCHANGED', flush=True)
        return

    # API file URLs can contain credentials: never print exceptions or URLs.
    owner, slug = ref.split('/')
    files = []
    token = None
    while True:
        for attempt in range(5):
            try:
                with kaggle.api.build_kaggle_client() as client:
                    request = ApiListKernelSessionOutputRequest()
                    request.user_name = owner
                    request.kernel_slug = slug
                    request.version_label = kaggle.api._kernel_version_label(kernel_version)
                    request.page_size = 200
                    if token:
                        request.page_token = token
                    response = client.kernels.kernels_api_client.list_kernel_session_output(request)
                files.extend(response.files or [])
                token = response.next_page_token
                break
            except Exception as exc:
                print('SAFE_LIST_RETRY', attempt, type(exc).__name__, flush=True)
        else:
            raise RuntimeError('Remote retained; collection unavailable')
        if not token:
            break
    destination = out / 'kaggle_outputs'
    collection = []
    for item in files:
        name = item.file_name
        if not name.endswith(('.json', '.jsonl', '.jsonl.gz', '.log')):
            raise ValueError('Unexpected cloud artifact type; retain remote for inspection')
        path = destination / name
        if not path.resolve().is_relative_to(destination.resolve()):
            raise ValueError('Remote output outside artifact root')
        if not path.exists():
            for attempt in range(5):
                try:
                    response = requests.get(item.url, timeout=(5, 45))
                    response.raise_for_status()
                    raw = response.content
                    declared = response.headers.get('Content-Length')
                    if declared and not response.headers.get('Content-Encoding') and len(raw) != int(declared):
                        raise ValueError('Truncated response')
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open('xb') as f:
                        f.write(raw)
                    break
                except Exception as exc:
                    print('SAFE_FILE_RETRY', Path(name).name, attempt, type(exc).__name__, flush=True)
            else:
                raise RuntimeError('Remote retained; output download incomplete')
        collection.append(dict(path=name, bytes=path.stat().st_size, sha256=sha(path)))
    write_new(out / 'cloud_output_collection.json', dict(status=status, kernel=full_ref, files=collection, local_operations='Network/byte-copy/hash only; no decode/model/tensor execution'))
    print('LOCAL_SPATIAL_OUTPUTS_COLLECTED', status, len(collection), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', choices=['v110_local_spatial_mil', 'v115_spatial_context_score_fusion', 'v118_linear_spatial_mil', 'v119_linear_spatial_preflight', 'v127_temporal_spatial_context_fusion'], default='v110_local_spatial_mil')
    parser.add_argument('--phase', choices=['preflight', 'validation_only', 'validation_only_attempt2', 'full'], default='full')
    args = parser.parse_args()
    main(args.version, args.phase)
