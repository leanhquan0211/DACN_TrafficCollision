"""Authenticated Kaggle Jupyter network transport; never imports ML/decoder libraries."""
from __future__ import annotations
import datetime
import hashlib
import json
from pathlib import Path
import time
import uuid
from urllib.parse import parse_qs, urlencode, urljoin, urlparse, urlunparse


class KaggleJupyter:
    def __init__(self, response):
        import requests
        self.base = response['jupyterUrl'].rstrip('/') + '/'
        parsed = urlparse(self.base)
        if parsed.scheme != 'https' or not any((parsed.hostname or '').endswith(s) for s in ['.kaggle.net', '.kaggleusercontent.com', '.kaggle.io', '.kaggle.com']):
            raise ValueError('Only returned HTTPS Kaggle runtime hosts allowed')
        token = parse_qs(urlparse(response['tokenizedJupyterUrl']).query)['token'][0]
        self.headers = {'Authorization': 'token ' + token, 'Accept-Encoding': 'identity'}
        self.http = requests.Session()
        self.session = uuid.uuid4().hex

    def get_json(self, relative):
        result = self.http.get(urljoin(self.base, relative), headers=self.headers, timeout=(10, 40))
        result.raise_for_status()
        return result.json()

    def file_json(self, relative):
        return self.get_json('files/' + relative)

    def execute(self, code, *, timeout, on_line=None):
        import websocket
        kernels = self.get_json('api/kernels')
        if len(kernels) != 1:
            raise ValueError('Exactly one owned runtime kernel required')
        kernel_id = kernels[0]['id']
        parsed = urlparse(urljoin(self.base, 'api/kernels/' + kernel_id + '/channels'))
        target = urlunparse(('wss', parsed.netloc, parsed.path, '', urlencode({'session_id': self.session}), ''))
        origin = urlunparse(('https', parsed.netloc, '', '', '', ''))
        msg_id = uuid.uuid4().hex
        message = dict(header=dict(msg_id=msg_id, username='laqun0211', session=self.session, msg_type='execute_request', version='5.3', date=datetime.datetime.now(datetime.timezone.utc).isoformat()), parent_header={}, metadata={}, content=dict(code=code, silent=False, store_history=False, user_expressions={}, allow_stdin=False, stop_on_error=True), channel='shell', buffers=[])
        started = time.monotonic()
        # Retry ONLY the initial handshake, before any execute_request is sent.
        # Never resend a message with an uncertain remote execution outcome.
        socket = None
        for attempt in range(3):
            try:
                socket = websocket.create_connection(target, header=['Authorization: ' + self.headers['Authorization']], origin=origin, timeout=20)
                break
            except (OSError, websocket.WebSocketException):
                if attempt == 2:
                    raise
                time.sleep(1)
        if socket is None:
            raise RuntimeError('Remote handshake unavailable; no code sent')
        reply = None
        idle = False
        lines = []
        try:
            socket.send(json.dumps(message))
            while time.monotonic() - started < timeout:
                try:
                    event = json.loads(socket.recv())
                except websocket.WebSocketTimeoutException:
                    continue
                if event.get('parent_header', {}).get('msg_id') != msg_id:
                    continue
                kind = event.get('msg_type', event.get('header', {}).get('msg_type'))
                content = event.get('content', {})
                if kind == 'stream':
                    for line in content.get('text', '').splitlines():
                        lines.append(line)
                        if on_line:
                            on_line(line)
                elif kind == 'execute_reply':
                    reply = content.get('status')
                elif kind == 'status' and content.get('execution_state') == 'idle':
                    idle = True
                elif kind == 'error':
                    raise RuntimeError('Remote code error type ' + str(content.get('ename')))
                if reply is not None and idle:
                    if reply != 'ok':
                        raise RuntimeError('Remote shell reply unsuccessful')
                    return lines
            raise TimeoutError('Remote execution deadline reached; inspect preserved cloud state')
        finally:
            socket.close()

    def collect(self, remote_root, destination, scratch):
        import concurrent.futures
        import requests
        destination = Path(destination)
        scratch = Path(scratch)
        scratch.mkdir(parents=True, exist_ok=True)
        if remote_root not in ['results', 'preflight_results', 'continuation_results']:
            raise ValueError('Only declared output roots allowed')
        code = "from pathlib import Path\nimport json,hashlib\nroot=Path('/kaggle/working')/" + repr(remote_root) + "\nrows=[]\nfor p in sorted(root.rglob('*')):\n if not p.is_file():continue\n assert p.resolve().is_relative_to(root.resolve()) and p.name.endswith(('.json','.jsonl','.jsonl.gz','.log')),str(p)\n with p.open('rb') as f:d=hashlib.file_digest(f,'sha256').hexdigest()\n rows.append(dict(path=p.relative_to(root).as_posix(),bytes=p.stat().st_size,sha256=d))\nPath('/kaggle/working/" + remote_root + "_transfer_manifest.json').write_text(json.dumps(rows))\nprint('REMOTE_OUTPUT_MANIFEST',len(rows))\n"
        self.execute(code, timeout=120)
        rows = self.file_json(remote_root + '_transfer_manifest.json')
        def download(row):
            name = row['path']
            target = destination / remote_root / name
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError('Output path escaped canonical root')
            if target.exists():
                with target.open('rb') as f:
                    if hashlib.file_digest(f, 'sha256').hexdigest() != row['sha256']:
                        raise ValueError('Existing canonical artifact differs; never overwrite')
                return row
            part = scratch / (hashlib.sha256(name.encode()).hexdigest() + '.part')
            for attempt in range(4):
                try:
                    response = requests.get(urljoin(self.base, 'files/' + remote_root + '/' + name), headers=self.headers, stream=True, timeout=(10, 45))
                    response.raise_for_status()
                    digest = hashlib.sha256()
                    length = 0
                    with part.open('wb') as f:
                        for chunk in response.raw.stream(1024 * 1024, decode_content=False):
                            f.write(chunk)
                            digest.update(chunk)
                            length += len(chunk)
                    if length != row['bytes'] or digest.hexdigest() != row['sha256']:
                        raise ValueError('Remote output byte length/hash differs')
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open('xb') as f, part.open('rb') as source:
                        while True:
                            chunk = source.read(1024 * 1024)
                            if not chunk:
                                break
                            f.write(chunk)
                    return row
                except Exception as exc:
                    if attempt == 3:
                        raise RuntimeError('Output collection failed: ' + name + ' ' + type(exc).__name__) from None
            raise AssertionError('Unreachable')
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            return list(pool.map(download, rows))
