"""Kaggle, GPU T4: chấm motion_s2 trên tập test mới SO-TAD, đúng một lần.

Mô hình và quy tắc cảnh báo đã chọn trên validation, danh sách clip đã khóa từ trước (data/so_tad_test.csv).
Trước khi mở SO-TAD, chạy lại validation; nếu không ra đúng điểm cũ thì dừng.
Số chính là `so_tad_main`; `so_tad_extra` (xe máy, xe tự gây tai nạn, người đi bộ, không rõ) chỉ báo thêm.
"""
import csv, hashlib, json, pathlib, shutil, subprocess, sys, zipfile

REPO, OUT = '/tmp/repo', pathlib.Path('/kaggle/working')
LOCKED = 'c73bf322ee9cb8ecf2faebe43da34de39cedde72de227e029acf198a8e59c3c8'                                    # SHA-256 của danh sách (xuống dòng kiểu LF)
subprocess.run(['git', 'clone', '-q', '--depth', '1', '-b', 'yolo-only', 'https://github.com/leanhquan0211/DACN_TrafficCollision.git', REPO], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics==8.4.178'], check=True)
sys.path.insert(0, REPO + '/src')
from common import summarize
from evaluate import infer

source = pathlib.Path('/kaggle/input')
trained = next(p.parent for p in source.rglob('scores.json') if p.parent.name == 'motion_s2')
old = json.loads((trained / 'report.json').read_text())
rules = {name: old[name]['rule'] for name in ('strict', 'legacy')}
print('quy tắc đã khóa', rules, flush=True)
folders = {p.parent for p in source.rglob('clips.json') if (p.parent / 'clips.zip').exists()}
prepared = next(f for f in folders if (f / 'report.json').exists())
fresh = next(f for f in folders if (f / 'errors.json').exists())
assert prepared != fresh


def measure(archive, records, name):
    """Chấm điểm từng mẫu cho các clip trong `records`."""
    data, run = pathlib.Path(f'/tmp/{name}'), pathlib.Path(f'/tmp/run_{name}')
    wanted = {r['clip_id'] for r in records}
    with zipfile.ZipFile(archive) as z:
        z.extractall(data, [m for m in z.namelist() if m.split('/')[1] in wanted])
    (data / 'clips.json').write_text(json.dumps(records))
    shutil.copytree(trained, run)
    infer(run, data, '0')
    return json.loads((run / 'scores.json').read_text())


# 1. Kiểm tra môi trường: phải ra lại điểm validation cũ.
val = measure(prepared / 'clips.zip', [r for r in json.loads((prepared / 'clips.json').read_text()) if r['split'] == 'val'], 'val')
again, before = summarize(val, rules['strict']), old['strict']['results']['val']
print('validation', [again[k] for k in ('tp', 'fp', 'fn', 'f1')], 'cũ', [before[k] for k in ('tp', 'fp', 'fn', 'f1')], flush=True)
assert abs(again['f1'] - before['f1']) < 0.005, 'Điểm validation không khớp, chưa mở SO-TAD'

# 2. Chấm SO-TAD theo danh sách đã khóa.
text = pathlib.Path(REPO, 'data/so_tad_test.csv').read_bytes().replace(b'\r\n', b'\n')
assert hashlib.sha256(text).hexdigest() == LOCKED, 'Danh sách đã bị đổi'
rows = {r['clip_id']: r for r in csv.DictReader(text.decode('utf-8-sig').splitlines()) if r['use'] in ('main', 'extra')}
records = []
for r in json.loads((fresh / 'clips.json').read_text()):
    if r['clip_id'] in rows:
        row = rows[r['clip_id']]
        assert (int(row['impact_frame']) if row['impact_frame'] else None) == r['impact_frame'], r['clip_id']
        records.append(dict(r, split='so_tad_' + row['use'], kind=row['kind'], camera=row['camera']))
assert len(records) == len(rows), (len(records), len(rows))
scores = measure(fresh / 'clips.zip', records, 'so_tad')
(OUT / 'scores.json').write_text(json.dumps(scores))
report = {}
for name, rule in rules.items():
    report[name] = dict(rule=rule, chosen_on='val')
    for key, window in (('results', 0.5), ('results_window_2s', 2.0)):
        report[name][key] = {s: summarize([c for c in scores if c['split'] == s], rule, window) for s in ('so_tad_main', 'so_tad_extra')}
(OUT / 'report.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))