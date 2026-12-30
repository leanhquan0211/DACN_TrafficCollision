"""Kaggle, chỉ CPU: chuẩn bị tập test mới từ SO-TAD và ảnh soi lỗi validation. Không chạy mô hình trên SO-TAD.

Kết quả:
  clips.zip, clips.json   ảnh 10 mẫu/giây (đã cắt viền đen), mốc va chạm của tác giả, clip cũ giống nền nhất
  sheets/                 ảnh soi từng vụ SO-TAD quanh mốc va chạm và một ảnh cho mỗi clip bình thường
  val_sheets/             các va chạm validation mà motion_s2 chưa báo đúng lúc
"""
import csv, io, json, pathlib, random, re, struct, subprocess, sys, time, urllib.request, zipfile, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO, OUT = '/tmp/repo', pathlib.Path('/kaggle/working')
subprocess.run(['git', 'clone', '-q', '--depth', '1', '-b', 'yolo-only', 'https://github.com/leanhquan0211/DACN_TrafficCollision.git', REPO], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'av'], check=True)
sys.path.insert(0, REPO + '/src')
import cv2
import numpy as np
from common import alerts_of, resize, score_clip
from prepare_data import background, jpeg, sample_video

URL = 'https://huggingface.co/datasets/cccccxy/so-tad/resolve/6b11c79731309da5cb39f4c18a8a86697b3f7ad5/'
VOLUME, LAST = 536870912, 50                             # 50 phần .z01-.z50, phần cuối là .zip
SEEN = {85, 131, 148, 150, 155, 646, 698}                # đã mở khi kiểm nguồn trước đây
NORMALS = 300


def fetch(disk, spec):
    name = 'so_tad.zip' if disk == LAST else f'so_tad.z{disk + 1:02d}'
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(URL + name, headers={'Range': 'bytes=' + spec}), timeout=120) as r:
                if r.status != 206:
                    raise OSError(f'HTTP {r.status}')
                return r.read()
        except Exception:
            if attempt == 5:
                raise
            time.sleep(3 * 2 ** attempt)


def read(disk, offset, count):
    parts = []
    while count:                                         # một file có thể nằm vắt qua hai phần
        if disk < LAST and offset >= VOLUME:
            disk, offset = disk + 1, offset - VOLUME
            continue
        size = min(count, VOLUME - offset) if disk < LAST else count
        part = fetch(disk, f'{offset}-{offset + size - 1}')
        assert len(part) == size
        parts.append(part)
        offset, count = offset + size, count - size
    return b''.join(parts)


def directory():
    tail = fetch(LAST, '-66000')
    end = struct.unpack('<4s4H2IH', tail[tail.rindex(b'PK\5\6'):][:22])
    data, at, found = read(end[2], end[6], end[5]), 0, {}
    while at < len(data):
        e = struct.unpack('<4s6H3I5H2I', data[at:at + 46])
        assert e[0] == b'PK\1\2'
        found[data[at + 46:at + 46 + e[10]].decode('utf-8', 'replace')] = dict(method=e[4], crc=e[7], packed=e[8], size=e[9], disk=e[13], offset=e[16])
        at += 46 + e[10] + e[11] + e[12]
    return found


def member(m):
    head = read(m['disk'], m['offset'], 30)
    assert head[:4] == b'PK\3\4'
    skip = 30 + sum(struct.unpack('<2H', head[26:30]))
    data = read(m['disk'], m['offset'], skip + m['packed'])[skip:]
    data = zlib.decompress(data, -15) if m['method'] == 8 else data
    assert len(data) == m['size'] and zlib.crc32(data) == m['crc'], 'CRC'
    return data


def crop_bars(frames):
    """Bỏ viền đen cố định quanh hình (cùng một khung cắt cho cả clip)."""
    peak = np.max([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames[::max(1, len(frames) // 25)]], axis=0)
    def edges(line):
        on = np.flatnonzero(line > 24)
        n = len(line)
        return (min(on[0], n // 4), max(on[-1] + 1, n - n // 4)) if len(on) else (0, n)
    y0, y1 = edges(np.percentile(peak, 90, axis=1))
    x0, x1 = edges(np.percentile(peak, 90, axis=0))
    return [resize(f[y0:y1, x0:x1]) for f in frames], [int(v) for v in (x0, y0, x1, y1)]


def tile(image, label, w=380, h=214, color=(0, 255, 255)):
    canvas = np.zeros((h, w, 3), np.uint8)
    scale = min(w / image.shape[1], h / image.shape[0])
    small = cv2.resize(image, (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))))
    canvas[:small.shape[0], :small.shape[1]] = small
    cv2.putText(canvas, label, (5, h - 7), 0, .55, (0, 0, 0), 3)
    cv2.putText(canvas, label, (5, h - 7), 0, .55, color, 1)
    return canvas


def sheets(rows, folder, per):
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(rows), per):
        cv2.imwrite(str(folder / f'{i // per:02d}.jpg'), np.vstack(rows[i:i + per]), [1, 88])


def sotad(name, m, key):
    number = int(pathlib.Path(name).stem)
    path = pathlib.Path(f'/tmp/sotad/{number}.mp4')
    path.write_bytes(member(m))
    frames, times, pts = sample_video(path)
    path.unlink()
    if key is not None and key >= len(pts):
        raise ValueError(f'mốc {key} vượt quá {len(pts)} frame')
    frames, box = crop_bars(frames)
    impact = None if key is None else pts[key]
    info = dict(clip_id=f'SOTAD_{number}', member=name, dataset='SO-TAD', author_split=name.split('/')[0], impact_frame=key, impact_s=impact,
                duration_s=pts[-1], native_frames=len(pts), samples=len(times), times=times, crop=box, background=background(frames))
    with zipfile.ZipFile(f'/tmp/sotad/{number}.zip', 'w') as z:
        for i, f in enumerate(frames):
            z.writestr(f"clips/{info['clip_id']}/{i:04d}.jpg", jpeg(f, 'rgb'))
    near = lambda t: frames[int(np.argmin(np.abs(np.array(times) - t)))]
    if impact is None:
        row = tile(near(pts[-1] / 2), f'{number}', 316, 178)
    else:
        row = np.hstack([tile(near(impact + d), f'{number} {d:+.1f}s' if d else f'{number} MOC {impact:.1f}/{pts[-1]:.1f}s') for d in (-.6, -.2, 0, .3, .8)])
    return info, row


def old_background(task):
    """Nền của clip cũ, tính từ ảnh màu đã lưu ở bước chuẩn bị dữ liệu."""
    archive, names = task
    with zipfile.ZipFile(archive) as z:
        frames = [cv2.imdecode(np.frombuffer(z.read(n), np.uint8), 1) for n in names]
    return background(crop_bars(frames)[0])


def validation_sheets(prepared):
    source = next(p for p in pathlib.Path('/kaggle/input').rglob('scores.json') if p.parent.name == 'motion_s2')
    rule = json.loads((source.parent / 'report.json').read_text())['strict']['rule']
    meta = {pathlib.Path(r['path']).stem: r for r in csv.DictReader(next(pathlib.Path('/kaggle/input').rglob('metadata-real.csv')).open(encoding='utf-8-sig'))}
    rows = []
    with zipfile.ZipFile(prepared / 'clips.zip') as z:
        for c in json.loads(source.read_text()):
            if c['split'] != 'val' or c['impact_s'] is None:
                continue
            alerts, impact, times = alerts_of(c['times'], c['scores'], rule), c['impact_s'], np.array(c['times'])
            if score_clip(alerts, impact)['tp']:
                continue
            m, best = meta[c['clip_id']], None
            inside = np.flatnonzero((times >= impact - 1e-6) & (times <= impact + .5 + 1e-6))
            best = int(inside[np.argmax(np.array(c['scores'])[inside])]) if len(inside) else int(np.argmin(np.abs(times - impact)))
            get = lambda i: cv2.imdecode(np.frombuffer(z.read(f"clips/{c['clip_id']}/{i:04d}.jpg"), np.uint8), 1)
            full = get(best)
            h, w = full.shape[:2]
            g = [float(m[k]) * s for k, s in (('x1', w), ('y1', h), ('x2', w), ('y2', h))]
            cx, cy, half = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2, max(50, .9 * max(g[2] - g[0], g[3] - g[1]))
            y0, y1, x0, x1 = (int(max(0, v)) for v in (cy - half * .6, cy + half * .6, cx - half, cx + half))
            crops = [get(int(np.argmin(np.abs(times - impact - d))))[y0:y1, x0:x1] for d in (-.3, 0, .4)]
            cv2.rectangle(full, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (0, 255, 0), 1)
            if c['boxes'][best]:
                b = c['boxes'][best]
                cv2.rectangle(full, (int(b[0] * w), int(b[1] * h)), (int(b[2] * w), int(b[3] * h)), (0, 0, 255), 1)
            first = ' '.join(f'{a - impact:+.1f}' for a in alerts) or '-'
            rows.append((c['clip_id'], np.hstack([tile(full, f"{c['clip_id']} diem {c['scores'][best]:.2f} bao {first}", 520, 230)] +
                                                 [tile(p, f'{d:+.1f}s', 380, 230) for p, d in zip(crops, (-.3, 0, .4))])))
    print('validation chưa báo đúng:', len(rows))
    sheets([r for _, r in sorted(rows, key=lambda r: r[0])], OUT / 'val_sheets', 6)


def main():
    prepared = next(p.parent for p in pathlib.Path('/kaggle/input').rglob('clips.zip'))
    validation_sheets(prepared)

    members = directory()
    keys = {int(re.findall(r'\d+', a)[0]): int(b) for a, b in (l.split()[:2] for l in member(members['Appendix.txt']).decode().splitlines() if l.strip())}
    videos = {int(pathlib.Path(n).stem): n for n in members if n.endswith('.mp4')}
    accident = [n for n in sorted(keys) if n in videos and n not in SEEN]
    normal = sorted(n for n in videos if n >= 400 and n not in keys and n not in SEEN)
    print(f'{len(videos)} video, {len(keys)} mốc; ID < 400 không có mốc: {sum(n < 400 and n not in keys for n in videos)}', flush=True)
    chosen = accident + sorted(random.Random(20261230).sample(normal, NORMALS))
    pathlib.Path('/tmp/sotad').mkdir(exist_ok=True)

    records, rows, errors = [], {}, []
    with ProcessPoolExecutor(4) as pool, zipfile.ZipFile(OUT / 'clips.zip', 'w') as archive:
        jobs = {pool.submit(sotad, videos[n], members[videos[n]], keys.get(n)): n for n in chosen}
        for done, job in enumerate(as_completed(jobs), 1):
            n = jobs[job]
            try:
                info, rows[n] = job.result()
                records.append(info)
                part = pathlib.Path(f'/tmp/sotad/{n}.zip')
                with zipfile.ZipFile(part) as z:
                    for f in z.namelist():
                        archive.writestr(f, z.read(f))
                part.unlink()
            except Exception as error:
                errors.append(dict(clip=n, error=repr(error)))
            if done % 50 == 0:
                print(done, '/', len(jobs), flush=True)
        # Nền camera của toàn bộ clip cũ: train lấy từ rgb.zip, val và test lấy từ clips.zip.
        groups = {}
        for name in ('rgb.zip', 'clips.zip'):
            with zipfile.ZipFile(prepared / name) as z:
                for f in z.namelist():
                    if name == 'clips.zip':
                        groups.setdefault(f.split('/')[1], (str(prepared / name), []))[1].append(f)
                    elif '/images/train/' in f:
                        groups.setdefault(pathlib.Path(f).stem.rsplit('_', 1)[0], (str(prepared / name), []))[1].append(f)
        tasks = [(a, [sorted(f)[i] for i in np.linspace(0, len(f) - 1, min(9, len(f))).astype(int)]) for a, f in groups.values()]
        known = np.array(list(pool.map(old_background, tasks, chunksize=16)))
    names = list(groups)
    records.sort(key=lambda r: int(r['clip_id'][6:]))
    mine = np.array([r.pop('background') for r in records])
    old, self_ = mine @ known.T, mine @ mine.T
    np.fill_diagonal(self_, -1)
    for i, r in enumerate(records):
        r['old_like'], r['old_correlation'] = names[int(old[i].argmax())], round(float(old[i].max()), 3)
        r['same_camera'] = [records[j]['clip_id'] for j in np.flatnonzero(self_[i] >= .92)]
    (OUT / 'clips.json').write_text(json.dumps(records))
    (OUT / 'errors.json').write_text(json.dumps(errors, indent=1))
    sheets([rows[n] for n in accident if n in rows], OUT / 'sheets/accident', 7)
    tiles = [rows[n] for n in chosen if n in rows and n not in keys]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 6)
    sheets([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)], OUT / 'sheets/normal', 7)
    print('xong', len(records), 'lỗi', errors[:10], 'nền cũ', len(names))
    print('giống nền cũ >= 0.85:', sum(r['old_correlation'] >= .85 for r in records), '; >= 0.92:', sum(r['old_correlation'] >= .92 for r in records))
    print('dung lượng clips.zip', round((OUT / 'clips.zip').stat().st_size / 1e9, 2), 'GB')


main()
