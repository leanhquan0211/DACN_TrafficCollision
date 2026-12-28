"""Immutable E4 screening evidence; never writes into v020/v033--v036."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.storage_paths import output_path, require_output_path

VERSION = 'v037_e4_screening_and_split'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_new(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')


def main():
    from PIL import Image, ImageDraw
    out = output_path(ROOT, 'data_audit', VERSION)
    require_output_path(ROOT, out, 'data_audit')
    if out.exists():
        raise FileExistsError(out)
    reg_path = ROOT / 'data/registries/project_explorer.json'
    old_reg = reg_path.read_bytes()
    reg = json.loads(old_reg)
    if any(a.get('version') == VERSION for a in reg['artifacts']):
        raise FileExistsError('Version already reserved')
    reg['artifacts'].append(dict(id=VERSION, version=VERSION,
        name='E4 visual screening and source/camera split audit', category='data_audit',
        actual_path=out.relative_to(ROOT).as_posix(), storage_state='CANONICAL',
        source='Explicit E4 execution authorization 2026-12-06; immutable v036 inputs'))
    if reg_path.read_bytes() != old_reg:
        raise RuntimeError('Concurrent registry edit')
    reg_path.write_text(json.dumps(reg, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    out.mkdir()
    write_new(out/'artifact_identity.json', reg['artifacts'][-1])
    protected = []
    for base in ['outputs/data_audits/v020_kaggle_merged_release',
                 'outputs/final_evaluation/v033_locked_final_results',
                 'outputs/final_evaluation/v034_post_evaluation_analysis',
                 'outputs/research_planning/v035_evaluation_parity_and_e4_plan',
                 'outputs/research_planning/v036_parity_and_e4_preparation']:
        for p in sorted((ROOT/base).rglob('*')):
            if p.is_file():
                protected.append(dict(path=p.relative_to(ROOT).as_posix(), size=p.stat().st_size, sha256=sha(p)))
    write_new(out/'historical_preservation_manifest.json', protected)
    pending=json.loads((ROOT/'outputs/research_planning/v036_parity_and_e4_preparation/manifests/e4_ua_detrac_screening.json').read_text())['unexposed_pending_visual_screen']
    metadata={}
    for xp in (ROOT/'data_raw/ua_detrac/annotations').glob('*.zip'):
        with zipfile.ZipFile(xp) as z:
            for name in z.namelist():
                if name.endswith('.xml'):
                    node=ET.fromstring(z.read(name)); attr=node.find('sequence_attribute')
                    metadata[Path(name).stem]=dict(author_split='test' if 'Test' in xp.name else 'train',
                        attributes=attr.attrib if attr is not None else {}, xml_frames=len(node.findall('frame')))
    with zipfile.ZipFile(ROOT/'data_raw/ua_detrac/DETRAC-Images.zip') as z:
        members={}
        for n in z.namelist():
            if n.lower().endswith('.jpg'):
                members.setdefault(Path(n).parent.name,[]).append(n)
        def tile(n,label,w=320):
            im=Image.open(io.BytesIO(z.read(n))).convert('RGB'); im.thumbnail((w,180))
            cell=Image.new('RGB',(w,202),'#161616');cell.paste(im,(0,22));ImageDraw.Draw(cell).text((5,4),label,fill='white');return cell
        seqs=sorted(members)
        for page in range(0,len(seqs),20):
            canvas=Image.new('RGB',(1280,1010))
            for j,s in enumerate(seqs[page:page+20]):
                a=sorted(members[s]);canvas.paste(tile(a[len(a)//2],s+' '+metadata[s]['author_split']),((j%4)*320,(j//4)*202))
            canvas.save(out/f'camera_atlas_{page//20+1:02d}.jpg',quality=92)
        inventory=[]
        for s in pending:
            a=sorted(members[s]); sampled=list(range(0,len(a),12))
            if sampled[-1]!=len(a)-1: sampled.append(len(a)-1)
            seqhash=hashlib.sha256()
            for n in a: seqhash.update(z.read(n))
            pages=[]
            for start in range(0,len(sampled),48):
                canvas=Image.new('RGB',(1920,1616))
                for j,k in enumerate(sampled[start:start+48]):
                    canvas.paste(tile(a[k],f'{s} frame {k+1} t={k/25:.2f}s'),((j%6)*320,(j//6)*202))
                p=out/f'{s}_screen_{start//48+1:02d}.jpg';canvas.save(p,quality=92);pages.append(p.name)
            inventory.append(dict(video_id=s,frames=len(a),duration_s=len(a)/25,
                sequence_jpeg_sha256=seqhash.hexdigest(),sampled_frames_1based=[k+1 for k in sampled],
                max_sample_gap_s=12/25,contact_sheets=pages,metadata=metadata[s],
                decision='PENDING_VISUAL_REVIEW'))
            print(s, len(a),len(sampled),flush=True)
    write_new(out/'screening_inventory.json',dict(sequences=inventory,source='local DETRAC-Images.zip; 25fps author specification',
        label_limitation='Sampled visible-roadway review cannot establish absence of hidden or sub-sample contacts. XML is tracking metadata only.'))
    print(out)


if __name__=='__main__':
    main()
