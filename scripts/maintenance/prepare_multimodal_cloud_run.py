"""Prepare byte-verified cloud capsule; never import a model or decode media locally."""
from __future__ import annotations
import ast
import argparse
import hashlib
import json
import io
import os
from pathlib import Path
import shutil
import tokenize
import zipfile


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--revision',default='v2',choices=['v2','v3','v4']);parser.add_argument('--mode',choices=['all','continuation'],default='all');args=parser.parse_args();revision=args.revision
    if args.mode=='continuation' and revision!='v4':raise ValueError('Continuation uses a distinct v4 capsule')
    root=Path(__file__).resolve().parents[2]
    stage=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/kaggle_full_pipeline_v079'
    prefix='continuation' if args.mode=='continuation' else 'main'
    bundle=stage/f'{prefix}_bundle_{revision}';upload=stage/f'{prefix}_upload_{revision}';kernel=stage/('main_kernel' if revision=='v2' else f'{prefix}_kernel_{revision}')
    for directory in [bundle,upload,kernel]:directory.mkdir(exist_ok=False)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    old=stage/'bundle'
    names=[p.relative_to(old).as_posix() for p in old.rglob('*.py')]
    names+=['scripts/maintenance/kaggle_multimodal_pipeline.py','tests/test_multimodal_temporal_heads.py','src/cloud_locked_finalization.py','scripts/maintenance/resume_multimodal_final.py','tests/test_multimodal_final_continuation.py']
    for name in sorted(set(names)):
        target=bundle/name;target.parent.mkdir(parents=True,exist_ok=True)
        if (root/name).is_file():shutil.copyfile(root/name,target)
        elif name.endswith('__init__.py'):target.write_bytes(b'')
        else:raise FileNotFoundError(name)
        ast.parse(target.read_text(encoding='utf-8'),filename=name)
    metadata=stage/'main_metadata'
    shutil.copyfile(root/'outputs/shared_evaluations/v073_kaggle_multimodal_training/config_execution.json',metadata/'training_config.json')
    for path in metadata.glob('*.json'):shutil.copyfile(path,bundle/path.name)
    if args.mode=='continuation':
        original=stage/'main_bundle_v2/scripts/maintenance/kaggle_multimodal_pipeline.py';old_text=original.read_text(encoding='utf-8');tree=ast.parse(old_text);contracts={}
        for function in tree.body:
            if isinstance(function,ast.FunctionDef) and function.name in ['sha','new_json','lines','get_checkpoints','predict','ensembles','score_profiles']:
                text=ast.get_source_segment(old_text,function);ignored={tokenize.COMMENT,tokenize.NL,tokenize.NEWLINE,tokenize.INDENT,tokenize.DEDENT,tokenize.ENDMARKER}
                tokens=[t.string for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type not in ignored]
                contracts[function.name]=hashlib.sha256(json.dumps(tokens,separators=(',',':')).encode()).hexdigest()
        (bundle/'continuation_function_contract.json').write_text(json.dumps(dict(original_pipeline_sha256=sha(original),function_token_sha256=contracts,normalization='Token text without comments/layout, portable across Python3.12/3.13'),indent=2),encoding='utf-8')
    shutil.copyfile(root/'outputs/research_planning/v036_parity_and_e4_preparation/e4a_requirements.txt',bundle/'requirements.txt')
    assets={'yolov8n.pt':(root/'yolov8n.pt','f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36'),
            'b0_clean_control.pt':(root/'outputs/baselines/01_b0_image_detection/v014_e4_clean_control/weights/best.pt','7caf2c19bb75c2d36e78d4de8886fc33e76af3819d8c488728c25e2e722c9929')}
    for name,(path,expected) in assets.items():
        if sha(path)!=expected:raise ValueError('Frozen asset SHA mismatch '+name)
        shutil.copyfile(path,bundle/name)
    expected={p.relative_to(bundle).as_posix():sha(p) for p in sorted(bundle.rglob('*')) if p.is_file()}
    with zipfile.ZipFile(upload/'bundle.zip','x',compression=zipfile.ZIP_STORED) as zipped:
        for name in expected:zipped.write(bundle/name,name)
    (upload/'dataset-metadata.json').write_text(json.dumps(dict(id='laqun0211/dacn-e4-multimodal-full-code-v079',title='DACN E4 multimodal full code v079',licenses=[dict(name='CC0-1.0')]),indent=2),encoding='utf-8')
    source='''import os,sys,json,zipfile,hashlib,subprocess,shutil
from pathlib import Path
expected=EXPECTED
work=Path('/tmp/multimodal_full_v079_REVISION');work.mkdir()
mounts=[Path('/kaggle/input/datasets/laqun0211/dacn-e4-multimodal-full-code-v079'),Path('/kaggle/input/dacn-e4-multimodal-full-code-v079')]
roots=[p for p in mounts if p.is_dir()]
if len(roots)!=1:raise RuntimeError('Expected one explicitly attached private code dataset, found '+repr(roots))
payload=roots[0];archives=list(payload.glob('bundle.zip'))
if len(archives)>1:raise RuntimeError('Ambiguous bundle')
for name,expected_sha in expected.items():
 target=work/name;target.parent.mkdir(exist_ok=True,parents=True)
 if archives:
  with zipfile.ZipFile(archives[0]) as zipped:target.write_bytes(zipped.read(name))
 else:
  candidate=payload/name
  if not candidate.is_file():raise RuntimeError('Missing '+name)
  shutil.copyfile(candidate,target)
 if hashlib.sha256(target.read_bytes()).hexdigest()!=expected_sha:raise RuntimeError('Input SHA '+name)
export=Path('/kaggle/working/results');export.mkdir()
print('CLOUD_CAPSULE_MATERIALIZED',len(expected),flush=True)
(export/'input_hashes.json').write_text(json.dumps(expected,indent=2))
with (export/'install.log').open('w') as log:subprocess.run([sys.executable,'-m','pip','install','-q','--no-deps','-r',str(work/'requirements.txt')],stdout=log,stderr=subprocess.STDOUT,check=True)
print('CLOUD_PINNED_REQUIREMENTS_READY',flush=True)
command=[sys.executable,'-u',str(work/'scripts/maintenance/kaggle_multimodal_pipeline.py'),'--config',str(work/'training_config.json'),'--development',str(work/'development_manifest.json'),'--protected-sources',str(work/'protected_sources.json'),'--final-manifest',str(work/'final_manifest.json'),'--pilot',str(work/'pilot_manifest.json'),'--legacy',str(work/'legacy_metrics.json'),'--out',str(export/'full')]
with (export/'pipeline.log').open('w') as log:
 process=subprocess.Popen(command,cwd=work,env={**os.environ,'PYTHONPATH':str(work),'CUBLAS_WORKSPACE_CONFIG':':4096:8','YOLO_CONFIG_DIR':'/tmp/multimodal_yolo_settings'},stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 for line in process.stdout:log.write(line);log.flush();print(line,end='',flush=True)
 if process.wait():raise RuntimeError('Remote full pipeline failed; preserve partial outputs')
'''.replace('EXPECTED',repr(expected)).replace('REVISION',revision)
    if args.mode=='continuation':
        source=source.replace("(export/'input_hashes.json')","(export/'resume_input_hashes.json')")
        original_command=next(line for line in source.splitlines() if line.startswith('command='))
        command="command=[sys.executable,'-u',str(work/'scripts/maintenance/resume_multimodal_final.py'),'--config',str(work/'training_config.json'),'--development',str(work/'development_manifest.json'),'--final-manifest',str(work/'final_manifest.json'),'--pilot',str(work/'pilot_manifest.json'),'--legacy',str(work/'legacy_metrics.json'),'--function-contract',str(work/'continuation_function_contract.json'),'--current-kernel','laqun0211/dacn-e4-multimodal-continuation-v079/1','--out',str(export/'full')]"
        source=source.replace(original_command,command)
    ast.parse(source)
    notebook=dict(cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=source.splitlines(keepends=True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.11')),nbformat=4,nbformat_minor=5)
    (kernel/'run.ipynb').write_text(json.dumps(notebook,indent=2),encoding='utf-8')
    meta=dict(id='laqun0211/dacn-e4-multimodal-full-v079',title='DACN E4 multimodal full v079',code_file='run.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_internet=True,dataset_sources=['laqun0211/dacn-e4-multimodal-full-code-v079','laqun0211/dacn-e4-v040-pilot','picekl/accident','laqun0211/dacn-e4-ua-source-v075'])
    if args.mode=='continuation':meta.update(id='laqun0211/dacn-e4-multimodal-continuation-v079',title='DACN E4 multimodal continuation v079',kernel_sources=['laqun0211/dacn-e4-multimodal-full-v079'])
    (kernel/'kernel-metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    evidence=root/f'outputs/system_evidence/v079_kaggle_full_pipeline/{prefix}_capsule_{revision}.json'
    with evidence.open('x',encoding='utf-8') as handle:json.dump(dict(status='PREPARED_NOT_SUBMITTED',files=expected,bundle_sha256=sha(upload/'bundle.zip'),notebook_sha256=sha(kernel/'run.ipynb'),local_operations='AST, metadata, byte copies/checksums and ZIP_STORED only. No decode/model/inference/fit.',remote_preflight='Unit+isolated import+4realvideos must pass before any full extraction or fitting.'),handle,indent=2)
    print(json.dumps(dict(upload=str(upload),kernel=str(kernel),files=len(expected),bytes=(upload/'bundle.zip').stat().st_size)))


if __name__=='__main__':main()
