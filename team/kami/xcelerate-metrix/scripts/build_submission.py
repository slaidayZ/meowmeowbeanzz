"""Portable case package, without environments, personal launchers or research caches."""
from pathlib import Path
import hashlib
import json
import re
import zipfile

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT.parent/'xcelerate-metrix-ready.zip'
FILES={}
for directory in ['src','tests','scripts','experiments','models','data/raw','references/original','submission','reports']:
    for file in (ROOT/directory).rglob('*'):
        if not file.is_file() or '__pycache__' in file.parts or file.suffix in ['.pyc','.zip']:continue
        relative=file.relative_to(ROOT).as_posix()
        if '/baseline_submission/' in relative or relative=='reports/dashboard.json':continue
        if relative.endswith('all_pair_predictions.csv.gz') or relative.endswith('new_candidates.csv.gz'):continue
        FILES[relative]=file.read_bytes()
for name in ['run.py','config.json','requirements.txt','requirements-baseline.txt','data/source_manifest.json']:
    FILES[name]=(ROOT/name).read_bytes()
readme=(ROOT/'README.md').read_text()
readme=re.sub(r'## Самый простой запуск на этом Mac.*?(?=## Структура)', '', readme, flags=re.S)
FILES['README.md']=readme.encode()
manifest={'project':'xcelerate-metrix','presentation_included':False,'entrypoint':'python run.py --stage all',
          'files':{name:hashlib.sha256(value).hexdigest() for name,value in sorted(FILES.items())}}
FILES['PACKAGE_MANIFEST.json']=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode()
with zipfile.ZipFile(DEST,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
    for name,value in sorted(FILES.items()):
        info=zipfile.ZipInfo('xcelerate-metrix/'+name,date_time=(2026,12,13,0,0,0))
        info.compress_type=zipfile.ZIP_DEFLATED
        info.external_attr=0o644<<16
        archive.writestr(info,value)
with zipfile.ZipFile(DEST) as archive:
    assert archive.testzip() is None
    for name,digest in manifest['files'].items():
        assert hashlib.sha256(archive.read('xcelerate-metrix/'+name)).hexdigest()==digest
print(json.dumps({'archive':str(DEST),'files':len(FILES),'bytes':DEST.stat().st_size,'manifest_checks_passed':True},ensure_ascii=False))
