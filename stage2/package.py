"""Build a private CPT-only upload. The test split stays offline."""
from pathlib import Path
import json, hashlib, zipfile, sys

repo = Path(__file__).resolve().parents[1]
data = Path(sys.argv[1])
manifest = json.loads((repo/'reports/stage1/manifest.json').read_text())
files = {f'cpt_{s}.jsonl':data/f'mixed_cpt/{s}.jsonl' for s in ('train','val')}
files.update({p.name:p for p in (data/'ratio_plans').glob('*.csv')})
assert len(files)==5
hashes = {}
with zipfile.ZipFile(sys.argv[2],'x',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    for name,path in files.items():
        with path.open('rb') as f:
            hashes[name] = hashlib.file_digest(f,'sha256').hexdigest()
        if name.endswith('jsonl'):
            assert hashes[name]==manifest['mixed_cpt/'+path.name]['sha256']
        z.write(path,name)
    z.writestr('stage2_hashes.json',json.dumps(hashes,sort_keys=True))
with zipfile.ZipFile(sys.argv[2]) as z:
    for name,expected in hashes.items():
        with z.open(name) as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==expected
print(hashes)
