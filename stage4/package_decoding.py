"""Create one private Kaggle input with the three exact adapters from the evaluated runs."""
from pathlib import Path
import hashlib, json, zipfile

here=Path(__file__).resolve().parent
reports=here.parent/'reports/stage4'
root=here.parents[1]
sources={'cpt':root/'Stage3_CPT_80_20_adapter.zip',
         'direct':root/'From teammate/direct_sft_adapter.zip',
         'cpt_sft':root/'From teammate/cpt_sft_adapter.zip'}
target=root/'Stage4_Decoding.zip'
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
    for name,path in sources.items():
        report=json.loads((reports/('direct.json' if name=='direct' else 'adapted.json')).read_text())
        with zipfile.ZipFile(path) as src:
            weights=src.read('adapter_model.safetensors')
            assert hashlib.sha256(weights).hexdigest()==report[name]['config']['adapter_hashes'][-1]
            z.writestr(f'{name}/adapter_model.safetensors',weights)
            z.writestr(f'{name}/adapter_config.json',src.read('adapter_config.json'))
with zipfile.ZipFile(target) as z:
    assert len(z.namelist())==6 and z.testzip() is None
print(target)
