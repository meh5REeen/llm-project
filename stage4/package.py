from pathlib import Path
import hashlib,zipfile,json
here=Path(__file__).resolve().parent
base=here.parents[1]
manifest=json.loads((here.parent/'reports/stage1/manifest.json').read_text())
if __name__=='__main__':
    test=(base/'data/mixed_cpt/test.jsonl').read_bytes()
    assert hashlib.sha256(test).hexdigest()==manifest['mixed_cpt/test.jsonl']['sha256']
    with zipfile.ZipFile(base/'Stage4_Eval.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('stage4_test.jsonl',test)
        z.write(here/'prompts.jsonl','stage4_prompts.jsonl')
    with zipfile.ZipFile(base/'Stage3_CPT_80_20_adapter.zip') as src, zipfile.ZipFile(base/'Stage4_CPT.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ['adapter_config.json','adapter_model.safetensors']:
            z.writestr('stage4_cpt/'+name,src.read(name))
    for name in ['Stage4_Eval','Stage4_CPT']:
        with zipfile.ZipFile(base/(name+'.zip')) as z:
            assert z.testzip() is None
