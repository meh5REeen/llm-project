"""Reuse the tested runtime setup without rewriting notebooks 01–05."""
import json
from pathlib import Path
here=Path(__file__).resolve().parent
folder=here/'notebooks'
nb=json.loads((folder/'02_direct.ipynb').read_text())
def change(i,text):
    if i:
        compile(text,'cell','exec')
    nb['cells'][i]['source']=text.splitlines(True)
setup=''.join(nb['cells'][1]['source']).split('\n',1)[1]
change(0,"# 06 · Stop-token probe and decoding trial\nAttach only Stage4_Decoding.zip as a private dataset. Use a T4 and Internet. Run all once. Download stage4_stop_probe.zip. This uses 18 new development prompts and does not replace the benchmark.")
change(1,"job='stop_probe'\n"+setup)
change(2,"source=r"+chr(39)*3+(here/'decoding.py').read_text()+chr(39)*3)
change(3,''.join(nb['cells'][3]['source']).split("if job=='analysis':")[0])
(folder/'06_decoding.ipynb').write_text(json.dumps(nb,indent=1)+'\n')
