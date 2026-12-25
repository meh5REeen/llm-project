"""Regenerate the standalone Kaggle / Colab notebook."""
import json
from pathlib import Path
here=Path(__file__).parent
cells=[]
def add(text,kind='code'):
    cell=dict(cell_type=kind,metadata={},source=text.strip().splitlines(True))
    if kind=='code':
        cell.update(execution_count=None,outputs=[])
    cells.append(cell)

add("""# Stage 2 · Urdu–English continual pretraining
**First run** · Keep this notebook private. Attach the private Kaggle_CPT dataset, enable Internet and select a GPU. Run all cells once in a fresh session. Colab users should put Kaggle_CPT.zip at the top level of My Drive and select a GPU runtime.

The default is a five-update smoke test. Its small validation samples check the pipeline only. They cannot establish a language improvement.""","markdown")
add("""%pip install -q transformers==4.48.3 tokenizers==0.21.4 peft==0.14.0 accelerate==1.3.0""")
add("""from pathlib import Path
import zipfile, torch
if not torch.cuda.is_available():
    raise RuntimeError('Enable a GPU in the notebook settings')
print(torch.cuda.get_device_name(0))
kaggle = Path('/kaggle/input').is_dir()
if kaggle:
    inputs=Path('/kaggle/input')
    work=Path('/kaggle/working')
    matches=list(inputs.rglob('stage2_hashes.json'))
else:
    from google.colab import drive
    drive.mount('/content/drive')
    inputs=Path('/content/drive/MyDrive')
    work=inputs/'CPT_runs'
    matches=[]
if len(matches)==1:
    root=matches[0].parent
else:
    archives=list(inputs.rglob('Kaggle_CPT.zip')) if kaggle else [inputs/'Kaggle_CPT.zip']
    if len(archives)!=1 or not archives[0].is_file():
        raise RuntimeError('Attach one private Kaggle_CPT dataset or locate Kaggle_CPT.zip')
    root=Path('/kaggle/temp/cpt' if kaggle else '/content/cpt')
    root.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archives[0]) as z:
        z.extractall(root,members=['stage2_hashes.json','cpt_train.jsonl','cpt_val.jsonl','70_30.csv','75_25.csv','80_20.csv'])
print('Data',root,'Outputs',work)""")
add("""# Leave these defaults unchanged on the first run.
RATIO = '75_25'
BUDGET = 20400
VAL_TOKENS = 4096
EVERY = 5
STOP_AFTER = None  # optional absolute optimizer step for a planned pause
RESUME = None  # path to your own resume.pt, never a third-party checkpoint
OUT = work / f'cpt_{RATIO}_{BUDGET}'
print(OUT)""")
add("### Training functions · no editing required","markdown")
add((here/'cpt.py').read_text())
add("""history=run(root,OUT,RATIO,BUDGET,VAL_TOKENS,EVERY,RESUME,STOP_AFTER)
print('Last metrics',history[-1])
print('Save this folder before ending your session:',OUT)""")
add("""### Save and resume
On Kaggle save a private notebook version with outputs included, or download the run folder before leaving. Session files alone are temporary. To resume, attach the saved output as input and set RESUME to the path of your own resume.pt. Keep the same settings, increasing STOP_AFTER or setting it to None. On Colab the output folder is on Drive.

For experiments start each ratio from the unchanged base, with RESUME set to None. Use the same budget, validation sample and evaluation interval. Set VAL_TOKENS to None for full validation. Only compare complete runs. Keep the test set offline.""","markdown")
(here/'Kaggle_Colab_CPT.ipynb').write_text(json.dumps(dict(cells=cells,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),nbformat=4,nbformat_minor=4),indent=1))
