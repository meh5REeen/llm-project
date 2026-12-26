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
**30M experiment · UR_RATIO% Urdu, EN_RATIO% English** · Keep this notebook private. Attach the private Kaggle_CPT dataset, enable Internet and select a GPU. Run all cells once in a fresh session. Colab users should put Kaggle_CPT.zip at the top level of My Drive and select a GPU runtime.

One GPU, 7,325 optimizer updates. Monitor 32,768 tokens per language every 250 steps. Wait for full validation and the ZIP after the last update.""","markdown")
add("""# Isolate the training stack from the host environment.
import sys, tempfile, subprocess, os
from pathlib import Path
sandbox=Path(tempfile.mkdtemp(prefix="cpt-"))
libs=sandbox/"libs"
subprocess.run([sys.executable,"-m","pip","install","-q","--no-deps","--target",str(libs),
                "transformers==4.48.3","tokenizers==0.21.4","peft==0.14.0","accelerate==1.3.0",
                "huggingface-hub==0.36.2","safetensors>=0.5.3,<1","regex","hf-xet"],check=True)
env=dict(os.environ,USE_TF="0",USE_FLAX="0",MPLBACKEND="Agg",
         PYTHONPATH=os.pathsep.join([str(libs),os.environ.get("PYTHONPATH","")]))""")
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
RATIO = 'RUN_RATIO'
BUDGET = 30_000_000
VAL_TOKENS = 32768
EVERY = 250
STOP_AFTER = None  # optional absolute optimizer step for a planned pause
RESUME = None  # path to your own resume.pt, never a third-party checkpoint
OUT = work / f'cpt_{RATIO}_{BUDGET}'
print(OUT)""")
add("### Training functions · no editing required","markdown")
add("source = r"+chr(39)*3+(here/"cpt.py").read_text()+chr(39)*3)
add("""import json, shutil
from IPython.display import display, Image
script=sandbox/"experiment.py"
args=(root.as_posix(),OUT.as_posix(),RATIO,BUDGET,VAL_TOKENS,EVERY,str(RESUME) if RESUME else None,STOP_AFTER)
script.write_text(source + chr(10) + "root,out,*opts="+repr(args)+chr(10)+"run(Path(root),Path(out),*opts)")
proc=subprocess.Popen([sys.executable,"-u",str(script)],env=env,stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT,text=True)
for line in proc.stdout:
    print(line,end="",flush=True)
if proc.wait():
    raise RuntimeError("Experiment stopped. Inspect the preceding log.")
archive=shutil.make_archive(str(OUT),"zip",OUT)
print("Download before ending the session",archive)
report=json.loads((OUT/"metrics.json").read_text())
print("Base",report["history"][0])
print("Last metrics",report["history"][-1])
print("Performance",report["timings"][-1])
display(Image(filename=str(OUT/"loss.png")))""")
add("""### Save and resume
On Kaggle save a private notebook version with outputs included, or download the run folder before leaving. Session files alone are temporary. To resume, attach the saved output as input and set RESUME to the path of your own resume.pt. Keep the same settings, increasing STOP_AFTER or setting it to None. On Colab the output folder is on Drive.

For experiments start each ratio from the unchanged base, with RESUME set to None. Use the same budget, validation sample and evaluation interval. Full validation runs automatically at completion. Only compare complete runs. Keep the test set offline.""","markdown")
folder=here/"notebooks"
folder.mkdir(exist_ok=True)
template=json.dumps(dict(cells=cells,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),nbformat=4,nbformat_minor=4),indent=1)
for number,ratio in enumerate(("70_30","75_25","80_20"),3):
    ur,en=ratio.split("_")
    notebook=template.replace("RUN_RATIO",ratio).replace("UR_RATIO",ur).replace("EN_RATIO",en)
    (folder/f"{number:02}_CPT_30M_{ratio}.ipynb").write_text(notebook+"\n")
