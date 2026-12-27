"""Regenerate five standalone Kaggle and Colab notebooks."""
from pathlib import Path
import json
here=Path(__file__).parent
jobs=[
 ('baselines','Base and official Instruct','Stage4_Eval.zip'),
 ('direct','Direct SFT','Stage4_Eval.zip and the direct SFT best adapter'),
 ('adapted','CPT and CPT + SFT','Stage4_Eval.zip, Stage4_CPT.zip and the CPT + SFT best SFT adapter'),
 ('judge','Blind bilingual judging','Stage4_Eval.zip and the three result ZIPs from 01–03'),
 ('analysis','Comparison and error review','Only the result ZIP from 04')]
setup="""from pathlib import Path
import os, sys, tempfile, subprocess, zipfile
scratch=Path(tempfile.mkdtemp(prefix='stage4_'))
kaggle=Path('/kaggle/input').is_dir()
if kaggle:
    inputs, work=Path('/kaggle/input'), Path('/kaggle/working')
else:
    from google.colab import drive
    drive.mount('/content/drive')
    inputs=Path('/content/drive/MyDrive/Stage4')/job
    work=Path('/content/drive/MyDrive/Stage4Results')
if not inputs.is_dir():
    raise FileNotFoundError(inputs)
out=work/('stage4_'+job)
# Accept unpacked Kaggle datasets or individual ZIP files.
root=scratch/'inputs'
root.mkdir()
names={'stage4_test.jsonl','stage4_prompts.jsonl','adapter_config.json','adapter_model.safetensors','judgments.json'}
def wanted(p):
    return p.name in names or p.name.endswith('_eval.json')
for i,p in enumerate(inputs.rglob('*')):
    if p.is_file() and wanted(p):
        # Give matching adapter files the same directory.
        dest=root/str(p.parent.relative_to(inputs))/p.name
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.symlink_to(p)
    elif p.is_file() and p.suffix.lower()=='.zip':
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                if wanted(Path(n)) and '__MACOSX' not in n:
                    z.extract(n,root/('zip'+str(i)))
print('Inputs:',[str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()])
print('Output:',out)
env=dict(os.environ,USE_TF='0',USE_FLAX='0',MPLBACKEND='Agg',HF_HUB_DISABLE_XET='1')
if job!='analysis':
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Enable a GPU before starting')
    libs=scratch/'libs'
    packages=['transformers==4.48.3','peft==0.14.0','tokenizers==0.21.4','accelerate==1.3.0','huggingface-hub==0.36.2','safetensors>=0.5.3,<1','regex']
    if job=='judge':
        packages.append('bitsandbytes>=0.48,<0.50')
    subprocess.run([sys.executable,'-m','pip','install','-q','--no-deps','--target',str(libs),*packages],check=True)
    env['PYTHONPATH']=os.pathsep.join([str(libs),env.get('PYTHONPATH','')])"""
run="""script=scratch/'stage4.py'
script.write_text(source)
proc=subprocess.Popen([sys.executable,'-u',str(script),job,str(root),str(out)],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
for line in proc.stdout:
    print(line,end='',flush=True)
if proc.wait():
    raise RuntimeError('Read the preceding log. No complete archive was produced.')
if job=='analysis':
    from IPython.display import display, Image
    display(Image(filename=str(out/'comparison.png')))
print('Keep this ZIP private:',str(out)+'.zip')"""
for i,(job,title,files) in enumerate(jobs,1):
    cells=[]
    def add(s,kind='code'):
        c=dict(cell_type=kind,metadata={},source=s.splitlines(True))
        if kind=='code':
            c.update(outputs=[],execution_count=None)
        cells.append(c)
    add(f'# Stage 4 · {i:02} · {title}\nAttach {files}. Use a fresh private session. '+('CPU only.' if i==5 else 'Enable Internet and a T4 GPU.')+f' Colab reads My Drive/Stage4/{job}/. Run all once. Download stage4_{job}.zip.','markdown')
    add(f'job={job!r}\n'+setup)
    add("source=r"+chr(39)*3+(here/'evaluate.py').read_text()+chr(39)*3)
    add(run)
    obj=dict(nbformat=4,nbformat_minor=4,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),cells=cells)
    for c in cells[1:]:
        compile(''.join(c['source']),'cell','exec')
    (here/'notebooks'/f'{i:02}_{job}.ipynb').write_text(json.dumps(obj,indent=1)+'\n')
