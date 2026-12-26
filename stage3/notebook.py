"""Regenerate stage3/notebooks/03_sft.ipynb from sft.py. Run: python stage3/notebook.py"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def cell(kind, text):
    c = dict(cell_type=kind, metadata={}, source=text.strip("\n").splitlines(keepends=True))
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


INTRO = """
# Stage 3 · Supervised fine-tuning (LoRA, ChatML)
Kaggle: keep the notebook and dataset **private**, attach the SFT dataset (train.jsonl and val.jsonl), pick **GPU T4**, turn Internet on, then use **Save Version > Save & Run All** so outputs persist.
Colab: select a T4 GPU and put a `sft_final` folder (or `sft_final.zip`) at the top of My Drive.

The test split is never opened. A smoke test runs first and the full run starts only if it passes.
"""

SETUP = """
import sys, tempfile, subprocess, os, json, shutil, zipfile
from pathlib import Path
sandbox = Path(tempfile.mkdtemp(prefix="sft-"))
libs = sandbox / "libs"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(libs),
                "transformers==4.48.3", "tokenizers==0.21.4", "peft==0.14.0", "accelerate==1.3.0",
                "huggingface-hub==0.36.2", "safetensors>=0.5.3,<1", "regex", "hf-xet"], check=True)
env = dict(os.environ, USE_TF="0", USE_FLAX="0", MPLBACKEND="Agg", CUDA_VISIBLE_DEVICES="0",
           PYTHONPATH=os.pathsep.join([str(libs), os.environ.get("PYTHONPATH", "")]))
"""

PATHS = """
import torch
if not torch.cuda.is_available():
    raise RuntimeError("Enable a GPU in the notebook settings")
print(torch.cuda.get_device_name(0))
if Path("/kaggle/input").is_dir():
    found = [p.parent for p in Path("/kaggle/input").rglob("train.jsonl") if (p.parent / "val.jsonl").is_file()]
    if len(found) != 1:
        raise RuntimeError(f"Attach exactly one SFT dataset, found {found}")
    DATA, WORK = found[0], Path("/kaggle/working")
else:
    from google.colab import drive
    drive.mount("/content/drive")
    mine = Path("/content/drive/MyDrive")
    DATA, WORK = mine / "sft_final", mine / "SFT_runs"
    if not (DATA / "train.jsonl").is_file():
        DATA = Path("/content/sft_final")
        with zipfile.ZipFile(mine / "sft_final.zip") as z:
            for name in z.namelist():
                base = name.rsplit("/", 1)[-1]
                if base in ("train.jsonl", "val.jsonl"):
                    DATA.mkdir(exist_ok=True)
                    (DATA / base).write_bytes(z.read(name))
print("Data", DATA, "Outputs", WORK)
"""

CONFIG = """
# Direct SFT: leave CPT_ADAPTER as None.
# Later CPT + SFT: attach the Stage 2 output and set the folder holding adapter_config.json.
# Change nothing else, so the two runs stay comparable.
CPT_ADAPTER = None
CONFIG = dict(cpt_adapter=CPT_ADAPTER, epochs=2, max_batch_tokens=4096)  # other defaults are in sft.py
RESUME = None      # path to your own resume.pt from an earlier session
MAX_HOURS = 10.5   # saves and pauses before the session limit
OUT = WORK / ("sft_cpt" if CPT_ADAPTER else "sft_direct")
"""

LAUNCH = """
script_dir = sandbox / "code"
script_dir.mkdir(exist_ok=True)
(script_dir / "sft.py").write_text(source, encoding="utf-8")

def launch(out, config, **options):
    code = ("import sys,json; sys.path.insert(0,sys.argv[1]); import sft; "
            "a=json.loads(sys.argv[2]); sft.run(**a)")
    args = json.dumps(dict(data_dir=str(DATA), out=str(out), config=config, **options))
    proc = subprocess.Popen([sys.executable, "-u", "-c", code, str(script_dir), args], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait():
        raise RuntimeError("Run stopped. Inspect the log above.")
"""

SMOKE = """
# Smoke test: 96 train / 32 val examples, 12 updates, with a pause and resume halfway.
smoke = WORK / ("smoke_cpt" if CPT_ADAPTER else "smoke_direct")
shutil.rmtree(smoke, ignore_errors=True)
small = dict(CONFIG, limit_train=96, limit_val=32, epochs=1, examples_per_step=8, eval_every=6)
launch(smoke, small, stop_after=6)
launch(smoke, small, resume=str(smoke / "resume.pt"))
assert (smoke / "adapter" / "adapter_model.safetensors").is_file()
print("SMOKE TEST PASSED")
"""

FULL = """
launch(OUT, CONFIG, resume=str(RESUME) if RESUME else None, max_hours=MAX_HOURS)
"""

RESULTS = """
from IPython.display import display, Image
for name in ("loss.png", "perplexity.png"):
    display(Image(filename=str(OUT / name)))
if (OUT / "samples.json").is_file():
    for s in json.loads((OUT / "samples.json").read_text(encoding="utf-8")):
        print(f"[{s['language']}] {s['prompt'][:300]}\\nBEFORE: {s['before'][:300]}\\nAFTER:  {s['after'][:300]}\\n")
    bundle = WORK / (OUT.name + "_results")
    with zipfile.ZipFile(str(bundle) + ".zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in OUT.rglob("*"):
            if p.is_file() and p.name not in ("resume.pt", "pending.tmp"):
                z.write(p, p.relative_to(OUT))
    print("Download", str(bundle) + ".zip")
else:
    print("Run paused. Set RESUME to", OUT / "resume.pt")
"""


def build():
    source = (HERE / "sft.py").read_text(encoding="utf-8")
    assert "\'\'\'" not in source
    cells = [cell("markdown", INTRO), cell("code", SETUP), cell("code", PATHS), cell("code", CONFIG),
             cell("markdown", "### Training code · no editing required"),
             cell("code", "source = r'''" + source + "'''"),
             cell("code", LAUNCH), cell("code", SMOKE), cell("code", FULL), cell("code", RESULTS)]
    meta = dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                language_info=dict(name="python"), accelerator="GPU")
    path = HERE / "notebooks" / "03_sft.ipynb"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(dict(cells=cells, metadata=meta, nbformat=4, nbformat_minor=4),
                               ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    print(build())
