import tempfile
from cpt import *
from transformers import Qwen2Config,Qwen2ForCausalLM
from safetensors.torch import load_file

torch.set_num_threads(1)
def tiny():
    set_seed(4)
    return Qwen2ForCausalLM(Qwen2Config(vocab_size=64,hidden_size=32,intermediate_size=64,
        num_attention_heads=4,num_key_value_heads=2,num_hidden_layers=1))

with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    data=np.arange(100,dtype=np.int32)%60
    valid={"ur":data[:25],"en":data[25:50]}
    cfg=dict(microbatch=2,length=17,accum=2,lr=.001,every=2)
    args=(data,valid,root/"partial",cfg)
    baseline=fit(tiny(),data,valid,root/"full",cfg)
    fit(tiny(),*args,stop_after=2)
    resumed=fit(tiny(),*args,resume=root/"partial/resume.pt")
    assert baseline==resumed and len(resumed)==5
    a,b=[load_file(root/n/"adapter/adapter_model.safetensors") for n in ("full","partial")]
    assert a and all(torch.equal(a[k],b[k]) for k in a)
    assert any(t.abs().sum()>0 for k,t in a.items() if "lora_B" in k)
    print("PASS: identical resumed adapter, history and nonzero updates")

    report=json.loads((root/"partial/metrics.json").read_text())
    assert [r["step"] for r in report["timings"]]==[2,4]
    assert all(r["train_targets_s"]>=r["overall_targets_s"]>0 for r in report["timings"])
    for n in (2,17,18,32,33,34,63,64,65,66):
        assert np.array_equal(np.concatenate([b[:,1:].flatten() for b in batches(data[:n],17,2)]),data[1:n])
    print("PASS: timing, partial and complete batches")

    fit(tiny(),data,valid,root/"formal",cfg,full_valid=valid)
    scores=json.loads((root/"formal/full_validation.json").read_text())
    for k in ("ur_ppl","en_ppl"):
        assert scores["base"][k]==baseline[0][k]
        assert scores["final"][k]==baseline[-1][k]
    print("PASS: full validation matches original base and final model")

folder=Path(__file__).parent/"notebooks"
for number,ratio in enumerate(RATIOS,3):
    path=folder/f"{number:02}_CPT_30M_{ratio}.ipynb"
    cells=["".join(c["source"]) for c in json.loads(path.read_text())["cells"] if c["cell_type"]=="code"]
    for cell in cells:
        compile(cell,str(path),"exec")
    scope={"work":Path(".")}
    exec(cells[2],scope)
    exec(cells[3],scope)
    assert scope["source"]==Path(__file__).with_name("cpt.py").read_text()
    assert scope["RATIO"]==ratio and scope["BUDGET"]==30_000_000 and scope["RESUME"] is None
    normalized=[c.replace("RATIO = '"+ratio+"'","RATIO = 'ratio'") for c in cells]
    if number==3:
        reference=normalized
    assert normalized==reference
print("PASS: only the ratio differs between experiment code cells")
