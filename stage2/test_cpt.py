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
    cfg=dict(length=17,accum=2,lr=.001,every=2)
    args=(data,valid,root/"partial",cfg)
    baseline=fit(tiny(),data,valid,root/"full",cfg)
    fit(tiny(),*args,stop_after=2)
    resumed=fit(tiny(),*args,resume=root/"partial/resume.pt")
    assert baseline==resumed and len(resumed)==5
    a,b=[load_file(root/n/"adapter/adapter_model.safetensors") for n in ("full","partial")]
    assert a and all(torch.equal(a[k],b[k]) for k in a)
    assert any(t.abs().sum()>0 for k,t in a.items() if "lora_B" in k)
    print("PASS: identical resumed adapter, history and nonzero updates")
