"""Single-GPU, resumable Qwen2.5 base continual pretraining."""
import csv, hashlib, json, math, os, random, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict

BASE = "Qwen/Qwen2.5-0.5B"
RATIOS = ("70_30","75_25","80_20")
SEED = 42


def verify(root):
    hashes = json.loads((root/"stage2_hashes.json").read_text())
    for name in ["cpt_train.jsonl","cpt_val.jsonl",*(r+".csv" for r in RATIOS)]:
        h = hashlib.sha256()
        with (root/name).open("rb") as f:
            for block in iter(lambda: f.read(2**20), b""):
                h.update(block)
        if h.hexdigest()!=hashes[name]:
            raise ValueError("Damaged input: "+name)
    return hashes


def allocation(root, ratio, budget):
    if ratio not in RATIOS or not 0<budget<=100_000_000 or budget%100:
        raise ValueError("Use a supplied ratio and a multiple of 100 up to 100M tokens")
    en = int(ratio[-2:])*budget//100
    left = {"en":en,"ur":budget-en}
    selected = {}
    with (root/(ratio+".csv")).open() as f:
        for row in csv.DictReader(f):
            i,lang = int(row["train_line"]),row["language"]
            take = min(left[lang],int(row["tokens_including_eos"]))
            if take:
                if i in selected:
                    raise ValueError("Repeated plan line")
                selected[i]=(lang,take)
                left[lang]-=take
            if not any(left.values()):
                return selected
    raise ValueError("Plan too short")


def encode(rows, tok, limit):
    result=np.empty(limit,dtype=np.int32)
    cursor=0
    for i in range(0,len(rows),64):
        batch=rows[i:i+64]
        ids=tok([r["text"] for r,n in batch],add_special_tokens=False,verbose=False)["input_ids"]
        for (r,n),seq in zip(batch,ids):
            if len(seq)+1!=r["tokens"] or not 1<=n<=r["tokens"]:
                raise ValueError("Tokenizer mismatch")
            n=min(n,limit-cursor)
            result[cursor:cursor+n-1]=seq[:n-1]
            result[cursor+n-1]=tok.eos_token_id
            cursor+=n
            if cursor==limit:
                return result
    raise ValueError("Insufficient text")


def prepare(root,tok,ratio,budget,val_tokens):
    selected=allocation(root,ratio,budget)
    rows=[]
    with (root/"cpt_train.jsonl").open("rb") as f:
        for i,line in enumerate(f,1):
            if i in selected:
                r=json.loads(line)
                lang,n=selected.pop(i)
                if r["language"]!=lang:
                    raise ValueError("Wrong data version")
                rows.append((r,n))
                if not selected:
                    break
    random.Random(SEED).shuffle(rows)
    train=encode(rows,tok,budget)
    del rows
    with (root/"cpt_val.jsonl").open() as f:
        val=list(map(json.loads,f))
    random.Random(SEED).shuffle(val)
    valid={}
    for lang in ("ur","en"):
        rows=[(r,r["tokens"]) for r in val if r["language"]==lang]
        valid[lang]=encode(rows,tok,min(val_tokens or math.inf,sum(n for r,n in rows)))
    return train,valid


def blocks(data,length):
    # One context token overlaps so every target after the first is scored once.
    for start in range(0,len(data)-1,length-1):
        yield data[start:start+length]


@torch.no_grad()
def evaluate(model,valid,length):
    model.eval()
    scores={}
    for lang,arr in valid.items():
        loss=0.
        for block in blocks(arr,length):
            x=torch.as_tensor(block,dtype=torch.long,device=model.device)[None,:]
            loss+=float(model(input_ids=x,labels=x).loss)*(x.size(1)-1)
        mean=loss/(len(arr)-1)
        if not math.isfinite(mean):
            raise ValueError("Non-finite validation loss")
        scores[lang+"_loss"]=mean
        scores[lang+"_ppl"]=math.exp(mean)
    return scores


def fit(base,train,valid,out,config,resume=None,stop_after=None):
    out.mkdir(parents=True,exist_ok=True)
    path=out/"resume.pt"
    if path.exists() and resume is None:
        raise FileExistsError("Choose resume.pt or a fresh output directory")
    set_seed(SEED)
    base.config.use_cache=False
    length=config["length"]
    accum=config["accum"]
    gpu=base.device.type=="cuda"
    if gpu:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    history=[]
    if not resume:
        history=[dict(step=0,**evaluate(base,valid,length))]
        print("Base",history[0],flush=True)
    model=get_peft_model(base,LoraConfig(task_type="CAUSAL_LM",r=16,lora_alpha=32,
        lora_dropout=0.,target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
    params=[p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data=p.data.float()
    optimizer=torch.optim.AdamW(params,lr=config["lr"],weight_decay=.01)
    scaler=torch.cuda.amp.GradScaler(enabled=gpu,init_scale=1024)
    total=math.ceil((len(train)-1)/((length-1)*accum))
    step=0
    if resume:
        state=torch.load(resume,map_location="cpu",weights_only=True)
        if state["config"]!=config:
            raise ValueError("Resume settings or dataset differ")
        set_peft_model_state_dict(model,state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        step,history=state["step"],state["history"]
    started=time.monotonic()
    initial_step=step
    while step<total:
        start=step*accum*(length-1)
        chunk=train[start:start+accum*(length-1)+1]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        value=0.
        for block in blocks(chunk,length):
            x=torch.as_tensor(block,dtype=torch.long,device=model.device)[None,:]
            with torch.autocast("cuda",dtype=torch.float16,enabled=gpu):
                loss=model(input_ids=x,labels=x).loss*((len(block)-1)/(len(chunk)-1))
            value+=float(loss.detach())
            scaler.scale(loss).backward()
        if not math.isfinite(value):
            raise FloatingPointError("Non-finite training loss")
        scale=scaler.get_scale()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=not gpu)
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale()<scale:
            if scaler.get_scale()<1e-5:
                raise FloatingPointError("Repeated gradient overflow")
            continue
        step+=1
        record=dict(step=step,train_loss=value)
        history.append(record)
        if step%config["every"]==0 or step==total or step==stop_after:
            record.update(evaluate(model,valid,length))
            elapsed=time.monotonic()-started
            rate=(start+len(chunk)-1-initial_step*accum*(length-1))/elapsed
            print(f"{step}/{total} · {rate:.0f} targets/s including validation",record,flush=True)
            torch.save(dict(config=config,step=step,history=history,adapter=get_peft_model_state_dict(model),
                            optimizer=optimizer.state_dict(),scaler=scaler.state_dict()),out/"pending.tmp")
            os.replace(out/"pending.tmp",path)
            (out/"metrics.json").write_text(json.dumps(dict(config=config,history=history),indent=2))
            if step==stop_after and step<total:
                return history
    model.save_pretrained(out/"adapter",safe_serialization=True)
    return history


def run(root,out,ratio="75_25",budget=20400,val_tokens=4096,every=5,resume=None,stop_after=None):
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU first")
    hashes=verify(root)
    tok=AutoTokenizer.from_pretrained(BASE)
    train,valid=prepare(root,tok,ratio,budget,val_tokens)
    model=AutoModelForCausalLM.from_pretrained(BASE,torch_dtype=torch.float16).to("cuda:0")
    cfg=dict(model=BASE,revision=model.config._commit_hash,seed=SEED,ratio=ratio,budget=budget,
             length=513,accum=8,lr=1e-4,every=every,validation={k:len(v) for k,v in valid.items()},inputs=hashes)
    print(torch.cuda.get_device_name(),cfg)
    history=fit(model,train,valid,out,cfg,resume,stop_after)
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4))
    for key in ("train_loss","ur_loss","en_loss"):
        pairs=[(r["step"],r[key]) for r in history if key in r]
        if pairs:
            ax.plot(*zip(*pairs),label=key,marker=".")
    ax.set(xlabel="Optimizer step",ylabel="Next-token loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/"loss.png")
    plt.show()
    return history
