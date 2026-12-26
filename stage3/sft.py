"""Single-GPU, resumable LoRA SFT for Qwen2.5-0.5B (from the base model or a CPT adapter).

Only train.jsonl and val.jsonl are ever opened. The test split is reserved for Stage 4.
"""
import csv, hashlib, json, math, os, random, time
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from peft import (LoraConfig, PeftConfig, PeftModel, get_peft_model,
                  get_peft_model_state_dict, set_peft_model_state_dict)

BASE = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"  # same pin as Stage 2
# From reports/stage1/manifest.json
SHA256 = {
    "train": "597197da232dc00f18ad3ba88339847ae858dda2cece5be15c85c26844feba22",
    "val": "e0fdfeedbe3a3a16bd6d17c29d9f6f5fc18c293ac3bbfbf9f91ae79057973071",
}
LANGS = ("ur", "en")
IM_START, IM_END = "<|im_start|>", "<|im_end|>"
CHAT_TEMPLATE = (
    "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' }}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)

DEFAULTS = dict(
    cpt_adapter=None,        # folder with a Stage 2 adapter; None = direct SFT
    seed=42, epochs=2, max_length=2048,
    examples_per_step=32,    # examples per optimizer update
    max_batch_tokens=4096,   # padded tokens per forward pass; lower this on CUDA OOM
    lr=2e-4, weight_decay=0.01, warmup_fraction=0.05,
    lora_r=16, lora_alpha=32, lora_dropout=0.05,
    eval_every=250, limit_train=None, limit_val=None, verify_hashes=True,
)
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def load_split(root, split, limit=None, verify=True):
    path = Path(root) / (split + ".jsonl")
    digest = file_hash(path)
    if verify and digest != SHA256[split]:
        raise ValueError(f"{path} is not the released {split} split (use data/sft/final)")
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if limit:  # equal numbers per language
        rows = [r for lang in LANGS for r in [x for x in rows if x["candidate_language"] == lang][:limit // 2]]
    return rows, digest


def encode_example(row, tok, max_length):
    """ChatML ids and labels. Only the assistant reply and its <|im_end|> are labelled."""
    messages = row["messages"]
    if [m["role"] for m in messages] != ["user", "assistant"]:
        raise ValueError("Expected one user and one assistant message")
    prompt, reply = (m["content"] for m in messages)
    if "<|im_" in prompt + reply:
        return None, "special_token_in_text"

    def ids(text):
        return tok(text, add_special_tokens=False, verbose=False)["input_ids"]

    end = tok.convert_tokens_to_ids(IM_END)
    head = ids(f"{IM_START}user\n{prompt}{IM_END}\n{IM_START}assistant\n")
    answer = ids(reply) + [end]
    newline = ids("\n")
    if len(head) + len(answer) + len(newline) > max_length:
        return None, "too_long"  # dropped, never silently truncated
    return dict(input_ids=head + answer + newline,
                labels=[-100] * len(head) + answer + [-100] * len(newline),
                lang=row["candidate_language"]), None


def encode_split(rows, tok, max_length):
    examples, report = [], dict(read=len(rows), kept={l: 0 for l in LANGS}, dropped={},
                                supervised_tokens={l: 0 for l in LANGS})
    for row in rows:
        example, reason = encode_example(row, tok, max_length)
        if reason:
            key = f"{row['candidate_language']}/{reason}"
            report["dropped"][key] = report["dropped"].get(key, 0) + 1
            continue
        examples.append(example)
        report["kept"][example["lang"]] += 1
        report["supervised_tokens"][example["lang"]] += sum(x != -100 for x in example["labels"])
    if not examples:
        raise ValueError("No usable examples")
    return examples, report


def pack(examples, max_tokens):
    """Group similar lengths so padded size stays within max_tokens."""
    group = []
    for e in sorted(examples, key=lambda e: -len(e["input_ids"])):
        if group and (len(group) + 1) * len(group[0]["input_ids"]) > max_tokens:
            yield group
            group = []
        group.append(e)
    if group:
        yield group


def loss_sum(model, batch, pad):
    """Summed cross entropy over supervised tokens. The LM head runs only where needed."""
    device = next(model.parameters()).device
    width = max(len(e["input_ids"]) for e in batch)

    def padded(key, value):
        return torch.tensor([e[key] + [value] * (width - len(e[key])) for e in batch], device=device)

    ids, labels = padded("input_ids", pad), padded("labels", -100)
    mask = torch.tensor([[1] * len(e["input_ids"]) + [0] * (width - len(e["input_ids"])) for e in batch], device=device)
    causal = model.get_base_model()
    hidden = causal.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    targets = labels[:, 1:]
    keep = targets != -100
    logits = causal.lm_head(hidden[:, :-1][keep])
    return F.cross_entropy(logits.float(), targets[keep], reduction="sum"), int(keep.sum())


@torch.no_grad()
def evaluate(model, examples, cfg, pad, amp):
    model.eval()
    totals = {l: [0.0, 0] for l in LANGS}
    for lang in LANGS:
        for batch in pack([e for e in examples if e["lang"] == lang], cfg["max_batch_tokens"]):
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                total, n = loss_sum(model, batch, pad)
            totals[lang][0] += float(total)
            totals[lang][1] += n
    scores = {}
    for lang, (total, n) in totals.items():
        if n:
            scores[lang + "_loss"] = total / n
    scores["val_loss"] = sum(scores.values()) / len(scores)  # languages weighted equally
    if not math.isfinite(scores["val_loss"]):
        raise FloatingPointError("Non-finite validation loss")
    scores.update({l + "_ppl": math.exp(scores[l + "_loss"]) for l in LANGS if l + "_loss" in scores})
    return scores


@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens=128):
    model.eval()
    device = next(model.parameters()).device
    out = []
    for p in prompts:
        ids = tok(f"{IM_START}user\n{p}{IM_END}\n{IM_START}assistant\n", add_special_tokens=False,
                  return_tensors="pt", truncation=True, max_length=1024)["input_ids"].to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            y = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                               do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id,
                               eos_token_id=tok.convert_tokens_to_ids(IM_END))
        out.append(tok.decode(y[0, ids.size(1):], skip_special_tokens=True))
    return out


def load_start_model(cfg, device):
    """Untouched base, or base with the CPT adapter merged in. Returned without any LoRA."""
    model = AutoModelForCausalLM.from_pretrained(BASE, revision=REVISION, torch_dtype=torch.float32)
    if cfg["cpt_adapter"]:
        path = Path(cfg["cpt_adapter"])
        parent = PeftConfig.from_pretrained(path).base_model_name_or_path
        if parent != BASE:
            raise ValueError(f"CPT adapter was trained on {parent}, expected {BASE}")
        model = PeftModel.from_pretrained(model, path).merge_and_unload()
    if device == "cuda":
        model = model.half()
    return model.to(device)


def plot(history, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name, keys, label in (("loss.png", ("train_loss", "val_loss", "ur_loss", "en_loss"), "Assistant-token loss"),
                              ("perplexity.png", ("ur_ppl", "en_ppl"), "Assistant-token perplexity")):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for key in keys:
            pairs = [(r["step"], r[key]) for r in history if key in r]
            if pairs:
                ax.plot(*zip(*pairs), label=key, marker=None if key == "train_loss" else ".",
                        alpha=0.5 if key == "train_loss" else 1)
        ax.set(xlabel="Optimizer step", ylabel=label)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / name, dpi=150)
        plt.close(fig)


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def run(data_dir, out, config=None, resume=None, stop_after=None, max_hours=None, tokenizer=None, model=None):
    """tokenizer and model are injectable for offline tests."""
    unknown = set(config or {}) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown settings: {unknown}")
    cfg = {**DEFAULTS, **(config or {})}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and model is None:
        raise RuntimeError("Enable a GPU first")
    amp = device == "cuda"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "resume.pt"
    if state_path.exists() and resume is None:
        raise FileExistsError(f"Set resume={state_path} or choose a fresh output folder")
    started = time.monotonic()

    tok = tokenizer or AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    for token in (IM_START, IM_END):
        if len(tok(token, add_special_tokens=False)["input_ids"]) != 1:
            raise ValueError(token + " is not a single token")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.chat_template = CHAT_TEMPLATE
    pad = tok.pad_token_id

    train_rows, train_hash = load_split(data_dir, "train", cfg["limit_train"], cfg["verify_hashes"])
    val_rows, val_hash = load_split(data_dir, "val", cfg["limit_val"], cfg["verify_hashes"])
    print("Tokenizing", len(train_rows), "train and", len(val_rows), "val examples", flush=True)
    train, train_report = encode_split(train_rows, tok, cfg["max_length"])
    val, val_report = encode_split(val_rows, tok, cfg["max_length"])
    dump(out / "data_report.json", dict(train=train_report, val=val_report))
    print("Train", train_report, "\nVal", val_report, flush=True)
    first = train[0]
    print("Mask check, supervised text:", repr(tok.decode([x for x in first["labels"] if x != -100])[:200]))

    fingerprint = {k: v for k, v in cfg.items() if k != "cpt_adapter"}
    fingerprint.update(model=BASE, revision=REVISION, train_sha256=train_hash, val_sha256=val_hash,
                       cpt_sha256=file_hash(Path(cfg["cpt_adapter"]) / "adapter_model.safetensors")
                       if cfg["cpt_adapter"] else None)

    set_seed(cfg["seed"])
    base = model or load_start_model(cfg, device)
    base.config.use_cache = False
    set_seed(cfg["seed"])  # identical LoRA initialisation for direct and CPT runs
    model = get_peft_model(base, LoraConfig(
        task_type="CAUSAL_LM", r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"], target_modules=TARGETS))
    model.peft_config["default"].base_model_name_or_path = BASE
    if amp:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()

    per_step = cfg["examples_per_step"]
    per_epoch = math.ceil(len(train) / per_step)
    total = per_epoch * cfg["epochs"]
    warmup = max(1, int(total * cfg["warmup_fraction"]))
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warmup if s < warmup
        else 0.5 * (1 + math.cos(math.pi * min(1, (s - warmup) / max(1, total - warmup)))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=1024)

    # Fixed qualitative prompts: the three lowest uids per language
    keyed = sorted(val_rows, key=lambda r: r.get("uid", ""))
    chosen = [r for l in LANGS for r in [x for x in keyed if x["candidate_language"] == l][:3]]
    prompts = [r["messages"][0]["content"] for r in chosen]

    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["fingerprint"] != fingerprint:
            raise ValueError("Resume settings or data differ")
        set_peft_model_state_dict(model, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        scaler.load_state_dict(state["scaler"])
        step, history, best, best_state = state["step"], state["history"], state["best"], state["best_adapter"]
        samples, spent = state["samples"], state["seconds"]
    else:
        step, spent = 0, 0.0
        history = [dict(step=0, **evaluate(model, val, cfg, pad, amp))]  # LoRA starts as a no-op
        print("Before SFT", history[0], flush=True)
        best, best_state = history[0]["val_loss"], None
        samples = [dict(language=r["candidate_language"], prompt=p, reference=r["messages"][1]["content"], before=g)
                   for r, p, g in zip(chosen, prompts, generate(model, tok, prompts))]
    dump(out / "run_config.json", dict(fingerprint, cpt_adapter=cfg["cpt_adapter"], total_steps=total,
                                       torch=torch.__version__,
                                       gpu=torch.cuda.get_device_name() if amp else None))
    print(f"{total} optimizer steps ({per_epoch} per epoch)", flush=True)

    def snapshot():
        return {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model, save_embedding_layers=False).items()}

    def save(seconds):
        torch.save(dict(fingerprint=fingerprint, step=step, history=history, best=best, best_adapter=best_state,
                        samples=samples, seconds=seconds, adapter=snapshot(), optimizer=optimizer.state_dict(),
                        schedule=schedule.state_dict(), scaler=scaler.state_dict()), out / "pending.tmp")
        os.replace(out / "pending.tmp", state_path)
        dump(out / "metrics.json", dict(history=history, train_seconds=seconds))
        fields = sorted({k for r in history for k in r})
        with (out / "history.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            writer.writerows(history)
        plot(history, out)

    order, epoch_loaded, tick, train_seconds, overflows = None, None, time.monotonic(), spent, 0
    first_step = step
    while step < total:
        epoch, position = divmod(step, per_epoch)
        if epoch != epoch_loaded:
            order = list(range(len(train)))
            random.Random(cfg["seed"] + epoch).shuffle(order)
            epoch_loaded = epoch
        group = [train[i] for i in order[position * per_step:(position + 1) * per_step]]
        count = sum(x != -100 for e in group for x in e["labels"][1:])
        model.train()
        optimizer.zero_grad(set_to_none=True)
        value = 0.0
        for batch in pack(group, cfg["max_batch_tokens"]):
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                summed, _ = loss_sum(model, batch, pad)
            loss = summed / count  # token-weighted over the whole update
            value += float(loss.detach())
            scaler.scale(loss).backward()
        if not math.isfinite(value):
            raise FloatingPointError("Non-finite training loss")
        scale = scaler.get_scale()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < scale:  # fp16 overflow: retry this update at a lower scale
            overflows += 1
            if overflows > 20:
                raise FloatingPointError("Repeated gradient overflow")
            continue
        overflows = 0
        lr = schedule.get_last_lr()[0]
        schedule.step()
        step += 1
        record = dict(step=step, epoch=step / per_epoch, train_loss=value, lr=lr)
        history.append(record)
        if step % 10 == 0 or step == 1:
            left = (time.monotonic() - tick) / (step - first_step) * (total - step) / 3600
            print(f"Step {step}/{total} · loss {value:.4f} · about {left:.1f} h left", flush=True)
        late = max_hours is not None and time.monotonic() - started > max_hours * 3600
        if step % cfg["eval_every"] == 0 or step in (total, stop_after) or step % per_epoch == 0 or late:
            record.update(evaluate(model, val, cfg, pad, amp))
            if record["val_loss"] < best:
                best, best_state = record["val_loss"], snapshot()
            train_seconds = spent + time.monotonic() - tick
            save(train_seconds)
            print(record, flush=True)
            if step < total and (step == stop_after or late):
                print("Paused. Resume from", state_path, flush=True)
                return dict(finished=False, step=step, history=history)

    final = snapshot()
    model.save_pretrained(out / "adapter_final", safe_serialization=True, save_embedding_layers=False)
    if best_state is not None:
        set_peft_model_state_dict(model, best_state)
    else:
        print("WARNING: validation loss never improved on the starting model", flush=True)
        set_peft_model_state_dict(model, final)
    model.save_pretrained(out / "adapter", safe_serialization=True, save_embedding_layers=False)  # best validation loss
    tok.save_pretrained(out / "adapter")
    for sample, text in zip(samples, generate(model, tok, prompts)):
        sample["after"] = text
    dump(out / "samples.json", samples)
    final_scores = evaluate(model, val, cfg, pad, amp)
    dump(out / "metrics.json", dict(history=history, train_seconds=train_seconds,
                                    before=history[0], best=final_scores))
    plot(history, out)
    print("Done. Best adapter:", out / "adapter", final_scores, flush=True)
    return dict(finished=True, step=step, history=history, best=final_scores)
