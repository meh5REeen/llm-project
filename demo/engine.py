"""Model loading and streaming generation for the demo. No UI code here."""
import hashlib, os, sys, threading, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Keep the downloaded base model inside the project. Must be set before importing transformers.
os.environ.setdefault("HF_HOME", str(HERE / ".cache"))
sys.path.insert(0, str(HERE.parent / "stage4"))

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
# Same stopping rules and adapter hashes as the Stage 4 decoding diagnostic.
from decoding import BASE, REV, HASHES, AnswerOnly, SentenceStop

ADAPTERS = HERE / "adapters"
MODELS = {  # label -> adapters applied to the base, in order
    "CPT + SFT (final model)": ("cpt", "cpt_sft"),
    "Direct SFT": ("direct",),
    "Base Qwen2.5-0.5B (no training)": (),
}
MODES = ("Short answer (one sentence)", "Longer answer", "Raw greedy (as evaluated)")


def find_adapters(root=ADAPTERS):
    """Return {name: folder} for every known adapter under root, identified by SHA-256.

    Zips dropped into root are unpacked first. Only the two adapter files are read from them.
    """
    root = Path(root)
    wanted = ("adapter_config.json", "adapter_model.safetensors")
    for archive in root.glob("*.zip"):
        with zipfile.ZipFile(archive) as z:
            members = {Path(n).name: n for n in z.namelist() if Path(n).name in wanted}
            out = root / archive.stem
            if len(members) == len(wanted) and not out.exists():
                out.mkdir()
                for name, member in members.items():
                    (out / name).write_bytes(z.read(member))
    found = {}
    for weights in root.rglob("adapter_model.safetensors"):
        digest = hashlib.sha256(weights.read_bytes()).hexdigest()
        for name, expected in HASHES.items():
            if digest == expected and (weights.parent / "adapter_config.json").is_file():
                found[name] = weights.parent
    return found


def download_adapters(repo, token=None, root=ADAPTERS):
    """Fetch adapters from a Hugging Face model repo, for hosts without local copies.

    Accepts zips or plain adapter folders at any depth; find_adapters picks them out by hash.
    """
    from huggingface_hub import snapshot_download
    snapshot_download(repo, token=token, local_dir=str(root),
                      allow_patterns=["*.zip", "*adapter_config.json", "*adapter_model.safetensors"])


def load(label, adapters):
    tok = AutoTokenizer.from_pretrained(BASE, revision=REV)
    # Half precision on CPU keeps peak memory near 1.3 GB instead of 3.1 GB,
    # so the app fits on small hosts such as Streamlit Community Cloud.
    cuda = torch.cuda.is_available()
    dtype = torch.float32 if cuda else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(BASE, revision=REV, torch_dtype=dtype,
                                                 low_cpu_mem_usage=True)
    # Order matters: the SFT adapter sits on top of the merged CPT model.
    for name in MODELS[label]:
        model = PeftModel.from_pretrained(model, str(adapters[name])).merge_and_unload()
    return tok, model.to("cuda" if cuda else "cpu").eval()


def build_prompt(messages):
    """ChatML without a system message, as in Stage 3 training."""
    turns = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return turns + "<|im_start|>assistant\n"


class Reply:
    """Iterate to stream the answer text. Afterwards .reason and .tokens are set."""

    def __init__(self, tok, model, messages, mode, max_new_tokens=128):
        self.tok, self.model = tok, model
        self.messages, self.mode, self.max_new_tokens = messages, mode, max_new_tokens
        self.reason, self.tokens = None, 0

    def __iter__(self):
        tok, model = self.tok, self.model
        x = tok(build_prompt(self.messages), return_tensors="pt", add_special_tokens=False,
                return_token_type_ids=False).to(model.device)
        start = x.input_ids.shape[1]
        ends = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
        stop = SentenceStop(tok, start)
        options = {}
        if self.mode != MODES[2]:
            options["logits_processor"] = [AnswerOnly(start)]
        if self.mode == MODES[0]:
            options["stopping_criteria"] = [stop]
        cancel = threading.Event()
        options.setdefault("stopping_criteria", []).append(
            lambda ids, scores, **kw: torch.full((ids.shape[0],), cancel.is_set(), device=ids.device))
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        result = {}

        def run():
            try:
                with torch.inference_mode():
                    result["ids"] = model.generate(
                        **x, do_sample=False, num_beams=1, max_new_tokens=self.max_new_tokens,
                        eos_token_id=ends, pad_token_id=tok.pad_token_id, streamer=streamer, **options)
            except Exception as error:
                result["error"] = error
                streamer.end()

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        try:
            yield from streamer
        finally:  # also reached if the page reruns mid-answer
            cancel.set()
            thread.join()
        if "error" in result:
            raise result["error"]
        new = result["ids"][0, start:].tolist()
        self.tokens = len(new)
        if new and new[-1] in ends:
            self.reason = "model stopped on its own"
        elif stop.at is not None and int(stop.at[0]):
            self.reason = "forced stop at sentence end"
        else:
            self.reason = "cut off at the token limit"
