"""Independently count Qwen content tokens, including one EOS for CPT only."""
from tokenizers import Tokenizer
from pathlib import Path
import json,sys,hashlib
from itertools import islice


def audit(root, tokenizer):
    tok = Tokenizer.from_file(str(tokenizer))
    tok.no_truncation()
    tok.no_padding()
    summary = {"tokenizer_sha256":hashlib.sha256(tokenizer.read_bytes()).hexdigest()}
    for folder in ("sft/final", "mixed_cpt"):
        for split in ("val", "test", "train"):
            path = root / folder / (split+".jsonl")
            bad = {}
            total = 0
            with path.open() as f:
                while batch := list(islice(f, 128)):
                    rows = [json.loads(x) for x in batch]
                    if folder == "mixed_cpt":
                        texts = [r["text"] for r in rows]
                        expected = [r["tokens"]-1 for r in rows]
                    else:
                        texts = [m["content"] for r in rows for m in r["messages"]]
                        expected = [r[k] for r in rows for k in ("prompt_tokens","response_tokens")]
                    enc = tok.encode_batch_fast(texts, add_special_tokens=False)
                    for i,(e,n) in enumerate(zip(enc,expected)):
                        if len(e.ids)!=n:
                            bad[total+(i if folder=="mixed_cpt" else i//2)+1] = (len(e.ids),n)
                    total += len(rows)
                    if total%25600==0: print(path,total,flush=True)
            summary[str(path.relative_to(root))] = {"records":total, "mismatches":bad}
            print(path,total,len(bad),flush=True)
    return summary


if __name__=="__main__":
    result = audit(Path(sys.argv[1]),Path(sys.argv[2]))
    Path(sys.argv[3]).write_text(json.dumps(result,indent=2)+"\n")
    if any(x["mismatches"] for x in list(result.values())[1:]):
        sys.exit("Token mismatch")
