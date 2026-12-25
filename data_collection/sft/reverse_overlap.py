"""Check whether SFT training samples substantially repeat CPT evaluation passages."""
if __package__:
    from .check_cpt_overlap import rows
else:
    from check_cpt_overlap import rows
import argparse
import json
from pathlib import Path


def check(root):
    windows = set()
    for split in ("val","test"):
        for row in rows(root/"mixed_cpt"/f"{split}.jsonl"):
            words = row["text"].split()
            windows.update(zip(*(words[j:] for j in range(10))))
    flagged = []
    for i,row in enumerate(rows(root/"sft/final/train.jsonl"),1):
        words = " ".join(m["content"] for m in row["messages"]).split()
        blocks = set(zip(*(words[j:] for j in range(10))))
        hits = len(blocks & windows)
        if hits>=3 and 10*hits>=3*len(blocks):
            flagged.append([i,row["uid"],hits,len(blocks)])
    return flagged


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    print(json.dumps(check(args.root)))
