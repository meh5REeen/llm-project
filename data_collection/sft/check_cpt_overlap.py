"""Deterministic evaluation-contamination checks. No sampling or persisted Python hashes."""
from collections import defaultdict, Counter
from pathlib import Path
import argparse
import json


def rows(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def scan(root):
    # Index only held-out text. Compare its disjoint blocks to ALL sliding training windows.
    index = defaultdict(set)
    lengths = {}
    width = 6
    for split in ("val", "test"):
        for kind, folder in (("cpt", "mixed_cpt"), ("sft", "sft/final")):
            for i, r in enumerate(rows(root / folder / f"{split}.jsonl"), 1):
                text = r["text"] if kind == "cpt" else " ".join(m["content"] for m in r["messages"])
                w = text.split()
                k = 32 if kind == "cpt" else 10
                key = kind, split, i
                if len(w) < k + 2:
                    k = len(w)  # full short prompt + response, or short document
                step = k if kind == "cpt" else 1
                blocks = [tuple(w[j:j+k]) for j in range(0, len(w)-k+1, step)]
                if kind == "sft":
                    blocks = sorted(set(blocks))
                lengths[key] = len(blocks)
                if k < width:
                    # Short rows use the same index width as the smallest record.
                    width = k
                    index2 = defaultdict(set)
                    for entries in index.values():
                        for entry in entries:
                            index2[entry[0][:width]].add(entry)
                    index = index2
                for block, count in Counter(blocks).items():
                    index[block[:width]].add((block, key, count))
    counts = Counter()
    for source in ("train", "val"):
        for r in rows(root / "mixed_cpt" / f"{source}.jsonl"):
            w = r["text"].split()
            for j, prefix in enumerate(zip(*(w[offset:] for offset in range(width)))):
                if prefix not in index:
                    continue
                entries = index[prefix]
                for block, key, weight in list(entries):
                    if source == "val" and key[1] == "val" and key[0] == "cpt":
                        continue
                    if tuple(w[j:j+len(block)]) == block:
                        counts[key] += weight
                        entries.remove((block, key, weight))
                if not entries:
                    del index[prefix]
        if source == "train":
            print("Finished CPT training scan", flush=True)
    flagged = []
    for key, n in sorted(counts.items()):
        total = lengths[key]
        if key[0] == "cpt":
            reject = n >= min(3, total) and 2*n >= total
        else:
            reject = n >= min(3, total) and 10*n >= 3*total
        if reject:
            flagged.append([*key, n, total])
    return {"checked":len(lengths), "any_match":len(counts), "flagged":flagged}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(scan(args.root), indent=2)+"\n")
