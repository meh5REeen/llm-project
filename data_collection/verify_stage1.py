"""Read-only validation of published files, original archive and optional ratio plans."""
import argparse
import json
import csv
from collections import Counter
from pathlib import Path
import zipfile
from hashlib import file_digest
from stage1 import digest, require


def verify(root, reports, archive=None, plans=None):
    manifest = json.loads((reports/"manifest.json").read_text())
    require(len(manifest)==6,"Need six splits")
    for name, meta in manifest.items():
        require(meta["sha256"]==digest(root/name),name)
    require(not json.loads((reports/"after_overlap.json").read_text())["flagged"], "Contamination")
    require(not json.loads((reports/"reverse_overlap.json").read_text()), "Reverse contamination")
    if archive:
        with zipfile.ZipFile(archive) as z:
            for name, expected in json.loads((reports/"input_sha256.json").read_text()).items():
                with z.open("data/"+name) as f:
                    require(file_digest(f,"sha256").hexdigest()==expected,"Archive mismatch "+name)
    if plans:
        cfg = json.loads((plans/"source.json").read_text())
        require(cfg["train_sha256"]==manifest["mixed_cpt/train.jsonl"]["sha256"],"Stale source")
        with (root/"mixed_cpt/train.jsonl").open() as f:
            source = [(r["language"],r["tokens"]) for r in map(json.loads,f)]
        for pct in cfg["english_percent"]:
            seen = set()
            counts = Counter()
            with (plans/f"{100-pct}_{pct}.csv").open() as f:
                for row in csv.DictReader(f):
                    i, lang, n = int(row["train_line"]),row["language"],int(row["tokens_including_eos"])
                    require(1<=i<=len(source) and i not in seen and lang==source[i-1][0] and 0<n<=source[i-1][1],row)
                    seen.add(i)
                    counts[lang]+=n
            require(sum(counts.values())==cfg["budget"] and counts["en"]*100==pct*cfg["budget"],counts)
            print(pct,counts)
    print("Stage 1 verified")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("--reports",type=Path,default=Path(__file__).resolve().parents[1]/"reports/stage1")
    ap.add_argument("--archive",type=Path)
    ap.add_argument("--plans",type=Path)
    verify(**vars(ap.parse_args()))
