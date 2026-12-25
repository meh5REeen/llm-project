"""Plan equal token budgets from nested, fixed-seed samples of the clean training split."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import defaultdict
import random


def plan(source, dest, budget, ratios, seed):
    pools = defaultdict(list)
    digest = hashlib.sha256()
    with source.open("rb") as f:
        for i, line in enumerate(f,1):
            digest.update(line)
            r = json.loads(line)
            pools[r["language"]].append((i,r["tokens"]))
    rng = random.Random(seed)
    plans = {}
    for lang in ("ur","en"):
        rng.shuffle(pools[lang])
    for pct in ratios:
        if not 20 <= pct <= 30 or budget<=0 or budget*pct%100:
            raise ValueError("Use 20–30 percent English and a positive integral token allocation.")
        english = budget*pct//100
        runs = []
        for lang, target in (("ur",budget-english),("en",english)):
            remaining = target
            for i,size in pools[lang]:
                take = min(size,remaining)
                runs.append((i,lang,take))
                remaining -= take
                if not remaining:
                    break
            if remaining:
                raise ValueError(f"Insufficient {lang} tokens for {pct}% English")
        random.Random(seed).shuffle(runs)
        plans[pct] = runs
    dest.mkdir(exist_ok=False,parents=True)
    for pct,runs in plans.items():
        with (dest/f"{100-pct}_{pct}.csv").open("w") as f:
            f.write("train_line,language,tokens_including_eos\n")
            for i,lang,n in runs:
                f.write(f"{i},{lang},{n}\n")
    (dest/"source.json").write_text(json.dumps(dict(train_sha256=digest.hexdigest(),seed=seed,
        budget=budget,english_percent=ratios),indent=2)+"\n")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source",type=Path)
    ap.add_argument("dest",type=Path)
    ap.add_argument("--budget",type=int,default=100_000_000)
    ap.add_argument("--ratios",type=int,nargs="+",default=[20,25,30])
    ap.add_argument("--seed",type=int,default=42)
    plan(**vars(ap.parse_args()))
