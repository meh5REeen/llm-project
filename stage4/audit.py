"""Validate private judge export and summarize failures without publishing responses."""
import csv
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from evaluate import DIMS, MODELS, PROMPT_HASH, TEST_HASH, sha

here = Path(__file__).resolve().parent
reports = here.parent / "reports/stage4"


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def audit(path):
    questions = here / "prompts.jsonl"
    require(sha(questions) == PROMPT_HASH, "Prompt file changed")
    prompts = {q["id"]: q for q in map(json.loads, questions.read_text().splitlines())}
    with zipfile.ZipFile(path) as z:
        judged = json.loads(z.read("judgments.json"))
        models = {m: json.loads(z.read(m + "_eval.json")) for m in MODELS + ["cpt"]}
    require(judged["config"] == json.loads((reports/"judge_config.json").read_text()), "Judge differs")
    rows = {(r["model"], r["id"]): r for r in judged["rows"]}
    require(len(rows) == len(judged["rows"]) == 400, "Missing or duplicate judgments")
    groups = defaultdict(list)
    for m, model in models.items():
        cfg = model["config"]
        require(cfg["model"] == m and cfg["test"] == TEST_HASH and cfg["prompts"] == PROMPT_HASH
                and cfg["max_new_tokens"] == 128, m)
        if m == "cpt":
            continue
        answers = {r["id"]: r for r in model["responses"]}
        require(len(model["responses"]) == 100 and answers.keys() == prompts.keys(), m)
        for key, q in prompts.items():
            r, a = rows[m, key], answers[key]
            require(all(r[k] == v for k, v in q.items()) and r["answer"] == a["answer"]
                    and r["hit_limit"] == a["hit_limit"], (m, key))
            require(1 <= a["generated_tokens"] <= 128 and
                    (not a["hit_limit"] or a["generated_tokens"] == 128), (m, key))
            require(set(r["scores"]) == set(DIMS) and
                    all(type(v) is int and 1 <= v <= 5 for v in r["scores"].values()), key)
            text = r["answer"]
            r["repeat"] = bool(re.search(r"(.{12,})\s*\1", text))
            r["artifact"] = "FilterWhere" in text
            r["avg"] = mean(r["scores"].values())
            for group in ("all", q["lang"], q["task"]):
                groups[m, group].append(r)
    with (reports/"scores.csv").open(encoding="utf-8-sig") as f:
        for entry in csv.DictReader(f):
            if entry["task"] == "all":
                g = groups[entry["model"], entry["target_language"]]
                require(abs(mean(r["avg"] for r in g)-float(entry["overall"])) < 1e-8, entry)
    with (reports/"generation_audit.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["model","group","n","capped","adjacent_repeat","both","FilterWhere","empty"])
        for (m, group), g in groups.items():
            w.writerow([m, group, len(g), sum(r["hit_limit"] for r in g), sum(r["repeat"] for r in g),
                        sum(r["hit_limit"] and r["repeat"] for r in g), sum(r["artifact"] for r in g),
                        sum(not r["answer"].strip() for r in g)])
    print("Ratings", Counter(v for r in rows.values() for v in r["scores"].values()))
    candidates = {}
    for r in sorted(judged["rows"], key=lambda x: x["avg"]):
        candidates.setdefault((r["model"], r["task"], r["lang"]), r["id"])
    print("Review IDs", sorted((k[0], v) for k,v in candidates.items()))


if __name__ == "__main__":
    audit(sys.argv[1])
