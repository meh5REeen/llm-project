"""Replay the two recorded review panels without relying on an undocumented screening heuristic."""
import csv
import json
import argparse
from collections import Counter
from pathlib import Path


def replay(sft, candidates, destination):
    decisions = {}
    for panel in ("quality_review/semantic_audit", "targeted_review/targeted_audit"):
        with (sft / (panel+".csv")).open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                key = r["uid"]
                if key in decisions or r["decision"] not in ("accept", "reject", "unsure"):
                    raise ValueError(key)
                decisions[key] = (panel.startswith("targeted"), r["decision"], r["notes"])
    counts = Counter()
    tmp = destination.with_suffix(".tmp")
    with candidates.open() as src, tmp.open("x", encoding="utf8") as out:
        for line in src:
            r = json.loads(line)
            targeted, decision, notes = decisions.pop(r["uid"], (False, None, ""))
            counts[decision] += 1
            if decision in ("reject", "unsure"):
                continue
            r.update(targeted_screen_flags=[], targeted_screen_status="no_targeted_flags_not_verified")
            if decision:
                r.update(semantic_review="accept", semantic_review_notes=notes,
                         semantic_review_method="LLM-assisted targeted audit" if targeted else "LLM-assisted first audit",
                         status="targeted_audit_accepted" if targeted else "llm_audit_accepted")
                if not targeted:
                    r["targeted_screen_status"] = "prior_audit_accept_retained"
            out.write(json.dumps(r,ensure_ascii=False)+"\n")
    if decisions:
        raise ValueError(f"Missing {len(decisions)} audited UIDs")
    tmp.replace(destination)
    print(counts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ["sft", "candidates", "destination"]:
        ap.add_argument(name,type=Path)
    replay(**vars(ap.parse_args()))
