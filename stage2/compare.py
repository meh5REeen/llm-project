"""Regenerate the bilingual 30M comparison after checking that runs are comparable."""
import csv
import json
import math
from pathlib import Path
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1] / "reports/stage2"
rows = []
reference = None
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for ratio, color in zip(["70_30","75_25","80_20"], ["#18699a","#bd5900","#14785d"]):
    folder = root / f"cpt_{ratio}_30m"
    metrics = json.loads((folder/"metrics.json").read_text())
    full = json.loads((folder/"full_validation.json").read_text())
    cfg = metrics["config"]
    assert cfg.pop("ratio")==ratio and cfg["budget"]==30_000_000
    assert [r["step"] for r in metrics["history"]]==list(range(7326))
    signature = (cfg,full["tokens"],full["base"])
    if reference is None:
        reference=signature
    assert reference==signature, "Settings or baseline differ"
    for name, score in ([("Base",full["base"])] if not rows else [])+[(ratio.replace("_","/"),full["final"])]:
        for lang in ("ur","en"):
            assert math.isclose(math.exp(score[lang+"_loss"]),score[lang+"_ppl"])
        rows.append([name,score["ur_ppl"],score["en_ppl"],(score["ur_loss"]+score["en_loss"])/2])
    for ax,lang in zip(axes,["ur","en"]):
        series=[(r["step"],r[lang+"_loss"]) for r in metrics["history"] if lang+"_loss" in r]
        ax.plot(*zip(*series),label=rows[-1][0],color=color)
for ax,title in zip(axes,["Urdu","English"]):
    ax.set(title=title,xlabel="Optimizer step",ylabel="Validation loss")
    ax.grid(alpha=.18)
    ax.legend(frameon=False)
fig.suptitle("30M tokens · monitoring sample of 32,768 tokens per language")
fig.savefig(root/"validation_curves.png",dpi=180)
with (root/"comparison.csv").open("w",newline="") as f:
    writer=csv.writer(f,lineterminator="\n")
    writer.writerow(["Urdu/English","Urdu PPL","English PPL","Mean language loss"])
    writer.writerows(rows)
print("Lowest mean loss:",min(rows[1:],key=lambda row:row[-1]))
