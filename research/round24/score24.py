"""Macro F1 (mean over the six tasks) of DedupPack w/o document order (BGE ranking, 1,024 tokens) per model,
next to the Table 4 DedupPack row."""
import json, glob
from collections import defaultdict
STEM = "final_abl_seed_mode=1_sent=1_merge=1_docorder=0_backfill=1_budget=1024"
FULL = {"q7": 40.76, "llama": 41.67, "q14": 45.18, "q32": 46.28}
for m in ["q7", "llama", "q14", "q32"]:
    g = glob.glob(f"run24_{m}/preds/{STEM}*.preds.jsonl")
    if not g:
        print(m, "no preds"); continue
    by = defaultdict(list)
    for l in open(g[0]):
        x = json.loads(l); by[x["task"]].append(x["score"])
    mac = sum(sum(v) / len(v) for v in by.values()) / len(by)
    if mac <= 1.0:
        mac *= 100
    print(f"{m}: w/o document order {mac:.2f}  DedupPack {FULL[m]:.2f}  diff {mac - FULL[m]:+.2f}  (n={sum(len(v) for v in by.values())}, tasks={len(by)})")
