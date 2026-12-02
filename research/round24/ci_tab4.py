"""Paired, task-stratified bootstrap CIs (10,000 resamples, seed 20260701) for Table 4 rows minus DedupPack,
per model and pooled, from the local per-instance predictions (Llama-3.1-8B and Qwen2.5-14B)."""
import glob, json
from collections import defaultdict
import numpy as np

R = r"D:\BridgePack_backup_20261027\bridge1027\research"
T = "_budget=1024_2wikimqa-hotpotqa-multifieldqa_en-musique-narrativeqa-qasper.preds.jsonl"
A = "final_abl_seed_mode=1_"
ROWS = {
    "Chunk packing": A + "sent=0_merge=0_docorder=0_backfill=1",
    "MMR re-ranking": "mmr_pack_seed_mode=1",
    "Skip overlaps": "dedup_skip_seed_mode=1",
    "w/o sentence padding": A + "sent=0_merge=1_docorder=1_backfill=1",
    "w/o merging": A + "sent=1_merge=0_docorder=1_backfill=1",
    "w/o backfilling": A + "sent=1_merge=1_docorder=1_backfill=0",
    "w/o document order": A + "sent=1_merge=1_docorder=0_backfill=1",
    "DedupPack": "lex_rep_seed_mode=1_sent=1",
}
DIRS = {
    "llama": ["test_preds/llama", "test_preds2/run4_llama", "test_preds2/run7_llama", "round24/run24/llama"],
    "q14": ["test_preds/qwen14", "test_preds2/run4_qwen", "round24/run24/q14"],
}


def load(m, stem):
    for d in DIRS[m]:
        g = glob.glob(f"{R}\\{d}\\{stem}{T}")
        if g:
            out = {}
            for l in open(g[0], encoding="utf-8"):
                x = json.loads(l)
                out[(x["task"], x["sample_id"])] = float(x["score"])
            return out
    return None


S = {(m, r): load(m, s) for m in DIRS for r, s in ROWS.items()}
scale = 100.0 if max(S["llama", "DedupPack"].values()) <= 1.0 else 1.0


def macro(d):
    by = defaultdict(list)
    for (t, _), v in d.items():
        by[t].append(v)
    return scale * np.mean([np.mean(v) for v in by.values()])


rng = np.random.default_rng(20260701)
NB = 10000


def boot_diffs(a, b):
    """per-task arrays of paired differences a-b; returns (point, array of NB bootstrap macro diffs)"""
    keys = sorted(set(a) & set(b))
    by = defaultdict(list)
    for k in keys:
        by[k[0]].append(a[k] - b[k])
    point = scale * np.mean([np.mean(v) for v in by.values()])
    bs = np.zeros(NB)
    for v in by.values():
        v = np.asarray(v)
        idx = rng.integers(0, len(v), size=(NB, len(v)))
        bs += v[idx].mean(axis=1)
    bs = scale * bs / len(by)
    return point, bs, len(keys)


print("check macro F1 against Table 4:")
for m in DIRS:
    print(" ", m, {r: (round(macro(S[m, r]), 2) if S[m, r] else None) for r in ROWS})
print()
print(f"{'row':22s} {'model':6s} {'diff':>7s}  95% CI            n")
for r in ROWS:
    if r == "DedupPack":
        continue
    pooled = []
    for m in DIRS:
        if S[m, r] is None:
            print(f"{r:22s} {m:6s}    (no local predictions)")
            continue
        p, bs, n = boot_diffs(S[m, r], S[m, "DedupPack"])
        pooled.append((p, bs))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        flag = "" if (lo > 0 or hi < 0) else "  crosses 0"
        print(f"{r:22s} {m:6s} {p:+7.2f}  [{lo:+.2f}, {hi:+.2f}]  {n}{flag}")
    if len(pooled) == 2:
        p = np.mean([x[0] for x in pooled]); bs = np.mean([x[1] for x in pooled], axis=0)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        flag = "" if (lo > 0 or hi < 0) else "  crosses 0"
        print(f"{r:22s} {'pooled':6s} {p:+7.2f}  [{lo:+.2f}, {hi:+.2f}]{flag}")
