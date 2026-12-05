"""Analysis of the mainstream pilot (per-instance rows in pm_rows/, earlier overlap rows in og_rows/).
 1. paired coverage gain dedup - std, task-stratified bootstrap (10,000, seed 20260701), per pipeline x budget
 2. win / loss counts (instances where dedup gains / loses the answer)
 3. tokens spent on repeated text (dup share x evidence tokens) and distinct document text shown
 4. per-task gain at 1,024 for the expansion pipelines
 5. the paper's DedupPack (dp_s32) and non-overlapping chunks (chunk_s64_r0) against mainstream + dedup, paired
 6. across the 18 pipeline x budget cells: gain vs duplication of the standard packing"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
OG = Path(r"C:\Users\dell\AppData\Local\Temp\claude\3c40faef12e0c34f\8ce335b1-1a90-4b40-84d5-8806a2d95950\scratchpad\og_rows")
PIPES = ["li256", "li512", "li1024", "lc1000", "window3", "nbr128"]
NAMES = {"li256": "LlamaIndex 256/50", "li512": "LlamaIndex 512/100", "li1024": "LlamaIndex 1024/200 (default)",
         "lc1000": "LangChain 1000/200 (default)", "window3": "sentence window (3)", "nbr128": "neighbour chunks (128 +-1)"}
TASKS = ["qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique", "narrativeqa"]


def rows(pipe, B, mode):
    return {f"{r['task']}/{r['sample_id']}": r for r in map(json.loads, open(HERE / "pm_rows" / f"{pipe}@{B}_{mode}.jsonl", encoding="utf-8"))}


def og(cfg, B):
    return {r["key"]: r for r in map(json.loads, open(OG / f"{cfg}@{B}.jsonl", encoding="utf-8"))}


def boot(a, b, field="cov", NB=10000):
    rng = np.random.default_rng(20260701)
    by = defaultdict(list)
    for k in sorted(set(a) & set(b)):
        by[k.split("/")[0]].append(100 * (a[k][field] - b[k][field]))
    point = np.mean([np.mean(v) for v in by.values()])
    bs = np.zeros(NB)
    for t in sorted(by):
        v = np.asarray(by[t]); bs += v[rng.integers(0, len(v), size=(NB, len(v)))].mean(axis=1)
    bs /= len(by)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return point, lo, hi


def macro(d, f):
    by = defaultdict(list)
    for k, r in d.items():
        by[k.split("/")[0]].append(f(r))
    return np.mean([np.mean(v) for v in by.values()])


print("== 1-3. per pipeline x budget: macro coverage std -> dedup, paired gain [95% CI], wins/losses, "
      "repeated-text tokens, distinct chars shown")
cells = []
for p in PIPES:
    for B in (512, 1024, 2048):
        s, d = rows(p, B, "std"), rows(p, B, "dedup")
        pt, lo, hi = boot(d, s)
        win = sum(d[k]["cov"] > s[k]["cov"] for k in s); loss = sum(d[k]["cov"] < s[k]["cov"] for k in s)
        waste = np.mean([r["dup"] / max(r["words"], 1) * r["ntok"] for r in s.values()])
        u_s = np.mean([r["uniq_chars"] for r in s.values()]); u_d = np.mean([r["uniq_chars"] for r in d.values()])
        dupm = 100 * np.mean([r["dup"] / max(r["words"], 1) for r in s.values()])
        cells.append((p, B, dupm, pt))
        print(f"{NAMES[p]:30s} B={B:4d} cov {100*macro(s, lambda r: r['cov']):5.1f} -> {100*macro(d, lambda r: r['cov']):5.1f}  "
              f"gain {pt:+.2f} [{lo:+.2f}, {hi:+.2f}]{'' if lo > 0 else ' *'}  win/loss {win:3d}/{loss:3d}  "
              f"repeated tok {waste:5.0f}  distinct chars {u_s:6.0f} -> {u_d:6.0f} ({100*(u_d/u_s-1):+.0f}%)")

print("\n== 4. per-task coverage gain at 1,024 (dedup - std)")
print(" " * 30 + " ".join(f"{t[:9]:>9s}" for t in TASKS))
for p in PIPES:
    s, d = rows(p, 1024, "std"), rows(p, 1024, "dedup")
    g = []
    for t in TASKS:
        ks = [k for k in s if k.startswith(t + "/")]
        g.append(100 * np.mean([d[k]["cov"] - s[k]["cov"] for k in ks]))
    print(f"{NAMES[p]:30s}" + " ".join(f"{x:+9.2f}" for x in g))

print("\n== 5. paper's DedupPack (dp_s32) and non-overlapping chunks (chunk_s64_r0) vs mainstream + dedup (coverage, paired)")
for B in (512, 1024, 2048):
    dp, c0 = og("dp_s32", B), og("chunk_s64_r0", B)
    print(f"B={B}: DedupPack {100*macro(dp, lambda r: r['cov']):.1f}, non-overlap chunks {100*macro(c0, lambda r: r['cov']):.1f}")
    for p in PIPES:
        d = rows(p, B, "dedup")
        a = boot(dp, d); b = boot(c0, d)
        print(f"   vs {NAMES[p]:30s} + dedup ({100*macro(d, lambda r: r['cov']):.1f}):  DedupPack {a[0]:+.2f} [{a[1]:+.2f}, {a[2]:+.2f}]"
              f"   non-overlap {b[0]:+.2f} [{b[1]:+.2f}, {b[2]:+.2f}]")

print("\n== 6. across the 18 cells: coverage gain vs duplication of the standard packing")
x = np.array([c[2] for c in cells]); y = np.array([c[3] for c in cells])
print(f"Pearson r = {np.corrcoef(x, y)[0, 1]:.2f};  cells with dup >= 10%: mean gain {y[x >= 10].mean():+.2f};  dup < 3%: {y[x < 3].mean():+.2f}")
