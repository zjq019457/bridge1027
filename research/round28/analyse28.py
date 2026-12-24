"""All results of round 28, wins and losses alike: macro F1 and paired task-stratified bootstrap (10,000, seed 20260701).
usage: python analyse28.py [tag ...]"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
TS = "_2wikimqa-hotpotqa-multifieldqa_en-musique-narrativeqa-qasper"


def load(tag, stem):
    f = H / tag / "preds" / f"{stem}.preds.jsonl"
    if not f.exists():
        return None
    d = {(x["task"], str(x["sample_id"])): x["score"] for x in map(json.loads, f.open(encoding="utf-8"))}
    assert len(d) == 1150, (f, len(d))
    return d


def macro(d):
    by = defaultdict(list)
    for (t, _), v in d.items():
        by[t].append(v)
    return np.mean([np.mean(v) for v in by.values()])


def diff(a, b, nb=10000):
    assert a.keys() == b.keys()
    by = defaultdict(list)
    for k in sorted(a):
        by[k[0]].append(a[k] - b[k])
    rng = np.random.default_rng(20260701); tot = np.zeros(nb)
    for t in sorted(by):
        x = np.array(by[t]); tot += x[rng.integers(0, len(x), (nb, len(x)))].mean(1) / len(by)
    return "%+.2f [%+.2f, %+.2f]" % (np.mean([np.mean(v) for v in by.values()]), *np.percentile(tot, [2.5, 97.5]))


for tag in sys.argv[1:] or ["q7", "llama", "q14", "q32"]:
    if not (H / tag / "preds").exists():
        continue
    print("==", tag, "| padding sweep, 1,024 tokens: chunk, DedupPack, diff")
    for r, st in ((0, 32), (8, 32), (16, 32), (32, 32), (64, 32), (16, 64)):
        a, b = (load(tag, f"pad_{m}_r={r}_stride={st}_budget=1024") for m in ("chunk", "dedup"))
        if a and b:
            print(f"  r={r} stride={st}: {macro(a):.2f} {macro(b):.2f}  {diff(b, a)}")
    print("==", tag, "| reranker: DedupPack minus each simple chunking")
    for B in (512, 1024, 2048):
        d = load(tag, f"rr_lex_rep_seed_mode=1_sent=1_budget={B}{TS}")
        for n, stem in (("chunks", f"rr_bge_chunk_budget={B}{TS}"), ("nonoverlap", f"rr_nonoverlap_budget={B}"), ("sent", f"rr_sent_budget={B}")):
            o = load(tag, stem)
            if d and o:
                print(f"  B={B} {n}: {macro(o):.2f} vs DedupPack {macro(d):.2f}  {diff(d, o)}")
