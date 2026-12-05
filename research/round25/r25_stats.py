"""Round 25 summary: mainstream pipelines as is vs + DedupPack (paired, task-stratified bootstrap, 10,000, seed
20260701), and the non-overlapping chunk baseline vs DedupPack (BGE-small, Table 2 prediction files).
usage: python r25_stats.py MODEL_TAG[:TABLE2_DIR] ...   e.g. g_q7:test_preds/qwen g_llama:test_preds/llama"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent / "r25res"
R = Path("D:/BridgePack_backup_20261027/bridge1027/research")
TS = "_2wikimqa-hotpotqa-multifieldqa_en-musique-narrativeqa-qasper"
PIPES = [("window3", "sentence window (3)"), ("nbr128", "neighbour chunks (128, +-1)"), ("li256", "LlamaIndex 256/50"),
         ("lc1000", "LangChain 1000/200 (default)"), ("li1024", "LlamaIndex 1024/200 (default)")]


def load(p):
    out = {}
    for l in open(p, encoding="utf-8"):
        x = json.loads(l); out[(x["task"], str(x["sample_id"]))] = float(x["score"])
    sc = 100.0 if max(out.values()) <= 1.0 else 1.0
    return {k: sc * v for k, v in out.items()}


def macro(d):
    by = defaultdict(list)
    for (t, _), v in d.items():
        by[t].append(v)
    return np.mean([np.mean(v) for v in by.values()])


def boot(a, b, NB=10000):
    rng = np.random.default_rng(20260701)
    by = defaultdict(list)
    for k in sorted(set(a) & set(b)):
        by[k[0]].append(a[k] - b[k])
    pt = np.mean([np.mean(v) for v in by.values()])
    bs = np.zeros(NB)
    for t in sorted(by):
        v = np.asarray(by[t]); bs += v[rng.integers(0, len(v), size=(NB, len(v)))].mean(axis=1)
    lo, hi = np.percentile(bs / len(by), [2.5, 97.5])
    return f"{pt:+.2f} [{lo:+.2f}, {hi:+.2f}]" + ("" if lo > 0 or hi < 0 else " ns")


for arg in sys.argv[1:]:
    tag, _, t2 = arg.partition(":"); t2, _, t3 = t2.partition(":"); t3 = t3 or t2
    P = HERE / tag / "preds"
    f = lambda stem: P / f"{stem}{TS}.preds.jsonl"
    print(f"\n===== {tag}")
    for p, name in PIPES:
        for B in (512, 1024, 2048):
            s, d = f(f"ms_{p}_std_budget={B}"), f(f"ms_{p}_dedup_budget={B}")
            if s.exists() and d.exists():
                a, b = load(d), load(s)
                print(f"{name:32s} B={B:4d}  as is {macro(b):6.2f}  +DedupPack {macro(a):6.2f}  diff {boot(a, b)}")
    if t2:
        for B in (512, 1024, 2048):
            no = f(f"nonoverlap_budget={B}")
            dp = R / t2 / f"lex_rep_seed_mode=1_sent=1_budget={B}{TS}.preds.jsonl"
            ch = R / t3 / f"bge_chunk_budget={B}{TS}.preds.jsonl"
            if no.exists() and dp.exists():
                a, b, c = load(dp), load(no), load(ch)
                print(f"BGE B={B:4d}: chunk packing {macro(c):6.2f}  non-overlap {macro(b):6.2f}  DedupPack {macro(a):6.2f}  "
                      f"DedupPack - non-overlap {boot(a, b)}   non-overlap - chunk {boot(b, c)}")
