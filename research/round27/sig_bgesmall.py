"""Synchronized task-stratified bootstrap (as in round18/sig19.py) for BGE-small DedupPack vs BGE-small chunks,
pooled over the four models: per-instance differences are averaged over models, then instances are resampled
within tasks (the same draw for every model)."""
import json
from collections import defaultdict
import numpy as np
R = "D:/BridgePack_backup_20261027/bridge1027/research/"
LB = "_2wikimqa-hotpotqa-multifieldqa_en-musique-narrativeqa-qasper.preds.jsonl"
def load(p): return {(r["task"], r["sample_id"]): r["score"] for r in map(json.loads, open(R + p, encoding="utf-8"))}
def macro(d):
    by = defaultdict(list)
    for (t, _), v in d.items(): by[t].append(v)
    return 100 * np.mean([np.mean(v) for v in by.values()]) if max(d.values()) <= 1 else np.mean([np.mean(v) for v in by.values()])
for b in (512, 1024, 2048):
    A = {m: load(f"test_preds/{m}/lex_rep_seed_mode=1_sent=1_budget={b}{LB}") for m in ("qwen", "llama", "qwen14")}
    A["q32"] = load(f"test_preds2/run8_q32/lex_rep_seed_mode=1_sent=1_budget={b}{LB}")
    C = {m: load(f"test_preds/{m}/bge_chunk_budget={b}{LB}") for m in ("qwen", "llama", "qwen14")}
    C["q32"] = load(f"test_preds2/run7_q32/bge_chunk_budget={b}{LB}")
    print(b, {m: (round(macro(A[m]), 2), round(macro(C[m]), 2)) for m in A})
    keys = sorted(set.intersection(*[set(A[m]) & set(C[m]) for m in A]))
    D = np.mean([np.array([A[m][k] - C[m][k] for k in keys]) for m in A], axis=0)
    sc = 100 if max(abs(D)) <= 1 else 1
    D = D * sc
    tasks = sorted({k[0] for k in keys}); ix = {t: np.array([i for i, k in enumerate(keys) if k[0] == t]) for t in tasks}
    rng = np.random.default_rng(20260701)
    draws = {t: rng.integers(0, len(v), size=(10000, len(v))) for t, v in ix.items()}
    pt = np.mean([D[v].mean() for v in ix.values()])
    bs = np.mean([D[v][draws[t]].mean(1) for t, v in ix.items()], axis=0)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"  n={len(keys)} pooled {pt:+.2f} [{lo:.2f}, {hi:.2f}] p={2*min((bs<=0).mean(),(bs>=0).mean()):.4f}")
