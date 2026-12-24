"""Table 3: pooled gain of DedupPack packing inside four RAG pipelines, five models, 1,024 tokens. Paired task-stratified bootstrap, 10,000, seed 20260701."""
import json,sys
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent.parent; TS="_2wikimqa-hotpotqa-multifieldqa_en-musique-narrativeqa-qasper"
def load(p): return {(r["task"],str(r["sample_id"])):float(r["score"]) for r in map(json.loads,open(p,encoding="utf-8"))}
M=["g_q7","g_llama","g_q14","g_q32","g_phi"]; PI=["window3","nbr128","li256","lc1000"]; D={}; K=None
for m in M:
    for p in PI:
        a,b=(load(R/f"round25/preds/{m}/preds/ms_{p}_{w}_budget=1024{TS}.preds.jsonl") for w in("dedup","std"))
        K=K or sorted(a); assert sorted(a)==K==sorted(b) and len(K)==1150
        s=100 if max(a.values())<=1 else 1; D[m,p]=s*np.array([a[k]-b[k] for k in K])
T=sorted({k[0] for k in K}); IX=[np.array([i for i,k in enumerate(K) if k[0]==t]) for t in T]
rng=np.random.default_rng(20260701); DR=[rng.integers(0,len(i),(10000,len(i))) for i in IX]
def ci(x):
    b=sum(x[i][d].mean(1) for i,d in zip(IX,DR))/len(IX); return "%+.2f [%+.2f, %+.2f]"%(np.mean([x[i].mean() for i in IX]),*np.percentile(b,[2.5,97.5]))
for p in PI: print(p,ci(np.mean([D[m,p] for m in M],0)),[round(float(np.mean([D[m,p][i].mean() for i in IX])),2) for m in M])
print("all",ci(np.mean(list(D.values()),0)))
