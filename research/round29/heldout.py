"""Gain of DedupPack over chunk packing on the two development-task datasets vs the four other tasks (BGE-small), paired bootstrap.
Also: Reranker + DedupPack minus CPC where per-instance predictions are stored."""
import json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent.parent; TS="_2wikimqa-hotpotqa-multifieldqa_en-musique-narrativeqa-qasper"; BS=(512,1024,2048)
def load(p): return {(r["task"],str(r["sample_id"])):r["score"] for r in map(json.loads,(R/p).open(encoding="utf-8"))}
K=sorted(load(f"test_preds/llama/bge_chunk_budget=512{TS}.preds.jsonl")); T=sorted({k[0] for k in K}); IX={t:np.array([i for i,k in enumerate(K) if k[0]==t]) for t in T}
def v(p): d=load(p); assert sorted(d)==K,p; return np.array([d[k] for k in K])
rng=np.random.default_rng(20260701); DR={t:rng.integers(0,len(IX[t]),(10000,len(IX[t]))) for t in T}
DEV=["2wikimqa","hotpotqa"]; OTH=[t for t in T if t not in DEV]
def ci(x,ts): 
    m=np.mean([x[IX[t]].mean() for t in ts]); b=sum(x[IX[t]][DR[t]].mean(1) for t in ts)/len(ts); lo,hi=np.percentile(b,[2.5,97.5]); return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"
D={"7B":("test_preds/qwen",)*2,"Llama":("test_preds/llama",)*2,"14B":("test_preds/qwen14",)*2,"32B":("test_preds2/run7_q32","test_preds2/run8_q32")}
G={(m,B):v(f"{b}/lex_rep_seed_mode=1_sent=1_budget={B}{TS}.preds.jsonl")-v(f"{a}/bge_chunk_budget={B}{TS}.preds.jsonl") for m,(a,b) in D.items() for B in BS}
print("DedupPack - chunk packing, BGE-small      dev tasks | other four | all six")
for B in BS:
    for m in D: print(f"{B:5d} {m:6s}",ci(G[m,B],DEV),"|",ci(G[m,B],OTH),"|",ci(G[m,B],T))
    x=np.mean([G[m,B] for m in D],0); print(f"{B:5d} mean  ",ci(x,DEV),"|",ci(x,OTH),"|",ci(x,T))
    print("      per task:",{t:round(float(x[IX[t]].mean()),2) for t in T})
x=np.mean(list(G.values()),0); print("all budgets  ",ci(x,DEV),"|",ci(x,OTH),"|",ci(x,T)); print("other-four wins",sum(np.mean([g[IX[t]].mean() for t in OTH])>0 for g in G.values()),"/12")
q="test_preds2/run11_q32"
for n,p in (("rr","rr_"),("bgel","bgel_")):
    H={B:v(f"{q}/{p}lex_rep_seed_mode=1_sent=1_budget={B}{TS}.preds.jsonl")-v(f"{q}/{p}bge_chunk_budget={B}{TS}.preds.jsonl") for B in BS}; h=np.mean(list(H.values()),0); print("32B",n,ci(h,DEV),"|",ci(h,OTH))
P={(m,B):v(f"round28/{m}/preds/rr_lex_rep_seed_mode=1_sent=1_budget={B}{TS}.preds.jsonl")-v(f"round28/{m}/preds/rr_bge_chunk_budget={B}{TS}.preds.jsonl") for m in("q7","llama") for B in BS}
p=np.mean(list(P.values()),0); print("7B+Llama rr, 3 budgets",ci(p,DEV),"|",ci(p,OTH))
print("32B rr DedupPack - CPC @1024",ci(v(f"{q}/rr_lex_rep_seed_mode=1_sent=1_budget=1024{TS}.preds.jsonl")-v(f"round26/p26q32/preds/cpc_ext_budget=1024{TS}.preds.jsonl"),T))
for f in ("test_preds2/run7_q32/bge_chunk","test_preds2/run8_q32/lex_rep_seed_mode=1_sent=1","test_preds2/run7_q32/lex_rep_seed_mode=2_sent=1"):
    s=v(f"{f}_budget=1024{TS}.preds.jsonl"); print("32B 1024",f[-22:],[f"{t} {s[IX[t]].mean():.2f}" for t in ("qasper","multifieldqa_en","hotpotqa","2wikimqa","musique","narrativeqa")],"MH %.2f avg %.2f"%(np.mean([s[IX[t]].mean() for t in ("hotpotqa","2wikimqa","musique")]),np.mean([s[IX[t]].mean() for t in T])))
print("\nPer-task rows for the 32B block of the 1,024-token table")
def row(n,p):
    f=R/p
    if not f.exists(): print(n,"missing",p); return
    s=v(p); g=lambda t:s[IX[t]].mean(); o=["qasper","multifieldqa_en","hotpotqa","2wikimqa","musique","narrativeqa"]
    print(n,"&"," & ".join("%.2f"%g(t) for t in o),"& %.2f & %.2f"%(np.mean([g(t) for t in o[2:5]]),np.mean([g(t) for t in T])))
for B in BS:
    for n,p in (("rr chunks",f"{q}/rr_bge_chunk"),("rr DP",f"{q}/rr_lex_rep_seed_mode=1_sent=1")): row(f"32B {B} {n}",f"{p}_budget={B}{TS}.preds.jsonl")
row("32B full","test_preds2/run7_q32/fullctx.preds.jsonl")
for a in sorted(R.glob("test_preds2/run*_q32/*lingua*budget=1024*preds.jsonl")): row(a.name[:20],a.relative_to(R))
