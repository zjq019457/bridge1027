"""Exploratory interaction analyses on stored per-question scores (LongBench test, no new generation).
All: macro over 6 tasks; paired task-stratified bootstrap, 10,000 resamples, seed 20260701; cells averaged per instance."""
import json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent.parent; TS="_2wikimqa-hotpotqa-multifieldqa_en-musique-narrativeqa-qasper"; BS=(512,1024,2048)
def load(p):
    d={(r["task"],str(r["sample_id"])):r["score"] for r in map(json.loads,(R/p).open(encoding="utf-8"))}; assert len(d)==1150,(p,len(d)); return d
K=sorted(load(f"test_preds/llama/bge_chunk_budget=512{TS}.preds.jsonl")); T=sorted({k[0] for k in K}); IX=[np.array([i for i,k in enumerate(K) if k[0]==t]) for t in T]
_c={}
def v(p):
    if p not in _c: d=load(p); assert sorted(d)==K; _c[p]=np.array([d[k] for k in K])
    return _c[p]
def mac(x): return np.mean([x[i].mean() for i in IX])
rng=np.random.default_rng(20260701); DR=[rng.integers(0,len(i),(10000,len(i))) for i in IX]   # shared draws
def ci(x):
    b=sum(x[i][d].mean(1) for i,d in zip(IX,DR))/len(IX); lo,hi=np.percentile(b,[2.5,97.5]); return f"{mac(x):+.2f} [{lo:+.2f}, {hi:+.2f}]"
def f(rk,m,mod,B):
    old={"q7":"qwen","llama":"llama"}[mod]
    if m=="sentm16": return v(f"round28/test_{mod}/preds/rr_sentm16_budget={B}.preds.jsonl")
    if rk=="rr": return v(f"round28/{mod}/preds/"+{"chunk":f"rr_bge_chunk_budget={B}{TS}","dedup":f"rr_lex_rep_seed_mode=1_sent=1_budget={B}{TS}","non":f"rr_nonoverlap_budget={B}","sent":f"rr_sent_budget={B}"}[m]+".preds.jsonl")
    if m=="non": return v(f"round25/preds/g_{mod}/preds/nonoverlap_budget={B}{TS}.preds.jsonl")
    if m=="sent": return v(f"round28/test_{mod}/preds/sentchunk_budget={B}.preds.jsonl")
    return v(f"test_preds/{old}/"+{"chunk":"bge_chunk","dedup":"lex_rep_seed_mode=1_sent=1"}[m]+f"_budget={B}{TS}.preds.jsonl")
ALL=[(m,B) for m in ("q7","llama") for B in BS]
def avg(g,cells=ALL): return np.mean([g(*c) for c in cells],0)
def block(name,m,cells):
    print(f"\n## DedupPack - {name}: BGE-small | reranker | interaction (reranker - BGE)")
    for c in cells: 
        a=f("bge","dedup",*c)-f("bge",m,*c); b=f("rr","dedup",*c)-f("rr",m,*c); print(f"  {c[0]:5s} {c[1]:5d}: {ci(a)} | {ci(b)} | {ci(b-a)}")
    if len(cells)>1:
        for nm,cs in [("q7",[c for c in cells if c[0]=="q7"]),("llama",[c for c in cells if c[0]=="llama"]),("all",cells)]:
            a=avg(lambda *c:f("bge","dedup",*c)-f("bge",m,*c),cs); b=avg(lambda *c:f("rr","dedup",*c)-f("rr",m,*c),cs); print(f"  mean {nm}: {ci(a)} | {ci(b)} | {ci(b-a)}")
block("standard chunks","chunk",ALL); block("non-overlapping","non",ALL); block("sentence chunks","sent",ALL)
for B in BS: print(f"  B={B}, two readers: interaction",ci(avg(lambda *c:f("rr","dedup",*c)-f("rr","sent",*c)-f("bge","dedup",*c)+f("bge","sent",*c),[("q7",B),("llama",B)])))
old=v("test_preds2/run2_llama/sentchunk_budget=1024.preds.jsonl"); new=f("bge","sent","llama",1024); print("  llama 1024 rerun vs stored: %.2f %.2f, identical scores %.1f%%"%(mac(new),mac(old),100*np.mean(new==old)))
print("  interaction with the stored llama 1024 cell instead:",ci(avg(lambda *c:f("rr","dedup",*c)-f("rr","sent",*c)-f("bge","dedup",*c)+(old if c==("llama",1024) else f("bge","sent",*c)))))
print("\n## pre-registered: reranked sentence chunks + merging (padding 16)")
for m in ("sent","dedup","chunk","non"):
    print(f"  sentm16 - {m}:",*(f"{c[0]} {c[1]} {mac(f('rr','sentm16',*c)):.2f} {ci(f('rr','sentm16',*c)-f('rr',m,*c))} |" for c in ALL))
    for nm,cs in (("q7",ALL[:3]),("llama",ALL[3:]),("all",ALL)): print("     mean",nm,ci(avg(lambda *c:f("rr","sentm16",*c)-f("rr",m,*c),cs)))
x=avg(lambda *c:f("rr","sentm16",*c)-f("rr","sent",*c)); print("  per task, sentm16 - sent:",{t:round(float(x[i].mean()),2) for t,i in zip(T,IX)})
print("\n## ranker upgrade (reranker - BGE-small) per packer, six cells")
for m in ("chunk","dedup","non","sent"): print(f"  {m:6s}",ci(avg(lambda *c:f("rr",m,*c)-f("bge",m,*c))))
print("\n## under the reranker, six cells")
for a,b in (("sent","chunk"),("sent","non"),("non","chunk"),("dedup","chunk"),("dedup","non"),("dedup","sent")): print(f"  {a} - {b}:",ci(avg(lambda *c:f("rr",a,*c)-f("rr",b,*c))), "wins",sum(mac(f("rr",a,*c)-f("rr",b,*c))>0 for c in ALL),"/6")
print("\n## padding sweep, 1,024 tokens, two readers averaged")
def pad(m,r,s): return np.mean([v(f"round28/{t}/preds/pad_{m}_r={r}_stride={s}_budget=1024.preds.jsonl") for t in ("q7","llama")],0)
G={}
for r,s in ((16,64),(0,32),(8,32),(16,32),(32,32),(64,32)): G[r,s]=pad("dedup",r,s)-pad("chunk",r,s); print(f"  r={r:2d} stride={s}: chunk {mac(pad('chunk',r,s)):.2f} dedup {mac(pad('dedup',r,s)):.2f} {ci(G[r,s])}")
print("  gain(64)-gain(0):",ci(G[64,32]-G[0,32])," gain(64)-gain(16,stride64):",ci(G[64,32]-G[16,64])," gain(32)-gain(0):",ci(G[32,32]-G[0,32]))
print("  all six averaged:",ci(np.mean(list(G.values()),0)))
print("  default DedupPack - best-r chunks (q7 r=8, llama r=16):",ci(np.mean([v("round28/q7/preds/pad_dedup_r=32_stride=32_budget=1024.preds.jsonl")-v("round28/q7/preds/pad_chunk_r=8_stride=32_budget=1024.preds.jsonl"),v("round28/llama/preds/pad_dedup_r=32_stride=32_budget=1024.preds.jsonl")-v("round28/llama/preds/pad_chunk_r=16_stride=32_budget=1024.preds.jsonl")],0)))
for m in ("chunk","dedup"): print(f"  spread of {m} over r at stride 32:", *["%.2f"%(max(x)-min(x)) for x in [[mac(v(f'round28/{t}/preds/pad_{m}_r={r}_stride=32_budget=1024.preds.jsonl')) for r in (0,8,16,32,64)] for t in ("q7","llama")]])
