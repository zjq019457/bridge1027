"""How does a change in answer coverage relate to the F1 change?  BGE-small, 1,024 tokens, contexts packed with the Qwen tokenizer,
F1 averaged over Qwen2.5-7B/14B/32B; coverage searched in the evidence only (question prefix removed)."""
import json,sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent; R=H.parent; TS="_budget=1024_2wikimqa-hotpotqa-multifieldqa_en-musique-narrativeqa-qasper.preds.jsonl"
def load(p,f="score"): return {(r["task"],str(r["sample_id"])):r[f] for r in map(json.loads,open(R/p,encoding="utf-8"))}
P={(r["task"],str(r["sample_id"])):r for r in map(json.loads,open(H/"packed1024.jsonl",encoding="utf-8"))}; K=sorted(P); assert len(K)==1150
D={"7B":("test_preds/qwen",)*2,"14B":("test_preds/qwen14",)*2,"32B":("test_preds2/run7_q32","test_preds2/run8_q32")}
C=np.array([[d[k] for k in K] for a,b in D.values() for d in [load(f"{a}/bge_chunk{TS}")]]); X=np.array([[d[k] for k in K] for a,b in D.values() for d in [load(f"{b}/lex_rep_seed_mode=1_sent=1{TS}")]])
T=sorted({k[0] for k in K}); nt={t:sum(k[0]==t for k in K) for t in T}; w=np.array([1/(6*nt[k[0]]) for k in K])
g=np.array([(P[k]["cov_chunk"],P[k]["cov_dedup"]) for k in K]); c,x=C.mean(0),X.mean(0)
print("coverage %.2f %.2f"%tuple(100*g.mean(0)),"macro gain %.2f"%((x-c)@w))
tot=(x-c)@w
for n,m in (("gained",~g[:,0]&g[:,1]),("lost",g[:,0]&~g[:,1]),("both",g[:,0]&g[:,1]),("neither",~g[:,0]&~g[:,1])):
    print(f"{n:8s} n={m.sum():4d} chunk {c[m].mean():.2f} dedup {x[m].mean():.2f} contribution {((x-c)*w)[m].sum():+.2f} ({100*((x-c)*w)[m].sum()/tot:.0f}%) per model",[f"{(X[i]-C[i])[m].mean():+.1f}" for i in range(3)], {t:int(sum(m[j] for j,k in enumerate(K) if k[0]==t)) for t in T})
m=g[:,0]!=g[:,1]; rng=np.random.default_rng(20260701); IX=[np.array([i for i,k in enumerate(K) if k[0]==t]) for t in T]
B=[sum(((x-c)*mm)[i][rng.integers(0,len(i),(10000,len(i)))].mean(1) for i in IX)/6 for mm in (m,~m)]
print("changed: %.2f"%(((x-c)*m)@w),np.percentile(B[0],[2.5,97.5]).round(2),"unchanged: %.2f"%(((x-c)*~m)@w),np.percentile(B[1],[2.5,97.5]).round(2))
for k in K:
    r=P[k]
    if "Gretchen" in r["question"]:
        print(k,r["question"],r["answers"],r["cov_chunk"],r["cov_dedup"],r["ntok_chunk"],r["ntok_dedup"])
        for q in ("chunk","dedup"):
            z=r[q].split(); s=set(); d=0
            for i in range(len(z)-7):
                u=tuple(z[i:i+8]); d+=u in s; s.add(u)
            print(q,"repeated 8-word sequences",d,"| 'Schubert' x",r[q].count("Schubert")); 
            import re; print("   ",[y.strip()[:230] for y in re.split(r"(?<=[.])\s",r[q].replace("\n"," ")) if re.search("Gretchen|died|Vienna",y)][:14])
        for n,(a,b) in D.items(): print(n,"chunk:",load(f"{a}/bge_chunk{TS}","prediction")[k],"| dedup:",load(f"{b}/lex_rep_seed_mode=1_sent=1{TS}","prediction")[k])
        print("llama",load(f"test_preds/llama/bge_chunk{TS}","prediction")[k],"|",load(f"test_preds/llama/lex_rep_seed_mode=1_sent=1{TS}","prediction")[k])
