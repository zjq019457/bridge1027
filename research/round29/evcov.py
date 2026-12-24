"""Answer coverage with and without the 'Question: ...' prefix in the searched text (BGE-small, Qwen tokenizer)."""
import json,os,sys
os.environ["BP_ENC"]="bge"
from pathlib import Path
from multiprocessing import Pool
sys.path.insert(0,str(Path(__file__).resolve().parent.parent)); os.chdir(Path(__file__).resolve().parent.parent)
import localpack as L
from localpack import norm
_t=None
def one(s):
    global _t
    import packers as P
    from bridgekv import evidence_text_packing as etp
    if _t is None: _t=L.HFLike(L.TOKDIR)
    pre=etp._prefix(s["question"],False); A=[norm(a) for a in s["answers"] if norm(a)]; o={}
    for B in (512,1024,2048):
        for n,x in (("chunk",P.bge_chunk(s,_t,budget=B)),("dedup",P.lex_rep(s,_t,budget=B,seed_mode=1,sent=1))):
            assert x.startswith(pre); f,e=norm(x),norm(x[len(pre):]); o[n,B]=(any(a in f for a in A),any(a in e for a in A))
    return o
if __name__=="__main__":
    S=L.load_samples()
    with Pool(8) as p: R=p.map(one,S,chunksize=8)
    for B in (512,1024,2048):
        r={n:[100*sum(x[n,B][j] for x in R)/len(R) for j in (0,1)] for n in ("chunk","dedup")}
        print(B,"with question: chunks %.2f dedup %.2f gain %+.2f | evidence only: chunks %.2f dedup %.2f gain %+.2f"%(r["chunk"][0],r["dedup"][0],r["dedup"][0]-r["chunk"][0],r["chunk"][1],r["dedup"][1],r["dedup"][1]-r["chunk"][1]))
