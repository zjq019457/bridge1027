"""Pack the 1,150 test contexts at 1,024 tokens (BGE-small, Qwen tokenizer); save evidence text and evidence-only coverage."""
import json,os,sys
os.environ["BP_ENC"]="bge"
from pathlib import Path
from multiprocessing import Pool
H=Path(__file__).resolve().parent; sys.path.insert(0,str(H.parent)); os.chdir(H.parent)
import localpack as L
from localpack import norm
_t=None
def one(s):
    global _t
    import packers as P
    from bridgekv import evidence_text_packing as etp
    if _t is None: _t=L.HFLike(L.TOKDIR)
    pre=etp._prefix(s["question"],False); A=[norm(a) for a in s["answers"] if norm(a)]; r={"task":s["task"],"sample_id":s["sample_id"],"question":s["question"],"answers":s["answers"]}
    for n,x in (("chunk",P.bge_chunk(s,_t,budget=1024)),("dedup",P.lex_rep(s,_t,budget=1024,seed_mode=1,sent=1))):
        e=x[len(pre):]; r[n]=e; r["cov_"+n]=any(a in norm(e) for a in A); r["ntok_"+n]=len(_t(x).input_ids)
    return r
if __name__=="__main__":
    S=L.load_samples()
    with Pool(12) as p, open(H/"packed1024.jsonl","w",encoding="utf-8") as f:
        for r in p.imap(one,S,chunksize=6): f.write(json.dumps(r)+"\n"); f.flush()
    print("DONE")
