"""DedupPack - sentence chunks with BGE-small, six cells, using the stored Llama 1,024 sentence-chunk run (the one reported in Table 2)."""
import io,contextlib,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"round28"))
with contextlib.redirect_stdout(io.StringIO()): from interact28 import *
S=lambda *c: old if c==("llama",1024) else f("bge","sent",*c)
print("BGE-small, DedupPack - sentence chunks:",ci(avg(lambda *c:f("bge","dedup",*c)-S(*c))))
print("reranker:",ci(avg(lambda *c:f("rr","dedup",*c)-f("rr","sent",*c))))
print("shift:",ci(avg(lambda *c:f("rr","dedup",*c)-f("rr","sent",*c)-f("bge","dedup",*c)+S(*c))))
print("shift per cell:",[round(float(mac(f("rr","dedup",*c)-f("rr","sent",*c)-f("bge","dedup",*c)+S(*c))),2) for c in ALL])
_x=avg(lambda *c:f("rr","dedup",*c)-f("rr","sent",*c)-f("bge","dedup",*c)+S(*c))
print("shift per task:",{t:round(float(_x[i].mean()),2) for t,i in zip(T,IX)})
_n=[(float(d[i].mean())) for c in ALL for d in [f("rr","dedup",*c)-f("rr","sent",*c)-f("bge","dedup",*c)+S(*c)] for i in IX]
print("reader x budget x task cells with a negative shift:",sum(x<0 for x in _n),"/",len(_n))
