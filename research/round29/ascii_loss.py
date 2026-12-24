"""How much text does the regex tokeniser drop (letters outside A-Z, a-z, digits)?  Source contexts of the LongBench test tasks."""
import json,re,sys
from pathlib import Path
from collections import Counter
R=Path(__file__).resolve().parent.parent; TOK=re.compile(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?|[^\w\s]",re.UNICODE)
tot=lost=n=anyl=au=ans=ansl=0; C=Counter()
for t in "2wikimqa hotpotqa multifieldqa_en musique narrativeqa qasper".split():
    a=b=0
    for l in open(R/f"data/longbench/{t}.jsonl",encoding="utf-8"):
        s=json.loads(l); c=s["context"]; k=sum(map(len,re.findall(r"\S+",c))); u="".join(TOK.findall(c)); d=k-len(u); a+=k; b+=d; n+=1; anyl+=d>0
        C.update(ch for ch in c if ch.isalnum() and not ch.isascii() or ch=="_")
        L=[x for x in s["answers"] if x]; ans+=1; ansl+=any("".join(re.findall(r"\S",x))!="".join(TOK.findall(x)) for x in L)
    print(t,"dropped %.3f%% of non-space characters"%(100*b/a)); tot+=a; lost+=b
print("all %.3f%%; contexts with any drop %d/%d; instances with a gold answer containing a dropped character %d/%d"%(100*lost/tot,anyl,n,ansl,ans)); print(C.most_common(15))
