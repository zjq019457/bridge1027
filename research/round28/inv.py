import json,glob,os,sys
from collections import defaultdict
for f in sorted(glob.glob("test_preds*/**/*.preds.jsonl",recursive=True)+glob.glob("round2[4-8]/**/*.preds.jsonl",recursive=True)):
    f=f.replace("\\","/"); b=os.path.basename(f)
    if "pulled" in f or "/dev_" in f or "_inf" in b or not any(k in b for k in ("sentchunk","nonoverlap","bge_chunk","lex_rep_seed_mode=1","pad_","rr_")): continue
    by=defaultdict(list)
    for r in map(json.loads,open(f,encoding="utf-8")): by[r["task"]].append(r["score"])
    print("%.2f"%(sum(sum(v)/len(v) for v in by.values())/len(by)),len(by),sum(map(len,by.values())),f.replace("_2wikimqa-hotpotqa-multifieldqa_en-musique-narrativeqa-qasper",""))
