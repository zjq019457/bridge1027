"""Worst case for the top-64 -> top-60 change: give every changed instance a perfect chunk-packing score."""
import json, glob
from collections import defaultdict
ld=lambda p:{(d['task'],str(d['sample_id'])):d['score'] for d in map(json.loads,open(p,encoding='utf-8'))}
gain={}
for nm,pat in [('bge','bge_chunk_budget=%d_2wiki'),('hyb','hyb_chunk_budget=%d')]:
    C=defaultdict(list)
    for l in open(f'round29/changed_{nm}_qwen.jsonl',encoding='utf-8'): x=json.loads(l); C[x['B']].append(tuple(x['key'].split('/',1)))
    for B in (512,1024,2048):
        for f in sorted(set(glob.glob(f'**/*{pat%B}*.preds.jsonl',recursive=True))):
            if 'llama' in f or 'bgel_' in f or 'round28' in f or f.split('/')[-1].split('\\')[-1][:3]!=nm: continue
            s=ld(f)
            if len(s)!=1150: continue
            n=defaultdict(int)
            for k in s: n[k[0]]+=1
            print(nm,B,f.replace('\\','/')[:45],'F1 %.2f'%(sum(v/n[k[0]]/6 for k,v in s.items())),'changed',len(C[B]),'max rise %.2f'%sum((100-s[k])/n[k[0]]/6 for k in C[B]))
