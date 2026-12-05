import sys; sys.argv=[sys.argv[0]]
exec(open("r25_stats.py",encoding="utf-8").read().split("for arg in sys.argv")[0])
TSs="_2wikimqa-hotpotqa-multifieldqa_en-musique-narrativeqa-qasper.preds.jsonl"
# Phi anchors
P=HERE/"g_phi"/"preds"
dp,no,ch=[load(P/(s+TSs)) for s in ("lex_rep_seed_mode=1_sent=1_budget=1024","nonoverlap_budget=1024","bge_chunk_budget=1024")]
print(f"\nPhi B=1024: chunk {macro(ch):.2f} nonoverlap {macro(no):.2f} DedupPack {macro(dp):.2f}  DP-NO {boot(dp,no)}  DP-chunk {boot(dp,ch)}  NO-chunk {boot(no,ch)}")
for tag,t2 in (("x_q7","test_preds/qwen"),("x_llama","test_preds/llama")):
    X=HERE/tag/"preds"; print("\n=====",tag)
    steps=[("chunk packing (Table 2)", R/t2/("bge_chunk_budget=1024"+TSs)),
           ("chunk packing (rerun)", X/("bge_chunk_budget=1024"+TSs))]
    for c,n in (("sent=0_merge=0_docorder=0","+ exact-token admission/backfill"),("sent=0_merge=1_docorder=0","+ merging"),
                ("sent=0_merge=1_docorder=1","+ document order"),("sent=1_merge=1_docorder=1","+ sentence padding (= DedupPack)")):
        steps.append((n, X/f"final_abl_seed_mode=1_{c}_backfill=1_budget=1024{TSs}"))
    prev=None
    for n,f in steps:
        d=load(f); print(f"{n:38s} {macro(d):6.2f}" + (f"  step {boot(d,prev)}" if prev and 'rerun' not in n else "")); 
        if 'rerun' not in n: prev=d
    full=load(steps[-1][1]); print(f"DedupPack vs chunk (Table2): {boot(full, load(steps[0][1]))}")
    for B in (512,1024,2048):
        de=load(X/f"density_pack_seed_mode=1_sent=1_budget={B}{TSs}"); dpk=load(R/t2/f"lex_rep_seed_mode=1_sent=1_budget={B}{TSs}")
        print(f"B={B}: cost-benefit greedy {macro(de):6.2f}  DedupPack {macro(dpk):6.2f}  DP-greedy {boot(dpk,de)}")
