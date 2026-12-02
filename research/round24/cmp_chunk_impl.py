"""Compare Table 2 chunk packing (bge_chunk) with the Table 4 re-implementation (final_abl, no merge/sent/docorder)
instance by instance: same prediction? same score?"""
import glob, json
R = r"D:\BridgePack_backup_20261027\bridge1027\research"
T = "_budget=1024_2wikimqa-hotpotqa-multifieldqa_en-musique-narrativeqa-qasper.preds.jsonl"
PAIRS = {
    "llama": ("test_preds/llama/bge_chunk", "test_preds2/run4_llama/final_abl_seed_mode=1_sent=0_merge=0_docorder=0_backfill=1"),
    "q14": ("test_preds/qwen14/bge_chunk", "test_preds2/run4_qwen/final_abl_seed_mode=1_sent=0_merge=0_docorder=0_backfill=1"),
}


def load(stem):
    g = glob.glob(R + "\\" + stem.replace("/", "\\") + T)
    rows = {}
    for l in open(g[0], encoding="utf-8"):
        x = json.loads(l)
        rows[(x["task"], x["sample_id"])] = x
    return rows


for m, (a, b) in PAIRS.items():
    A, B = load(a), load(b)
    keys = sorted(set(A) & set(B))
    k0 = keys[0]
    print(m, "fields:", sorted(A[k0].keys()))
    pk = next((f for f in ("pred", "prediction", "answer_pred", "output") if f in A[k0]), None)
    same_pred = sum(A[k][pk] == B[k][pk] for k in keys) if pk else None
    same_score = sum(abs(float(A[k]["score"]) - float(B[k]["score"])) < 1e-9 for k in keys)
    ctx = next((f for f in ("packed_text", "context", "prompt") if f in A[k0]), None)
    same_ctx = sum(A[k][ctx] == B[k][ctx] for k in keys) if ctx else None
    print(f"  n={len(keys)} same prediction={same_pred} same score={same_score} same context={same_ctx}")
