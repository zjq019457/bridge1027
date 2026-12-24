"""Round 29 (CPU): does chunk packing change if it considers the top 60 spans instead of the top 64?
One greedy pass; the context after rank 60 is the top-60 context, after rank 64 the top-64 context.
usage: BP_ENC=bge BP_TOK=.. python depth.py NAME RANKER(bge|hyb) [RADIUS STRIDE]   (budgets 512/1024/2048)
Writes changed_NAME.jsonl: one row per instance and budget whose context differs."""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import localpack as L, packers as P
from bridgekv import evidence_text_packing as etp
_T = None
def work(z):
    global _T
    s, ranker, r, stride, budgets = z
    if _T is None: _T = L.HFLike(L.TOKDIR)
    q = s["question"]; c, pm = etp.build_candidate_spans(s["sample_id"], s["task"], q, s["context"])
    if stride != 32: c = [x for x in c if (x.start_token - int(pm[x.page_id]["start_token"])) % stride == 0]
    if ranker == "hyb":
        sd = P._seed(s, c, 2) if c else {}; ranked = sorted(c, key=lambda x: (-sd[x.span_id], x.source_order_index))
    else:
        sims = P._bge_sims(s) or {}; ranked = sorted(c, key=lambda x: -sims.get(x.span_id, 0.0))
    units = [etp._expanded_piece(x, pm, r, role="support", use_tags=False)[0] for x in ranked[:64]]
    pre = etp._prefix(q, False); out = []; lp = len(_T(pre).input_ids); ln = [len(_T(u).input_ids) for u in units]
    for B in budgets:
        got, at60, ix = [], None, []
        for i, u in enumerate(units):
            if i == 60: at60 = list(got)
            # tokenise the whole context only near the limit: summed unit lengths are within a few tokens of it
            est = lp + sum(ln[j] + 1 for j in ix) + ln[i] + 1
            if est <= B - 60 or (est < B + 60 and len(_T("\n\n".join([pre, *got, u]).strip()).input_ids) <= B): got.append(u); ix.append(i)
        if at60 is None: at60 = list(got)
        a, b = P._emit(_T, q, at60, B), P._emit(_T, q, got, B)
        out.append({"key": f"{s['task']}/{s['sample_id']}", "B": B, "spans": len(c), "changed": a != b, "n60": len(at60), "n64": len(got), "t60": a, "t64": b})
    return out
if __name__ == "__main__":
    name, ranker = sys.argv[1:3]; r, st = (int(x) for x in sys.argv[3:5]) if len(sys.argv) > 4 else (32, 32)
    S = L.load_samples(); bud = (1024,) if (r, st) != (32, 32) else (512, 1024, 2048)
    with Pool(int(os.environ.get("PROCS", "4"))) as p:
        R = [x for y in p.imap(work, [(s, ranker, r, st, bud) for s in S], chunksize=8) for x in y]
    with open(HERE / f"changed_{name}.jsonl", "w", encoding="utf-8") as f:
        for x in R:
            if x["changed"]: f.write(json.dumps(x) + "\n")
    ref = os.environ.get("REF")
    if ref:
        T = {(d["task"], str(d["sample_id"])): d["packed_text"] for d in map(json.loads, open(ref, encoding="utf-8"))}
        m = [x for x in R if x["B"] == 1024]; print(name, "reproduces stored top-64 contexts:", sum(T[tuple(x["key"].split("/", 1))] == x["t64"] for x in m), "/", len(m))
    for B in bud:
        m = [x for x in R if x["B"] == B]; print(name, f"r={r} stride={st} B={B}: changed {sum(x['changed'] for x in m)}/{len(m)}", "docs with >60 spans", sum(x["spans"] > 60 for x in m), flush=True)
