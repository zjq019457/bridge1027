"""Round 28, final test run (rule fixed on the development split): reranked sentence chunks + merging, padding 16 only.
usage: BP_TOK=.. python test28.py OUTDIR"""
import json, os, sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import dev28 as D
L, P, etp, HERE = D.L, D.P, D.etp, D.HERE
_T = None


def order(rec, S, iv):
    pos = defaultdict(list)
    for i, (a, b) in enumerate(iv): pos[" ".join(S[a:b])].append(i)
    return [pos[u].pop(0) for u in rec["units"][:60]]      # KeyError/IndexError if the chunks differ


def work(z):
    global _T
    s, rec, B = z
    if _T is None: _T = L.HFLike(L.TOKDIR)
    S, iv = D.chunks(s["context"]); q = s["question"]; pre = etp._prefix(q, False); sel = []
    for i in order(rec, S, iv):
        if len(_T("\n\n".join([pre, *D.ranges(S, iv, sel + [i], 16)]).strip()).input_ids) <= B: sel.append(i)
    text = P._emit(_T, q, D.ranges(S, iv, sel, 16), B); nt = L.norm(text)
    return {"task": s["task"], "sample_id": s["sample_id"], "cov": any(L.norm(a) and L.norm(a) in nt for a in s["answers"]),
            "ntok": len(_T(text).input_ids), "packed_text": text, "question": q, "answers": s["answers"]}


if __name__ == "__main__":
    out = Path(sys.argv[1]) / "out"; out.mkdir(parents=True, exist_ok=True)
    C = {r["key"]: r for r in map(json.loads, (HERE / "cache/rr_sent.jsonl").open(encoding="utf-8"))}; T = L.load_samples()
    with Pool(int(os.environ.get("PROCS", "4"))) as p:
        for B in (512, 1024, 2048):
            R = p.map(work, [(s, C[f"{s['task']}/{s['sample_id']}"], B) for s in T], chunksize=4); assert len(R) == 1150 and max(r["ntok"] for r in R) <= B
            f = out / f"rr_sentm16_budget={B}.jsonl"; f.with_suffix(".tmp").write_text("".join(json.dumps(r) + "\n" for r in R), encoding="utf-8"); f.with_suffix(".tmp").rename(f)
            print("sentm16", B, "cov %.2f tok %.1f" % (100 * sum(r["cov"] for r in R) / 1150, sum(r["ntok"] for r in R) / 1150), flush=True)
