"""Non-overlapping chunk packing (tuned baseline): 64-token spans with stride 64, no padding, BGE-small ranking,
admitted in rank order and skipped when they do not fit (exact budget).  Writes the evalcov trace format.
usage: (cd RUN_DIR && BP_TOK=... python ../nonoverlap.py BUDGET)  -> out/nonoverlap_budget=B_<tasks>.jsonl"""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path

RES = Path(os.environ.get("BP_ROOT", "D:/BridgePack_backup_20261027")) / "bridge1027/research"
sys.path.insert(0, str(RES))
import localpack as L  # noqa: E402
import packers as P  # noqa: E402
from bridgekv import evidence_text_packing as etp  # noqa: E402

TASKS = "2wikimqa-hotpotqa-multifieldqa_en-musique-narrativeqa-qasper"
_T = None


def work(arg):
    global _T
    if _T is None:
        _T = L.HFLike(L.TOKDIR)
    s, B = arg
    cands, pm = etp.build_candidate_spans(s["sample_id"], s["task"], s["question"], s["context"])
    cands = [c for c in cands if (c.start_token - int(pm[c.page_id]["start_token"])) % 64 == 0]
    sims = P._bge_sims(s) or {}
    ranked = sorted(cands, key=lambda c: -sims.get(c.span_id, 0.0))
    prefix = etp._prefix(s["question"], False)
    pieces = []
    for c in ranked:
        piece, _ = etp._expanded_piece(c, pm, 0, role="support", use_tags=False)
        if len(_T("\n\n".join([prefix, *pieces, piece]).strip()).input_ids) <= B:
            pieces.append(piece)
    text = "\n\n".join([prefix, *pieces]).strip()
    cov = any(L.norm(a) and L.norm(a) in L.norm(text) for a in s["answers"])
    return {"task": s["task"], "sample_id": s["sample_id"], "cov": cov, "ntok": len(_T(text).input_ids),
            "packed_text": text, "question": s["question"], "answers": s["answers"]}


if __name__ == "__main__":
    B = int(sys.argv[1])
    samples = L.load_samples()
    with Pool(int(os.environ.get("PROCS", "16"))) as p:
        res = p.map(work, [(s, B) for s in samples], chunksize=4)
    Path("out").mkdir(exist_ok=True)
    with open(f"out/nonoverlap_budget={B}_{TASKS}.jsonl", "w", encoding="utf-8") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    print("nonoverlap", B, "cov", round(100 * sum(r["cov"] for r in res) / len(res), 1), "maxtok", max(r["ntok"] for r in res))
