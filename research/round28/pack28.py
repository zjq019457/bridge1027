"""Round 28 packing (CPU). Two experiments, both under the exact reader-token budget:
  pad  : chunk packing vs DedupPack at the SAME padding radius r (and stride), BGE-small ranking.
         Overlap of adjacent full windows = 1 - stride / (64 + 2r).
  rr   : reranker + simple chunking (non-overlapping 64-token spans; sentence chunks), scores from rr28.py.
Chunk packing here is packers.bge_chunk (top 64, rank order, backfill); DedupPack is packers.lex_rep (top 60).
usage: BP_TOK=TOKDIR python pack28.py OUTDIR JOB [JOB ...]
  JOB = pad:METHOD:RADIUS:STRIDE:BUDGET (METHOD chunk|dedup)  or  rr:UNIT:BUDGET (UNIT nonoverlap|sent)
Writes OUTDIR/out/<name>.jsonl (trace format of evalcov.py) and appends a summary line to OUTDIR/stats.jsonl."""
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent
sys.path.insert(0, str(RES))
import localpack as L  # noqa: E402
import packers as P  # noqa: E402
from bridgekv import evidence_text_packing as etp  # noqa: E402

_T, _RR = None, {}


def tok():
    global _T
    if _T is None:
        _T = L.HFLike(L.TOKDIR)
    return _T


def rr_cache(unit):
    if unit not in _RR:
        f = HERE / "cache" / f"rr_{unit}.jsonl"
        _RR[unit] = {r["key"]: r for r in map(json.loads, f.open(encoding="utf-8"))}
    return _RR[unit]


def cands_of(s, stride):
    c, pm = etp.build_candidate_spans(s["sample_id"], s["task"], s["question"], s["context"])
    if stride != 32:
        c = [x for x in c if (x.start_token - int(pm[x.page_id]["start_token"])) % stride == 0]
    return c, pm


def admit(prefix, units, B):
    """Rank-order admission with backfill; returns the admitted units."""
    t, got = tok(), []
    for u in units:
        if len(t("\n\n".join([prefix, *got, u]).strip()).input_ids) <= B:
            got.append(u)
    return got


def pack(s, job):
    t, q, prefix = tok(), s["question"], etp._prefix(s["question"], False)
    kind = job[0]
    if kind == "pad":
        _, method, r, stride, B = job
        c, pm = cands_of(s, stride)
        if not c:
            return P._emit(t, q, [], B)
        sims = P._bge_sims(s) or {}
        if method == "chunk":
            ranked = sorted(c, key=lambda x: -sims.get(x.span_id, 0.0))[:64]
            units = [etp._expanded_piece(x, pm, r, role="support", use_tags=False)[0] for x in ranked]
            return P._emit(t, q, admit(prefix, units, B), B)
        pri = sorted(c, key=lambda x: (-sims.get(x.span_id, 0.0), x.source_order_index))[:60]
        return P._admit(t, s, pri, pm, B, r, 1)
    _, unit, B = job
    rec = rr_cache(unit)[f"{s['task']}/{s['sample_id']}"]
    return P._emit(t, q, admit(prefix, rec["units"][:60], B), B)


def dup(words, n=8):
    seen, d = set(), 0
    for i in range(len(words) - n + 1):
        g = tuple(words[i:i + n])
        if g in seen:
            d += 1
        else:
            seen.add(g)
    return d, len(words)


def work(a):
    s, job = a
    text = pack(s, job)
    pre = etp._prefix(s["question"], False)
    ev = text[len(pre):] if text.startswith(pre) else text
    nt = L.norm(text)
    return {"task": s["task"], "sample_id": s["sample_id"], "cov": any(L.norm(x) and L.norm(x) in nt for x in s["answers"]),
            "ntok": len(tok()(text).input_ids), "dup": dup(ev.split()), "packed_text": text,
            "question": s["question"], "answers": s["answers"]}


def name(job):
    if job[0] == "pad":
        return "pad_%s_r=%d_stride=%d_budget=%d" % job[1:]
    return "rr_%s_budget=%d" % job[1:]


if __name__ == "__main__":
    out = Path(sys.argv[1]); (out / "out").mkdir(parents=True, exist_ok=True)
    jobs = [tuple(int(x) if x.lstrip("-").isdigit() else x for x in a.split(":")) for a in sys.argv[2:]]
    S = L.load_samples()
    lim = int(os.environ.get("LIMIT", "0"))
    S = S[::max(1, len(S) // lim)][:lim] if lim else S
    with Pool(int(os.environ.get("PROCS", "12"))) as p:
        for job in jobs:
            f = out / "out" / f"{name(job)}.jsonl"
            if f.exists():
                continue
            t0 = time.time()
            R = p.map(work, [(s, job) for s in S], chunksize=4)
            tmp = f.with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8") as g:
                for r in R:
                    g.write(json.dumps(r) + "\n")
            tmp.rename(f)
            st = {"name": name(job), "n": len(R), "dup": round(100 * sum(r["dup"][0] for r in R) / sum(r["dup"][1] for r in R), 2),
                  "cov": round(100 * sum(r["cov"] for r in R) / len(R), 2), "tok": round(sum(r["ntok"] for r in R) / len(R), 1),
                  "max": max(r["ntok"] for r in R), "sec": round(time.time() - t0)}
            assert st["max"] <= job[-1], st
            print(json.dumps(st), flush=True)
            with (out / "stats.jsonl").open("a") as g:
                g.write(json.dumps(st) + "\n")
