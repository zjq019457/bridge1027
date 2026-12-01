"""Duplicated share (Table 1 / Table 4 'Dup.') of packed contexts, recomputed locally on CPU with the Qwen tokenizer.
Dup.: share of packed words that start an 8-word sequence already present earlier in the same context.
usage: python dup_controls.py CONFIG [CONFIG ...]   (configs below; budget suffix @512/@2048 optional)
Writes per-config results to dup_results.jsonl next to this script."""
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

RES = Path(os.environ.get("BP_ROOT", "D:/BridgePack_backup_20261027")) / "bridge1027/research"
sys.path.insert(0, str(RES))
import localpack as L  # noqa: E402  (also puts the bridgekv sources on sys.path)
import packers as P  # noqa: E402
from bridgekv import evidence_text_packing as etp  # noqa: E402

CONFIGS = {
    "bge_chunk": lambda s, t, B: P.bge_chunk(s, t, budget=B),
    "pair": lambda s, t, B: P.bp_main(s, t, budget=B),
    "sentpack_lex": lambda s, t, B: P.lex_rep(s, t, budget=B, seed_mode=0, sent=1),
    "dp_bge": lambda s, t, B: P.lex_rep(s, t, budget=B, seed_mode=1, sent=1),
    "abl_chunk": lambda s, t, B: P.final_abl(s, t, budget=B, seed_mode=1, sent=0, merge=0, docorder=0, backfill=1),
    "abl_merge": lambda s, t, B: P.final_abl(s, t, budget=B, seed_mode=1, sent=0, merge=1, docorder=0, backfill=1),
    "abl_doc": lambda s, t, B: P.final_abl(s, t, budget=B, seed_mode=1, sent=0, merge=1, docorder=1, backfill=1),
    "abl_nobf": lambda s, t, B: P.final_abl(s, t, budget=B, seed_mode=1, sent=1, merge=1, docorder=1, backfill=0),
    "abl_nomerge": lambda s, t, B: P.final_abl(s, t, budget=B, seed_mode=1, sent=1, merge=0, docorder=1, backfill=1),
    "mmr": lambda s, t, B: P.mmr_pack(s, t, budget=B, seed_mode=1),
    "skip": lambda s, t, B: P.dedup_skip(s, t, budget=B, seed_mode=1),
}

_TOK = None


def dup_stats(words, n=8):
    seen, dup = set(), 0
    for i in range(len(words) - n + 1):
        g = tuple(words[i:i + n])
        if g in seen:
            dup += 1
        else:
            seen.add(g)
    return dup, len(words)


def work(arg):
    global _TOK
    if _TOK is None:
        _TOK = L.HFLike(L.TOKDIR)
    cfg, B, s = arg
    text = CONFIGS[cfg](s, _TOK, B)
    pre = etp._prefix(s["question"], False)
    ev = text[len(pre):] if text.startswith(pre) else text
    ntok = len(_TOK(text).input_ids)
    out = {"key": f"{s['task']}/{s['sample_id']}", "ntok": ntok}
    for name, t in (("ev", ev), ("full", text)):
        w = t.split()
        out[name] = dup_stats(w)
        out[name + "_lc"] = dup_stats(t.lower().split())
    return out


def main():
    samples = L.load_samples()
    lim = int(os.environ.get("DUP_LIMIT", "0")) or len(samples)
    samples = samples[:lim]
    procs = int(os.environ.get("DUP_PROCS", "8"))
    outp = Path(__file__).with_name("dup_results.jsonl")
    for spec in sys.argv[1:]:
        cfg, _, b = spec.partition("@")
        B = int(b or 1024)
        t0 = time.time()
        with Pool(procs) as pool:
            rows = pool.map(work, [(cfg, B, s) for s in samples], chunksize=4)
        summ = {"cfg": cfg, "budget": B, "n": len(rows), "tok": round(sum(r["ntok"] for r in rows) / len(rows))}
        for v in ("ev", "full", "ev_lc", "full_lc"):
            summ[v + "_mean"] = round(100 * sum(r[v][0] / max(r[v][1], 1) for r in rows) / len(rows), 2)
            summ[v + "_pool"] = round(100 * sum(r[v][0] for r in rows) / max(sum(r[v][1] for r in rows), 1), 2)
        summ["sec"] = round(time.time() - t0)
        print(json.dumps(summ), flush=True)
        with outp.open("a", encoding="utf-8") as f:
            f.write(json.dumps(summ) + "\n")


if __name__ == "__main__":
    main()
