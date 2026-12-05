"""Per-instance rows for the mainstream pilot (from the cached rankings in pm_cache/), and the packed texts in the
evalcov format so they can be generated on the GPU.  Qwen tokenizer.
usage: python pm_rows.py PIPE [PIPE ...]   -> pm_rows/<pipe>@<B>_<mode>.jsonl  and  pm_out/ms_<pipe>_<mode>_budget=<B>_<tasks>.jsonl"""
import json, os, pickle, sys
from multiprocessing import Pool
from pathlib import Path

RES = Path(os.environ.get("BP_ROOT", "D:/BridgePack_backup_20261027")) / "bridge1027/research"
sys.path.insert(0, str(RES))
import localpack as L  # noqa: E402
from bridgekv import evidence_text_packing as etp  # noqa: E402

HERE = Path(os.environ.get("PM_HERE", Path(__file__).parent))
ROWS, OUTD = HERE / "pm_rows", HERE / "pm_out"
TASKS = "2wikimqa-hotpotqa-multifieldqa_en-musique-narrativeqa-qasper"
_T = None


def tok():
    global _T
    if _T is None:
        _T = L.HFLike(L.TOKDIR)
    return _T


def fits(prefix, pieces, B):
    return len(tok()("\n\n".join([prefix, *pieces]).strip()).input_ids) <= B


def merged(doc, rngs):
    iv = sorted(rngs); m = [list(iv[0])]
    for a, b in iv[1:]:
        if a <= m[-1][1]:
            m[-1][1] = max(m[-1][1], b)
        else:
            m.append([a, b])
    return [doc[a:b] for a, b in m]


def dup(text):
    w = text.split(); seen = set(); d = 0
    for i in range(len(w) - 7):
        g = tuple(w[i:i + 8]); d += g in seen; seen.add(g)
    return d, len(w)


def work(arg):
    s, rngs, B, mode = arg
    doc, prefix = s["context"], etp._prefix(s["question"], False)
    sel = []
    for r in rngs:
        trial = sel + [r]
        pieces = [doc[a:b] for a, b in trial] if mode == "std" else merged(doc, trial)
        if fits(prefix, pieces, B):
            sel = trial
    pieces = ([doc[a:b] for a, b in sel] if mode == "std" else merged(doc, sel)) if sel else []
    ev = "\n\n".join(pieces)
    text = "\n\n".join([prefix, *pieces]).strip()
    d, w = dup(ev)
    nev = L.norm(ev)
    cov = int(any(L.norm(a) and L.norm(a) in nev for a in s["answers"]))
    # characters of the document covered by the selected ranges (distinct text actually shown)
    uniq = sum(len(p) for p in merged(doc, sel)) if sel else 0
    return ({"task": s["task"], "sample_id": s["sample_id"], "dup": d, "words": w, "cov": cov,
             "ntok": len(tok()(text).input_ids), "pieces": len(pieces), "chars": len(ev), "uniq_chars": uniq},
            {"task": s["task"], "sample_id": s["sample_id"], "cov": bool(cov), "ntok": len(tok()(text).input_ids),
             "packed_text": text, "question": s["question"], "answers": s["answers"]})


def main():
    samples = L.load_samples()
    ROWS.mkdir(exist_ok=True); OUTD.mkdir(exist_ok=True)
    for pipe in sys.argv[1:]:
        R = pickle.load(open(Path(__file__).parent / "pm_cache" / f"{pipe}_{len(samples)}.pkl", "rb"))
        for B in (512, 1024, 2048):
            for mode in ("std", "dedup"):
                f = ROWS / f"{pipe}@{B}_{mode}.jsonl"
                if f.exists():
                    continue
                with Pool(int(os.environ.get("PROCS", "8"))) as p:
                    res = p.map(work, [(s, r[0], B, mode) for s, r in zip(samples, R)], chunksize=4)
                with (OUTD / f"ms_{pipe}_{mode}_budget={B}_{TASKS}.jsonl").open("w", encoding="utf-8") as g:
                    for _, o in res:
                        g.write(json.dumps(o) + "\n")
                with f.open("w", encoding="utf-8") as g:
                    for r, _ in res:
                        g.write(json.dumps(r) + "\n")
                print(pipe, B, mode, "cov", round(100 * sum(r["cov"] for r, _ in res) / len(res), 1), flush=True)


if __name__ == "__main__":
    main()
