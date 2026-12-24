"""Round 28, development split (584 instances): does merging help on top of reranked sentence chunks?
Fixed before the run: candidates = padding radius 0/16/32; pick the radius with the best mean over 2 readers x 3 budgets;
it goes to the test set only if its 3-budget mean is above plain reranked sentence chunks on BOTH readers.
  python dev28.py rr                       (GPU; BGE_PATH, RR_PATH) -> cache/rr_dev.jsonl, round28/cache/rrdev_sent.jsonl
  BP_ENC=rr BP_TOK=.. python dev28.py pack OUTDIR
  python dev28.py report DIR [DIR ...]"""
import json, os, re, sys, time
from multiprocessing import Pool
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import localpack as L  # noqa: E402
import packers as P  # noqa: E402
from bridgekv import evidence_text_packing as etp  # noqa: E402
SPLIT = re.compile(r"(?<=[.?!])\s+")
LIM = int(os.environ.get("LIMIT", 10**9))
BUDGETS = (512, 1024, 2048)


def chunks(ctx, maxw=64):
    """Same chunks as rr28.sent_chunks, as sentence intervals [a, b)."""
    S = SPLIT.split(ctx); out, a, n = [], 0, 0
    for i, s in enumerate(S):
        w = len(s.split())
        if i > a and n + w > maxw:
            out.append((a, i)); a, n = i, 0
        n += w
    if a < len(S):
        out.append((a, len(S)))
    return S, out


def do_rr():
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    bt = AutoTokenizer.from_pretrained(os.environ["BGE_PATH"]); bm = AutoModel.from_pretrained(os.environ["BGE_PATH"]).cuda().half().eval()
    rt = AutoTokenizer.from_pretrained(os.environ["RR_PATH"])
    rm = AutoModelForSequenceClassification.from_pretrained(os.environ["RR_PATH"], torch_dtype=torch.float16).cuda().eval()

    @torch.no_grad()
    def enc(x):
        r = []
        for i in range(0, len(x), 256):
            b = bt(x[i:i + 256], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            r.append(torch.nn.functional.normalize(bm(**b).last_hidden_state[:, 0].float(), dim=-1))
        return torch.cat(r)

    @torch.no_grad()
    def rerank(q, x):
        sc = []
        for i in range(0, len(x), 50):
            b = rt([[q, t] for t in x[i:i + 50]], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            sc += rm(**b).logits.view(-1).float().tolist()
        return sc
    f1, f2 = HERE.parent / "cache/rr_dev.jsonl", HERE / "cache/rrdev_sent.jsonl"
    with open(str(f1) + ".tmp", "w") as g1, open(str(f2) + ".tmp", "w") as g2:
        for n, s in enumerate(L.load_dev()[:LIM]):
            key = f"{s['task']}/{s['sample_id']}"; q = s["question"]
            c, _ = etp.build_candidate_spans(s["sample_id"], s["task"], q, s["context"])
            sims = P._bge_sims(s); assert sims, key
            top = sorted(c, key=lambda x: -sims.get(x.span_id, 0.0))[:100]
            sc = rerank(q, [x.text for x in top]); low = min(sc) - 1
            d = {x.span_id: low for x in c}; d.update({x.span_id: round(v, 4) for x, v in zip(top, sc)})
            g1.write(json.dumps({"key": key, "sim": d}) + "\n")
            S, iv = chunks(s["context"]); T = [" ".join(S[a:b]) for a, b in iv]
            sm = (enc(T) @ enc(["Represent this sentence for searching relevant passages: " + q])[0]).tolist()
            top = sorted(range(len(T)), key=lambda i: -sm[i])[:100]
            sc = rerank(q, [T[i] for i in top])
            g2.write(json.dumps({"key": key, "order": [i for _, i in sorted(zip(sc, top), key=lambda z: -z[0])]}) + "\n")
            if n % 100 == 0: print("rr", n, flush=True)
    os.rename(str(f1) + ".tmp", f1); os.rename(str(f2) + ".tmp", f2); print("RRDEV_DONE")


def ranges(S, iv, sel, r):
    """Pad each chunk by whole neighbouring sentences (at most r words a side), merge touching ranges, document order."""
    W = [len(x.split()) for x in S]; R = []
    for i in sel:
        a, b = iv[i]; n = 0
        while a > 0 and n + W[a - 1] <= r: a -= 1; n += W[a]
        n = 0
        while b < len(S) and n + W[b] <= r: n += W[b]; b += 1
        R.append((a, b))
    out = []
    for a, b in sorted(R):
        if out and a <= out[-1][1]: out[-1][1] = max(out[-1][1], b)
        else: out.append([a, b])
    return [" ".join(S[a:b]) for a, b in out]


_T = _O = None


def work(z):
    global _T, _O
    s, m, B = z
    if _T is None:
        _T = L.HFLike(L.TOKDIR); _O = {r["key"]: r["order"] for r in map(json.loads, (HERE / "cache/rrdev_sent.jsonl").open())}
    q = s["question"]; pre = etp._prefix(q, False)
    fits = lambda ps: len(_T("\n\n".join([pre, *ps]).strip()).input_ids) <= B
    if m == "chunk": text = P.bge_chunk(s, _T, B)
    elif m == "dedup": text = P.lex_rep(s, _T, B, seed_mode=1, sent=1)
    else:
        S, iv = chunks(s["context"]); sel = []; order = _O[f"{s['task']}/{s['sample_id']}"][:60]
        mk = (lambda x: [" ".join(S[iv[i][0]:iv[i][1]]) for i in x]) if m == "sent" else (lambda x: ranges(S, iv, x, int(m[5:])))
        for i in order:
            if fits(mk(sel + [i])): sel.append(i)
        text = P._emit(_T, q, mk(sel), B)
    nt = L.norm(text)
    return {"task": s["task"], "sample_id": s["sample_id"], "cov": any(L.norm(a) and L.norm(a) in nt for a in s["answers"]),
            "ntok": len(_T(text).input_ids), "packed_text": text, "question": q, "answers": s["answers"]}


def do_pack(out):
    assert os.environ["BP_ENC"] == "rr"
    (out / "out").mkdir(parents=True, exist_ok=True); D = L.load_dev()[:LIM]
    with Pool(int(os.environ.get("PROCS", "9"))) as p:
        for B in (1024, 512, 2048):
            for m in ("sent", "sentm0", "sentm16", "sentm32", "dedup", "chunk"):
                f = out / "out" / f"{m}_budget={B}.jsonl"
                if f.exists(): continue
                t0 = time.time(); R = p.map(work, [(s, m, B) for s in D], chunksize=4)
                f.with_suffix(".tmp").write_text("".join(json.dumps(r) + "\n" for r in R), encoding="utf-8"); f.with_suffix(".tmp").rename(f)
                assert max(r["ntok"] for r in R) <= B
                print(m, B, "n", len(R), "cov %.2f tok %.1f %ds" % (100 * sum(r["cov"] for r in R) / len(R), sum(r["ntok"] for r in R) / len(R), time.time() - t0), flush=True)
    (out / "PACK_DONE").touch()


def do_report(dirs):
    import numpy as np
    def load(d, m, B):
        x = {(r["task"], r["sample_id"]): r["score"] for r in map(json.loads, (Path(d) / "preds" / f"{m}_budget={B}.preds.jsonl").open(encoding="utf-8"))}
        assert len(x) == 584, (d, m, B, len(x)); return x
    def mac(x): return np.mean([np.mean([v for k, v in x.items() if k[0] == t]) for t in sorted({k[0] for k in x})])
    def ci(d):
        rng = np.random.default_rng(20260701); T = sorted({k[0] for k in d}); tot = 0
        for t in T:
            v = np.array([d[k] for k in sorted(d) if k[0] == t]); tot = tot + v[rng.integers(0, len(v), (10000, len(v)))].mean(1) / len(T)
        return "%+.2f [%+.2f, %+.2f]" % (mac(d), *np.percentile(tot, [2.5, 97.5]))
    M = ("chunk", "dedup", "sent", "sentm0", "sentm16", "sentm32"); A = {(d, m, B): load(d, m, B) for d in dirs for m in M for B in BUDGETS}
    for d in dirs:
        print("==", Path(d).name, "| 512 1024 2048 mean")
        for m in M:
            v = [mac(A[d, m, B]) for B in BUDGETS]; print(f"  {m:8s}", *("%.2f" % x for x in v), "%.2f" % np.mean(v))
    for m in ("dedup", "sentm0", "sentm16", "sentm32"):
        for ds in [[d] for d in dirs] + [list(dirs)]:
            C = [(d, B) for d in ds for B in BUDGETS]; k0 = A[C[0][0], m, C[0][1]].keys()
            print(m, "- sent |", "+".join(Path(d).name for d in ds), ci({k: np.mean([A[d, m, B][k] - A[d, "sent", B][k] for d, B in C]) for k in k0}))


if __name__ == "__main__":
    {"rr": lambda: do_rr(), "pack": lambda: do_pack(Path(sys.argv[2])), "report": lambda: do_report(sys.argv[2:])}[sys.argv[1]]()
