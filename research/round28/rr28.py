"""Reranker scores for the two simple chunkings (GPU).  Same pipeline as extbase.py "rerank":
BGE-small ranks all units, bge-reranker-v2-m3 rescores the top 100.  Units are stored in reranked order.
usage: BGE_PATH=... RR_PATH=... python rr28.py nonoverlap|sent  -> round28/cache/rr_<unit>.jsonl"""
import json, os, re, sys
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import localpack as L  # noqa: E402
import packers as P  # noqa: E402
from bridgekv import evidence_text_packing as etp  # noqa: E402
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

unit = sys.argv[1]
INSTR = "Represent this sentence for searching relevant passages: "
SPLIT = re.compile(r"(?<=[.?!])\s+")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT = torch.float16 if DEV == "cuda" else torch.float32


def sent_chunks(ctx, maxw=64):  # identical to sentchunk.py
    out, cur, n = [], [], 0
    for s in SPLIT.split(ctx):
        w = len(s.split())
        if cur and n + w > maxw:
            out.append(" ".join(cur)); cur, n = [], 0
        cur.append(s); n += w
    if cur:
        out.append(" ".join(cur))
    return out


bt = AutoTokenizer.from_pretrained(os.environ["BGE_PATH"])
bm = AutoModel.from_pretrained(os.environ["BGE_PATH"]).to(DEV, DT).eval()
rt = AutoTokenizer.from_pretrained(os.environ["RR_PATH"])
rm = AutoModelForSequenceClassification.from_pretrained(os.environ["RR_PATH"], torch_dtype=DT).to(DEV).eval()


@torch.no_grad()
def enc(texts):
    r = []
    for i in range(0, len(texts), 256):
        b = bt(texts[i:i + 256], padding=True, truncation=True, max_length=512, return_tensors="pt").to(DEV)
        r.append(torch.nn.functional.normalize(bm(**b).last_hidden_state[:, 0].float(), dim=-1))
    return torch.cat(r)


@torch.no_grad()
def rerank(q, texts):
    sc = []
    for i in range(0, len(texts), 50):
        b = rt([[q, t] for t in texts[i:i + 50]], padding=True, truncation=True, max_length=512, return_tensors="pt").to(DEV)
        sc += rm(**b).logits.view(-1).float().tolist()
    return sc


(HERE / "cache").mkdir(exist_ok=True)
S = L.load_samples()[:int(os.environ.get("LIMIT", 10**9))]
tmp = HERE / "cache" / f"rr_{unit}.tmp"
with tmp.open("w", encoding="utf-8") as f:
    for n, s in enumerate(S):
        if unit == "sent":
            units = sent_chunks(s["context"]); score = units
            sims = (enc(units) @ enc([INSTR + s["question"]])[0]).tolist() if units else []
        else:
            c, pm = etp.build_candidate_spans(s["sample_id"], s["task"], s["question"], s["context"])
            c = [x for x in c if (x.start_token - int(pm[x.page_id]["start_token"])) % 64 == 0]
            units = [etp._expanded_piece(x, pm, 0, role="support", use_tags=False)[0] for x in c]
            score = [x.text for x in c]
            d = P._bge_sims(s) or {}
            sims = [d.get(x.span_id, 0.0) for x in c]
        top = sorted(range(len(units)), key=lambda i: -sims[i])[:100]
        sc = rerank(s["question"], [score[i] for i in top]) if top else []
        order = [i for _, i in sorted(zip(sc, top), key=lambda z: -z[0])]
        f.write(json.dumps({"key": f"{s['task']}/{s['sample_id']}", "units": [units[i] for i in order]}) + "\n")
        if n % 100 == 0:
            print(unit, n, flush=True)
tmp.rename(HERE / "cache" / f"rr_{unit}.jsonl")
print("RR28_DONE", unit)
