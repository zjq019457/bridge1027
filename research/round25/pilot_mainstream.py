"""CPU pilot: do mainstream RAG pipelines duplicate text under an exact budget on LongBench, and does
DedupPack-style packing (merge overlapping ranges, document order, admit by the exact merged token count,
skip what does not fit) raise answer coverage?  1,150 LongBench test instances, Qwen tokenizer, BGE-small ranking.

Pipelines (retrieval unit -> text that is packed):
  li256 / li512 / li1024 : LlamaIndex SentenceSplitter chunk_size/overlap 256/50, 512/100, 1024/200 (default), top-k chunks
  lc1000                 : LangChain RecursiveCharacterTextSplitter 1000/200 characters, top-k chunks
  window3                : LlamaIndex SentenceWindowNodeParser (window 3): rank sentences, pack each sentence's window
  nbr128                 : LlamaIndex SentenceSplitter 128/20, rank chunks, pack each with its previous and next chunk
Packing:  std   = rank order, each unit's text appended if the context still fits, else skipped (standard)
          dedup = rank order, unit admitted if the merged (union of char ranges per instance), document-ordered
                  context still fits, else skipped
Per instance: duplicated share (8-word sequences), answer coverage, tokens, pieces.
usage: python pilot_mainstream.py [LIMIT]   (rankings cached in pm_cache/, results appended to pilot_mainstream.jsonl)"""
import json, os, pickle, sys, time
from pathlib import Path
import numpy as np, torch

RES = Path("D:/BridgePack_backup_20261027/bridge1027/research")
sys.path.insert(0, str(RES))
import localpack as L  # noqa: E402
from bridgekv import evidence_text_packing as etp  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

HERE = Path(__file__).parent
CACHE = HERE / "pm_cache"; CACHE.mkdir(exist_ok=True)
OUT = HERE / "pilot_mainstream.jsonl"
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 10**9
ONLY = os.environ.get("ONLY")
samples = L.load_samples()[:LIMIT]
tok = L.HFLike(L.TOKDIR)
BGE = "D:/BridgePack_backup_20261027/models/bge-small"
btk = AutoTokenizer.from_pretrained(BGE); bm = AutoModel.from_pretrained(BGE).eval()
torch.set_num_threads(int(os.environ.get("THREADS", "16")))
INSTR = "Represent this sentence for searching relevant passages: "


@torch.no_grad()
def enc(texts, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        b = btk(texts[i:i + bs], padding=True, truncation=True, max_length=512, return_tensors="pt")
        out.append(torch.nn.functional.normalize(bm(**b).last_hidden_state[:, 0], dim=-1))
    return torch.cat(out).numpy()


def find_all(doc, pieces):
    """char offsets of consecutive pieces in doc (search forward from the previous hit)."""
    out, cur = [], 0
    for p in pieces:
        k = doc.find(p[:120], cur)
        if k < 0:
            k = doc.find(p[:120])
        if k < 0:
            k = cur
        out.append((k, k + len(p)))
        cur = k + 1
    return out


def units_splitter(doc, size, overlap):
    from llama_index.core import Document
    from llama_index.core.node_parser import SentenceSplitter
    nodes = SentenceSplitter(chunk_size=size, chunk_overlap=overlap).get_nodes_from_documents([Document(text=doc)])
    rk = [n.text for n in nodes]
    offs = [(n.start_char_idx, n.end_char_idx) if n.start_char_idx is not None else None for n in nodes]
    if any(o is None for o in offs):
        offs = find_all(doc, rk)
    return rk, offs  # rank text, packed range


def units_langchain(doc, size, overlap):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    xs = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap, add_start_index=True).create_documents([doc])
    return [x.page_content for x in xs], [(x.metadata["start_index"], x.metadata["start_index"] + len(x.page_content)) for x in xs]


def units_window(doc, w=3):
    from llama_index.core import Document
    from llama_index.core.node_parser import SentenceWindowNodeParser
    nodes = SentenceWindowNodeParser.from_defaults(window_size=w).get_nodes_from_documents([Document(text=doc)])
    sents = [n.metadata["original_text"] for n in nodes]
    so = find_all(doc, sents)
    rng = [(so[max(0, i - w)][0], so[min(len(so) - 1, i + w)][1]) for i in range(len(so))]
    return sents, rng


def units_nbr(doc, size=128, overlap=20):
    rk, offs = units_splitter(doc, size, overlap)
    rng = [(offs[max(0, i - 1)][0], offs[min(len(offs) - 1, i + 1)][1]) for i in range(len(offs))]
    return rk, rng


PIPES = {
    "li256": lambda d: units_splitter(d, 256, 50),
    "li512": lambda d: units_splitter(d, 512, 100),
    "li1024": lambda d: units_splitter(d, 1024, 200),
    "lc1000": lambda d: units_langchain(d, 1000, 200),
    "window3": units_window,
    "nbr128": units_nbr,
}


def ranked(pipe):
    f = CACHE / f"{pipe}_{len(samples)}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    t0, res = time.time(), []
    for n, s in enumerate(samples):
        rk, rng = PIPES[pipe](s["context"])
        if not rk:
            res.append(([], [])); continue
        sims = enc(rk) @ enc([INSTR + s["question"]])[0]
        order = list(np.argsort(-sims)[:200])
        res.append(([rng[j] for j in order], [len(rk)]))
        if n % 100 == 0:
            print(f"  {pipe} {n}/{len(samples)} {time.time() - t0:.0f}s", flush=True)
    pickle.dump(res, open(f, "wb"))
    return res


def dup(text):
    w = text.split(); seen = set(); d = 0
    for i in range(len(w) - 7):
        g = tuple(w[i:i + 8]); d += g in seen; seen.add(g)
    return d, len(w)


def fits(prefix, pieces, B):
    return len(tok("\n\n".join([prefix, *pieces]).strip()).input_ids) <= B


def merged(doc, rngs):
    iv = sorted(rngs); m = [list(iv[0])]
    for a, b in iv[1:]:
        if a <= m[-1][1]:
            m[-1][1] = max(m[-1][1], b)
        else:
            m.append([a, b])
    return [doc[a:b] for a, b in m]


def pack(s, rngs, B, mode):
    doc, prefix = s["context"], etp._prefix(s["question"], False)
    sel = []
    for r in rngs:
        trial = sel + [r]
        pieces = [doc[a:b] for a, b in trial] if mode == "std" else merged(doc, trial)
        if fits(prefix, pieces, B):
            sel = trial
    if not sel:
        return [], 0
    pieces = [doc[a:b] for a, b in sel] if mode == "std" else merged(doc, sel)
    return pieces, len(pieces)


def main():
    for pipe in PIPES:
        if ONLY and pipe not in ONLY.split(","):
            continue
        R = ranked(pipe)
        for B in (512, 1024, 2048):
            for mode in ("std", "dedup"):
                t0 = time.time(); D = W = cov = ntok = npc = empty = 0
                for s, (rngs, _) in zip(samples, R):
                    pieces, k = pack(s, rngs, B, mode)
                    ev = "\n\n".join(pieces)
                    d, w = dup(ev); D += d / max(w, 1); W += 1
                    nev = L.norm(ev); cov += any(L.norm(a) and L.norm(a) in nev for a in s["answers"])
                    ntok += len(tok("\n\n".join([etp._prefix(s["question"], False), *pieces]).strip()).input_ids)
                    npc += k; empty += (k == 0)
                n = len(samples)
                row = {"pipe": pipe, "B": B, "mode": mode, "n": n, "dup": round(100 * D / n, 2), "cov": round(100 * cov / n, 1),
                       "tok": round(ntok / n), "pieces": round(npc / n, 1), "empty": empty, "sec": round(time.time() - t0)}
                print(json.dumps(row), flush=True)
                with OUT.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
