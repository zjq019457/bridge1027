"""Source-position duplication measured in reader (Qwen) tokens, CPU only.
For every LongBench test instance and budget:
  chunk   : BGE-small chunk packing (top-64, +-32 padding, rank order) -> tokens of its context
  union   : the SAME selected padded windows, merged by source position, document order -> tokens
  dp      : DedupPack with BGE-small ranking (sentence padding, merging, backfill, doc order) -> tokens
Also counts source regex tokens covered (distinct source positions) by chunk vs dp.
usage: python tokdup.py OUT.jsonl"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import localpack as L
import packers as P
from bridgekv import evidence_text_packing as etp

tok = L.HFLike(L.TOKDIR)
S = L.load_samples()
out = open(sys.argv[1], "w", encoding="utf-8")


def ntok(t):
    return len(tok(t).input_ids)


def merge(rng):
    rng = sorted(rng); m = []
    for p, a, b in rng:
        if m and m[-1][0] == p and a <= m[-1][2]:
            m[-1] = (p, m[-1][1], max(m[-1][2], b))
        else:
            m.append((p, a, b))
    return m


for n, s in enumerate(S):
    q = s["question"]
    cands, page_map = etp.build_candidate_spans(s["sample_id"], s["task"], q, s["context"])
    prefix = etp._prefix(q, False)
    sims = P._bge_sims(s) or {}
    ranked = sorted(cands, key=lambda c: -sims.get(c.span_id, 0.0))[:64]
    seed = P._seed(s, cands, 1)
    priority = sorted(cands, key=lambda c: (-seed[c.span_id], c.source_order_index))[:60]
    rec = {"task": s["task"], "sample_id": s["sample_id"]}
    for B in (512, 1024, 2048):
        pieces, rng = [], []
        for c in ranked:
            piece, ex = etp._expanded_piece(c, page_map, 32, role="support", use_tags=False)
            if ntok("\n\n".join([prefix, *pieces, piece]).strip()) <= B:
                pieces.append(piece); rng.append((c.page_id, int(ex["start_token"]), int(ex["end_token"])))
        um = merge(rng)
        chunk_t = ntok("\n\n".join(pieces))
        union_t = ntok("\n\n".join(P._range_text(page_map, *r) for r in um)) if um else 0

        def render(sel):
            return "\n\n".join([prefix] + [P._range_text(page_map, *r) for r in P._abl_ranges(sel, page_map, 32, 1, 1, 1)])
        chosen = []
        for c in priority:
            if ntok(render(chosen + [c])) <= B:
                chosen.append(c)
        dr = P._abl_ranges(chosen, page_map, 32, 1, 1, 1) if chosen else []
        dp_t = ntok("\n\n".join(P._range_text(page_map, *r) for r in dr)) if dr else 0
        cov = lambda R: {(p, i) for p, a, b in R for i in range(a, b)}
        cc, dc = cov(um), cov(dr)
        rec[B] = dict(chunk=chunk_t, union=union_t, dp=dp_t, src_chunk=len(cc), src_dp=len(dc),
                      src_dp_new=len(dc - cc), src_lost=len(cc - dc), nwin=len(rng), nmerged=len(um))
    out.write(json.dumps(rec) + "\n"); out.flush()
    if n % 100 == 0:
        print(n, rec[1024], flush=True)
