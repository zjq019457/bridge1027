"""Sentence-end share of packed pieces (and packing time per instance) for the sentence-window and neighbour-chunk
pipelines packed as is (rank order, append if it fits, else skip); Qwen tokenizer, BGE-small ranking from pm_cache."""
import json, re, sys, time
sys.argv = [sys.argv[0]]
import pilot_mainstream as P

END = re.compile(r"[.?!][\"'”’)\]]*$")
for pipe in ("window3", "nbr128"):
    R = P.ranked(pipe)
    for B in (512, 1024, 2048):
        t0 = time.time(); ends = pcs = 0
        for s, (rngs, _) in zip(P.samples, R):
            pieces, k = P.pack(s, rngs, B, "std")
            pcs += k; ends += sum(bool(END.search(p.rstrip())) for p in pieces)
        row = {"pipe": pipe, "B": B, "sent_end": round(100 * ends / max(pcs, 1), 1), "pieces": pcs,
               "pack_s_per_inst": round((time.time() - t0) / len(P.samples), 3)}
        print(json.dumps(row), flush=True)
        open("sentend.jsonl", "a", encoding="utf-8").write(json.dumps(row) + "\n")
