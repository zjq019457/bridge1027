import json
F = r"D:\BridgePack_backup_20261027\bridge1027\research\round24\run24\q7\final_abl_seed_mode=1_sent=1_merge=1_docorder=0_backfill=1_budget=1024_2wikimqa-hotpotqa-multifieldqa_en-musique-narrativeqa-qasper.jsonl"


def dup_stats(words, n=8):
    seen, dup = set(), 0
    for i in range(len(words) - n + 1):
        g = tuple(words[i:i + n])
        if g in seen:
            dup += 1
        else:
            seen.add(g)
    return dup, len(words)


D = W = 0
starts = set()
for l in open(F, encoding="utf-8"):
    x = json.loads(l)
    t = x["packed_text"]
    starts.add(t[:20])
    k = t.find("Selected evidence:")
    ev = t[k + len("Selected evidence:"):] if k >= 0 else t
    d, w = dup_stats(ev.split())
    D += d; W += w
print("examples of text start:", list(starts)[:2])
print("pooled dup % (evidence only):", round(100 * D / W, 2))
