"""Move the full-width ablation table (tab:components) to right after the trained-compressor table (tab:trained),
so the numbering stays Table 3 = trained, Table 4 = ablation."""
import shutil
P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
for f in ("main.tex", "main_zh.tex"):
    path = P + "\\" + f
    shutil.copy(path, path + ".bak_r69")
    t = open(path, encoding="utf-8").read()
    k = t.index(r"\label{tab:components}")
    a = t.rindex(r"\begin{table*}", 0, k)
    b = t.index(r"\end{table*}", k) + len(r"\end{table*}")
    blk = t[a:b]
    t = t[:a].rstrip("\n") + "\n\n" + t[b:].lstrip("\n")
    k2 = t.index(r"\label{tab:trained}")
    e2 = t.index(r"\end{table}", k2) + len(r"\end{table}")
    t = t[:e2] + "\n\n" + blk + t[e2:]
    open(path, "w", encoding="utf-8").write(t)
    print(f, "ok")
