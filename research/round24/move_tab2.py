"""Move the tab:main table* block to right after Table 1 (tab:diag) so it floats to the top of the next page.
Both main.tex and main_zh.tex."""
import shutil
P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
for f in ("main.tex", "main_zh.tex"):
    path = P + "\\" + f
    shutil.copy(path, path + ".bak_r64")
    t = open(path, encoding="utf-8").read()
    k = t.index(r"\label{tab:main}")
    a = t.rindex(r"\begin{table*}", 0, k)
    b = t.index(r"\end{table*}", k) + len(r"\end{table*}")
    blk = t[a:b]
    t2 = t[:a] + t[b:]
    k1 = t2.index(r"\label{tab:diag}")
    e1 = t2.index(r"\end{table}", k1) + len(r"\end{table}")
    assert e1 < a, "Table 1 must come before the main table"
    t2 = t2[:e1] + "\n\n" + blk + t2[e1:]
    open(path, "w", encoding="utf-8").write(t2)
    print(f, "moved", len(blk), "chars")
