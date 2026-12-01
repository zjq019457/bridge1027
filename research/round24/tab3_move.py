"""Move the Table 3 (tab:trained) float definition to the start of Section 6 so it lands on the page of Section 6.2."""
import shutil, sys
D = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
for name in ("main.tex", "main_zh.tex"):
    p = D + "\\" + name
    t = open(p, encoding="utf-8").read()
    k = t.index("\\label{tab:trained}")
    a = t.rindex("\\begin{table*}[t]", 0, k)
    b = t.index("\\end{table*}", k) + len("\\end{table*}")
    blk = t[a:b]
    t = t[:a].rstrip("\n") + "\n\n" + t[b:].lstrip("\n")
    anchor = "\\label{sec:results}\n"
    if t.count(anchor) != 1:
        sys.exit(f"{name}: anchor {t.count(anchor)}x")
    i = t.index(anchor) + len(anchor)
    t = t[:i] + "\n" + blk + "\n" + t[i:]
    shutil.copy(p, p + ".bak_r49")
    open(p, "w", encoding="utf-8", newline="").write(t)
    print(name, "ok")
