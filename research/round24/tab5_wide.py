"""Table 5 (tab:components) as a two-column table* at natural size (main.tex, main_zh.tex)."""
import shutil, sys
D = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
for name in ("main.tex", "main_zh.tex"):
    p = D + "\\" + name
    t = open(p, encoding="utf-8").read()
    k = t.index("\\label{tab:components}")
    a = t.rindex("\\begin{table}[t]", 0, k); b = t.index("\\end{table}", k) + len("\\end{table}")
    blk = t[a:b]
    for old in ("\\resizebox{\\columnwidth}{!}{%\n", "\\end{tabular}}"):
        if blk.count(old) != 1: sys.exit(f"{name}: {old!r}")
    blk = (blk.replace("\\begin{table}[t]", "\\begin{table*}[t]").replace("\\end{table}", "\\end{table*}")
              .replace("\\resizebox{\\columnwidth}{!}{%\n", "").replace("\\end{tabular}}", "\\end{tabular}")
              .replace("\\setlength{\\tabcolsep}{3pt}", "\\setlength{\\tabcolsep}{7pt}"))
    shutil.copy(p, p + ".bak_r42")
    open(p, "w", encoding="utf-8", newline="").write(t[:a] + blk + t[b:])
    print(name, "ok")
