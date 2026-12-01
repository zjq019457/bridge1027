"""Table 4 (tab:components) back to a single-column table resized to \\columnwidth (inverse of tab5_wide.py);
rows, numbers and caption unchanged. main.tex and main_zh.tex."""
import shutil, sys
D = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
for name in ("main.tex", "main_zh.tex"):
    p = D + "\\" + name
    t = open(p, encoding="utf-8").read()
    k = t.index("\\label{tab:components}")
    a = t.rindex("\\begin{table*}[t]", 0, k)
    b = t.index("\\end{table*}", k) + len("\\end{table*}")
    blk = t[a:b]
    reps = [("\\begin{table*}[t]", "\\begin{table}[t]"), ("\\end{table*}", "\\end{table}"),
            ("\\setlength{\\tabcolsep}{7pt}\n\\begin{tabular}", "\\setlength{\\tabcolsep}{3pt}\n\\resizebox{\\columnwidth}{!}{%\n\\begin{tabular}"),
            ("\\end{tabular}", "\\end{tabular}}")]
    for old, new in reps:
        if blk.count(old) != 1:
            sys.exit(f"{name}: {blk.count(old)}x {old[:40]!r}")
        blk = blk.replace(old, new)
    shutil.copy(p, p + ".bak_r50")
    open(p, "w", encoding="utf-8", newline="").write(t[:a] + blk + t[b:])
    print(name, "ok")
