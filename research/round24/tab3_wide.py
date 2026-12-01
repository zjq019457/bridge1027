"""Table 3 (tab:trained) from a single-column, resized table to a full-width table* at normal table size,
spread to \\textwidth like Tables 2 and 4. Same rows and numbers. main.tex and main_zh.tex."""
import shutil, sys
D = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
for name in ("main.tex", "main_zh.tex"):
    p = D + "\\" + name
    t = open(p, encoding="utf-8").read()
    k = t.index("\\label{tab:trained}")
    a = t.rindex("\\begin{table}[t]", 0, k)
    b = t.index("\\end{table}", k) + len("\\end{table}")
    blk = t[a:b]
    reps = [
        ("\\begin{table}[t]", "\\begin{table*}[t]"),
        ("\\setlength{\\tabcolsep}{3pt}\n\\resizebox{\\columnwidth}{!}{%\n\\begin{tabular}{lccccc}",
         "\\setlength{\\tabcolsep}{6pt}\n\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lccccc}"),
        ("\\end{tabular}}", "\\end{tabular*}"),
        ("\\end{table}", "\\end{table*}"),
    ]
    for old, new in reps:
        if blk.count(old) != 1:
            sys.exit(f"{name}: {blk.count(old)}x {old[:40]!r}")
        blk = blk.replace(old, new)
    t = t[:a] + blk + t[b:]
    shutil.copy(p, p + ".bak_r48")
    open(p, "w", encoding="utf-8", newline="").write(t)
    print(name, "ok")
