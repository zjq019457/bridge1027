"""Table 4: move each ablation row's differences to a second line under its F1 values (footnotesize, in
parentheses), so the table keeps its width and font size."""
import re, shutil, sys
P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
for f in ("main.tex", "main_zh.tex"):
    path = P + "\\" + f
    shutil.copy(path, path + ".bak_r67")
    t = open(path, encoding="utf-8").read()
    n = 0

    def fix(m):
        global n
        n += 1
        label, cells, dup = m.group(1), m.group(2), m.group(3)
        vals, deltas = [], []
        for c in cells.split(" & "):
            v, d = re.match(r"(\d+\.\d+) \((.+)\)", c.strip()).groups()
            vals.append(v); deltas.append(r"{\footnotesize(" + d + ")}")
        return f"{label} & " + " & ".join(vals) + f" & {dup} \\\\\n & " + " & ".join(deltas) + " & \\\\"
    t = re.sub(r"(\\ [^&\n]+?) & ((?:\d+\.\d+ \([^)]*\)(?: & )?){4}) & ([\d.]+) \\\\", fix, t)
    t = t.replace(r"\setlength{\tabcolsep}{3pt}" + "\n" + r"\begin{adjustbox}{max width=\columnwidth}" + "\n" + r"\begin{tabular}{lccccc}",
                  r"\setlength{\tabcolsep}{3pt}" + "\n" + r"\begin{adjustbox}{max width=\columnwidth}" + "\n" + r"\begin{tabular}{lccccc}", 1)
    assert n == 4, (f, n)
    open(path, "w", encoding="utf-8").write(t)
    print(f, "rows split:", n)
