"""Delete Table 3 (tab:sig) from main.tex and main_zh.tex and point its citations to Table 2 (tab:main)."""
import re, shutil, sys
D = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
SUBS = {
 "main.tex": [
  (r", and Table~\\ref\{tab:sig\} the gain of \\spk\{\} for each model and budget\.", "."),
  (r"\(per model in Table~\\ref\{tab:sig\}\)", r"(per model in Table~\\ref{tab:main})"),
  (r"; per model in Table~\\ref\{tab:sig\}\)", r"; per model in Table~\\ref{tab:main})"),
 ],
 "main_zh.tex": [
  (r"，表~\\ref\{tab:sig\} 给出了 \\spk\{\} 在每个模型和每档预算下的提升。", "。"),
  (r"（各模型结果见表~\\ref\{tab:sig\}）", r"（各模型结果见表~\\ref{tab:main}）"),
 ],
}
for name, subs in SUBS.items():
    p = D + "\\" + name
    t = open(p, encoding="utf-8").read()
    k = t.index("\\label{tab:sig}")
    a = t.rindex("\\begin{table*}", 0, k); b = t.index("\\end{table*}", k) + len("\\end{table*}")
    t = t[:a].rstrip("\n") + "\n\n" + t[b:].lstrip("\n")
    for pat, rep in subs:
        t, n = re.subn(pat, rep, t)
        print(f"{name}: {n}x {pat[:45]}")
        if n == 0: sys.exit("missing")
    if "tab:sig" in t: sys.exit(f"{name}: tab:sig still present")
    shutil.copy(p, p + ".bak_r47")
    open(p, "w", encoding="utf-8", newline="").write(t)
    print(name, "ok")
