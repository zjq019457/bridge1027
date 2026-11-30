"""Make room for the two-column Table 5: shorter caption and one repeated sentence dropped from the Discussion."""
import re, shutil, sys
D = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
CAP = {
 "main.tex": r"\caption{Build-up ablation with a fixed BGE ranking (1,024 tokens). Step $\Delta$: F1 difference to the row above (middle rows: to \spk{}; controls: to chunk packing), pooled over the four models. Dup.: duplicated share of the context (\%). Chunk packing re-implements the baseline of Table~\ref{tab:main}.}",
 "main_zh.tex": r"\caption{固定 BGE 排序的逐步叠加消融（1,024 token）。本步 $\Delta$：与上一行的 F1 差值（中间两行与 \spk{} 比较，对照行与切块打包比较），四个模型合并。重复率：上下文中重复部分的比例（\%）。切块打包是对表~\ref{tab:main} 基线的重新实现。}",
}
PRAC = {
 "main.tex": (r"\\paragraph\{Practical implications\.\} \\spk\{\} is a drop-in replacement for the packing step:.*?Its savings translate directly into input tokens\.",
              r"\\paragraph{Practical implications.} The savings of \\spk{} translate directly into input tokens."),
 "main_zh.tex": (r"\\paragraph\{实践意义。\}\\spk\{\} 可以直接替换打包这一步：.*?它节省下来的预算可以直接换算成输入 token。",
                 r"\\paragraph{实践意义。}\\spk{} 节省下来的预算可以直接换算成输入 token。"),
}
for name in ("main.tex", "main_zh.tex"):
    p = D + "\\" + name
    t = open(p, encoding="utf-8").read()
    k = t.index("\\label{tab:components}")
    c0 = t.rindex("\\caption{", 0, k)
    t = t[:c0] + CAP[name] + "\n" + t[k:]
    pat, rep = PRAC[name]
    t2, n = re.subn(pat, rep, t, count=1, flags=re.S)
    if n != 1: sys.exit(f"{name}: practical paragraph not found")
    shutil.copy(p, p + ".bak_r43")
    open(p, "w", encoding="utf-8", newline="").write(t2)
    print(name, "ok")
