"""Remove significance tests from all tables (main.tex, main_zh.tex):
- Table 3 (tab:sig) becomes a compact table of pooled gains, no intervals, no bold;
- intervals leave the Delta columns of tab:loo and tab:comp4 and their captions;
- the per-model test appendix (app:permodel, one table of intervals) is removed;
- the body keeps one sentence with the smallest lower bound so "every interval excludes zero" stays supported."""
import re, shutil, sys
D = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
CI = re.compile(r" ?\[\$?-?\$?[\d.]+, ?\$?-?\$?[\d.]+\]")

SIG = {
 "main.tex": r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{lccc}
\toprule
Gain of \spk{} over & 512 & 1,024 & 2,048 \\
\midrule
Chunk packing, BGE-small & +2.81 & +2.83 & +2.66 \\
Chunk packing, BGE-large & +2.91 & +3.66 & +2.32 \\
Chunk packing, reranker & +2.14 & +1.85 & +1.98 \\
Chunk packing, hybrid & +2.83 & +2.28 & +2.54 \\
\midrule
Pair packing, BGE-small & +2.30 & +3.19 & +3.63 \\
\bottomrule
\end{tabular}
\caption{Macro F1 gain of \spk{} over chunk packing with the same ranker and over pair packing (BGE-small ranker), pooled over the four models.}
\label{tab:sig}
\end{table}""",
 "main_zh.tex": r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{lccc}
\toprule
\spk{} 相对于 & 512 & 1,024 & 2,048 \\
\midrule
切块打包，BGE-small & +2.81 & +2.83 & +2.66 \\
切块打包，BGE-large & +2.91 & +3.66 & +2.32 \\
切块打包，重排序器 & +2.14 & +1.85 & +1.98 \\
切块打包，混合 & +2.83 & +2.28 & +2.54 \\
\midrule
配对打包，BGE-small & +2.30 & +3.19 & +3.63 \\
\bottomrule
\end{tabular}
\caption{\spk{} 相对于使用同一排序器的切块打包和配对打包（BGE-small 排序器）的宏平均 F1 提升，四个模型合并。}
\label{tab:sig}
\end{table}""",
}
TEXT = {
 "main.tex": [
  ("and Table~\\ref{tab:sig} the paired tests pooled over the four models", "and Table~\\ref{tab:sig} the gains pooled over the four models", "all"),
  ("pooled over the models the gain is 1.85--3.66 F1, and every interval excludes zero.", "pooled over the models the gain is 1.85--3.66 F1, and every 95\\% bootstrap interval excludes zero (the lowest lower bound is +0.77 F1).", "all"),
  ("(Table~\\ref{tab:sig}; per-model results in Appendix~\\ref{app:permodel})", "(Table~\\ref{tab:sig})", 1),
  ("We report 95\\% percentile intervals and two-sided $p$-values.", "A difference is called significant when its 95\\% percentile interval excludes zero.", 1),
  ("($-$1.00 F1 pooled, with a 95\\% interval that excludes zero; ", "($-$1.00 F1 pooled; ", 1),
  ("and removing it the largest loss ($-$1.52); both intervals exclude zero. The other steps are small and their intervals include zero.", "and removing it the largest loss ($-$1.52); the other steps are small.", 1),
  (" (95\\% bootstrap interval).}", ".}", 1),
  (", pooled over the four models with a 95\\% bootstrap interval.", ", pooled over the four models.", 1),
  (" differences without an interval.}", " differences.}", 1),
 ],
 "main_zh.tex": [
  ("表~\\ref{tab:sig} 给出了四个模型合并后的配对检验", "表~\\ref{tab:sig} 给出了四个模型合并后的提升", "all"),
  ("各模型合并后提升 1.85--3.66 F1，每个区间都不包含 0。", "各模型合并后提升 1.85--3.66 F1，每个 95\\% bootstrap 区间都不包含 0（下界最低为 +0.77 F1）。", 1),
  ("（表~\\ref{tab:sig}；各模型结果见附录~\\ref{app:permodel}）", "（表~\\ref{tab:sig}）", 1),
  ("我们报告 95\\% 百分位区间和双侧 $p$ 值。", "当 95\\% 百分位区间不包含 0 时，我们称差异显著。", 1),
  ("，两者的区间都不包含 0。其余各步的作用较小，区间都包含 0。", "；其余各步的作用较小。", 1),
  ("（95\\% bootstrap 区间）。}", "。}", 1),
  ("，并给出 95\\% bootstrap 区间。", "。", 1),
  ("，不给区间。}", "。}", 1),
 ],
}
PERMODEL = {"main.tex": "\\section{Per-Model Paired Tests}", "main_zh.tex": "\\section{各模型配对检验}"}


def block(t, lab):
    k = t.index("\\label{%s}" % lab)
    a = t.rindex("\\begin{table", 0, k)
    end = "\\end{table*}" if t[a:a + 13] == "\\begin{table*" else "\\end{table}"
    b = t.index(end, k) + len(end)
    return a, b


for name in ("main.tex", "main_zh.tex"):
    p = D + "\\" + name
    t = open(p, encoding="utf-8").read()
    a, b = block(t, "tab:sig"); t = t[:a] + SIG[name] + t[b:]
    for lab in ("tab:loo", "tab:comp4"):
        a, b = block(t, lab)
        blk = t[a:b]; cap = blk.index("\\caption")
        t = t[:a] + CI.sub("", blk[:cap]) + blk[cap:] + t[b:]
    for old, new, n in TEXT[name]:
        c = t.count(old)
        if c == 0 or (n == 1 and c != 1): sys.exit(f"{name}: {c}x {old[:50]}")
        t = t.replace(old, new)
    # the leave-one-out sentence in Chinese: drop the interval clause after -1.00 F1
    if name == "main_zh.tex":
        m = re.search(r"\$-\$1\.00 F1[^；;。]{0,30}?区间[^；;。]*?([；;])", t)
        if m: t = t[:m.start()] + "$-$1.00 F1" + m.group(1) + t[m.end():]
    s0 = t.index(PERMODEL[name]); s1 = t.index("\\section", s0 + 10)
    t = t[:s0] + t[s1:]
    assert "app:permodel" not in t and "tab:permodel" not in t, name
    shutil.copy(p, p + ".bak_r40")
    open(p, "w", encoding="utf-8", newline="").write(t)
    left = [l for l in re.findall(r"[^\n]*区间[^\n]*|[^\n]*interval[^\n]*", t) if "excludes zero" in l or "不包含 0" in l]
    print(name, "ok | sentences still mentioning intervals:", len(left))
