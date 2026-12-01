"""Shorter Figure 2 caption (fig:overview), from 8 to about 4 lines; main.tex and main_zh.tex."""
import shutil, sys
D = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
CAP = {
 "main.tex": r"\caption{Where \spk{} runs (illustrative example: letters are spans in document order, the ranker orders them B, A, D, C, E, G, F, and E holds the answer). Standard chunk packing pays twice for the overlap between padded neighbouring windows (23\% of a 1,024-token budget on LongBench), cuts pieces mid-sentence and leaves budget unused, so E does not fit. \spk{} replaces only the packing step: it pads spans to sentence boundaries and merges overlaps, so E fits; the long span G is skipped, F backfills the rest, and the result is emitted in document order. The ranker and the LLM are unchanged.}",
 "main_zh.tex": r"\caption{\spk{} 的运行位置（示意图：字母按片段在文档中的先后排列，排序器给出的顺序为 B、A、D、C、E、G、F，E 含有答案）。标准切块打包为相邻补全窗口之间的重叠重复付费（LongBench 上 1,024 token 预算的 23\%），在句子中间截断片段，并留下未用完的预算，因此 E 放不进去。\spk{} 只替换打包这一步：它把片段补全到句子边界并合并重叠，于是 E 能放进去；较长的 G 被跳过，较短的 F 补满剩余预算（回填），结果按原文顺序输出。排序器和 LLM 都保持不变。}",
}
for name, cap in CAP.items():
    p = D + "\\" + name
    t = open(p, encoding="utf-8").read()
    k = t.index("\\label{fig:overview}")
    c0 = t.rindex("\\caption{", 0, k)
    if t.rindex("fig_overview", 0, k) > c0:
        sys.exit(name + ": caption not after the graphic")
    t = t[:c0] + cap + "\n" + t[k:]
    shutil.copy(p, p + ".bak_r53")
    open(p, "w", encoding="utf-8", newline="").write(t)
    print(name, "ok")
