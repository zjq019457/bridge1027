"""Table 4 as a full-width table*: differences to DedupPack in parentheses on the same line; DedupPack in bold.
The block is moved to the start of the Results section so that it floats to the top of the following page."""
import shutil
P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
FULL = [40.76, 41.67, 45.18, 46.28]
BASE = [("Chunk packing", "切块打包", [38.85, 39.03, 42.34, 42.54], "22.8"),
        ("MMR re-ranking", "MMR 重排序", [40.22, 39.95, 43.21, 43.50], "8.7"),
        ("Skip overlaps", "跳过重叠块", [39.53, 40.26, 44.24, 43.90], "1.2")]
ABL = [("w/o sentence padding", "去掉句子对齐补全", [40.52, 41.05, 44.75, 45.57], "1.2"),
       ("w/o merging", "去掉合并", [39.98, 40.10, 43.32, 44.39], "19.7"),
       ("w/o backfilling", "去掉回填", [40.78, 41.24, 44.84, 45.86], "1.3"),
       ("w/o document order", "去掉按原文顺序输出", [39.96, 41.01, 45.18, 45.31], "1.3")]


def d(v, f):
    x = round(v - f, 2)
    return "0.00" if abs(x) < 0.005 else (f"+{x:.2f}" if x > 0 else f"$-${-x:.2f}")


def build(lang):
    en = lang == "en"
    L = []
    L += [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{8pt}", r"\begin{tabular}{lccccc}", r"\toprule"]
    L.append(("1,024 tokens" if en else "1,024 token") + r" & Qwen2.5-7B & Llama-3.1-8B & Qwen2.5-14B & Qwen2.5-32B & " + ("Dup.\\ (\\%)" if en else "重复率（\\%）") + r" \\")
    L.append(r"\midrule")
    L.append(r"\multicolumn{6}{l}{\textit{" + ("Baseline and controls" if en else "基线与对照") + r"}} \\")
    for le, lz, vals, dup in BASE:
        L.append((le if en else lz) + " & " + " & ".join(f"{v:.2f}" for v in vals) + f" & {dup} \\\\")
    L.append(r"\midrule")
    L.append(r"\multicolumn{6}{l}{\textit{" + (r"\spk{} with one operation removed" if en else r"从 \spk{} 中去掉一个操作") + r"}} \\")
    for le, lz, vals, dup in ABL:
        L.append("\\ " + (le if en else lz) + " & " + " & ".join(f"{v:.2f} ({d(v, f)})" for v, f in zip(vals, FULL)) + f" & {dup} \\\\")
    L.append(r"\midrule")
    L.append(r"\spk{} & " + " & ".join(r"\textbf{" + f"{v:.2f}" + "}" for v in FULL) + r" & 1.3 \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    if en:
        L.append(r"\caption{Ablation with a fixed BGE ranking (1,024 tokens, macro F1). MMR re-ranking and skipping overlapping chunks are redundancy-aware variants of chunk packing. Parentheses: difference to \spk{}. Bold: best method (ablation rows excluded). Dup.: duplicated share of the context. Chunk packing re-implements the baseline of Table~\ref{tab:main}.}")
    else:
        L.append(r"\caption{固定 BGE 排序的消融（1,024 token，宏平均 F1）。MMR 重排序和跳过重叠块是考虑冗余的切块打包变体。括号内为与 \spk{} 的差值。粗体：最好的方法（不含消融行）。重复率：上下文中重复部分的比例。切块打包是对表~\ref{tab:main} 基线的重新实现。}")
    L += [r"\label{tab:components}", r"\end{table*}"]
    return "\n".join(L)


for f, lang in (("main.tex", "en"), ("main_zh.tex", "zh")):
    path = P + "\\" + f
    shutil.copy(path, path + ".bak_r68")
    t = open(path, encoding="utf-8").read()
    k = t.index(r"\label{tab:components}")
    a = t.rindex(r"\begin{table", 0, k)
    b = t.index(r"\end{table", k)
    b = t.index("}", b) + 1
    t = t[:a].rstrip("\n") + "\n\n" + t[b:].lstrip("\n")
    anchor = "\\label{sec:results}\n"
    assert t.count(anchor) == 1
    i = t.index(anchor) + len(anchor)
    t = t[:i] + "\n" + build(lang) + "\n\n" + t[i:]
    open(path, "w", encoding="utf-8").write(t)
    print(f, "ok")
