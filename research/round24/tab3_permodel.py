"""Table 3 (tab:sig): per-model gains of DedupPack over chunk packing (same ranker) and over pair packing (BGE-small),
computed from Table 2 of main.tex. Writes a table* to main.tex and main_zh.tex and rewords the sentences that cite it."""
import re, shutil, sys
D = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
t = open(D + r"\main.tex", encoding="utf-8").read()
k = t.index("\\label{tab:main}"); a = t.rindex("\\begin{table*}", 0, k); grid = t[a:k]
rows = {}
for line in grid.split("\n"):
    if line.count("&") == 12:
        lab, *vals = [x.strip() for x in line.rstrip(" \\").split("&")]
        vals = [re.sub(r"\\(textbf|underline)\{([^}]*)\}", r"\2", v) for v in vals]
        try: rows[lab] = [float(v) for v in vals]
        except ValueError: pass
pairs = [("BGE-small", "BGE-small chunks", "BGE-small + \\spk{}"), ("BGE-large", "BGE-large chunks", "BGE-large + \\spk{}"),
         ("Reranker", "Reranker chunks", "Reranker + \\spk{}"), ("Hybrid", "Hybrid chunks", "Hybrid + \\spk{}"),
         ("Pair", "Lexical pair packing", "BGE-small + \\spk{}")]
G = {}
for key, base, ours in pairs:
    G[key] = [round(o - b, 2) for o, b in zip(rows[ours], rows[base])]
    pooled = [round(sum(G[key][m * 3 + j] for m in range(4)) / 4, 2) for j in range(3)]
    print(f"{key:10} min {min(G[key]):+.2f}  pooled check {pooled}")
neg = [(k, v) for k, vs in G.items() for v in vs if v <= 0]
print("non-positive cells:", neg)
fmt = lambda v: ("+%.2f" % v) if v > 0 else ("$-$%.2f" % -v)
LAB = {"main.tex": {"BGE-small": "Chunk packing, BGE-small", "BGE-large": "Chunk packing, BGE-large", "Reranker": "Chunk packing, reranker",
                    "Hybrid": "Chunk packing, hybrid", "Pair": "Pair packing, BGE-small", "head": "Gain of \\spk{} over",
                    "budget": "Budget (tokens)",
                    "cap": "\\caption{Macro F1 gain of \\spk{} over chunk packing with the same ranker (top) and over pair packing with the BGE-small ranker (bottom), for every model and budget (differences of Table~\\ref{tab:main}). All 60 gains are positive.}"},
       "main_zh.tex": {"BGE-small": "切块打包，BGE-small", "BGE-large": "切块打包，BGE-large", "Reranker": "切块打包，重排序器",
                       "Hybrid": "切块打包，混合", "Pair": "配对打包，BGE-small", "head": "\\spk{} 相对于", "budget": "预算（token）",
                       "cap": "\\caption{\\spk{} 相对于使用同一排序器的切块打包（上）和使用 BGE-small 排序器的配对打包（下）的宏平均 F1 提升，按模型和预算分别列出（由表~\\ref{tab:main} 相减得到）。全部 60 个提升都为正。}"}}
TEXT = {
 "main.tex": [("and Table~\\ref{tab:sig} the gains pooled over the four models", "and Table~\\ref{tab:sig} the gain of \\spk{} for each model and budget")],
 "main_zh.tex": [("表~\\ref{tab:sig} 给出了四个模型合并后的提升", "表~\\ref{tab:sig} 给出了 \\spk{} 在每个模型和每档预算下的提升")],
}
for name, L in LAB.items():
    p = D + "\\" + name
    s = open(p, encoding="utf-8").read()
    body = []
    for key in ("BGE-small", "BGE-large", "Reranker", "Hybrid"):
        body.append(L[key] + " & " + " & ".join(fmt(v) for v in G[key]) + " \\\\")
    body.append("\\midrule")
    body.append(L["Pair"] + " & " + " & ".join(fmt(v) for v in G["Pair"]) + " \\\\")
    tab = ("\\begin{table*}[t]\n\\centering\n\\small\n\\setlength{\\tabcolsep}{3.5pt}\n\\resizebox{\\textwidth}{!}{%\n"
           "\\begin{tabular}{l ccc ccc ccc ccc}\n\\toprule\n"
           + L["head"] + " & \\multicolumn{3}{c}{Qwen2.5-7B} & \\multicolumn{3}{c}{Llama-3.1-8B} & \\multicolumn{3}{c}{Qwen2.5-14B} & \\multicolumn{3}{c}{Qwen2.5-32B} \\\\\n"
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-13}\n"
           + L["budget"] + " & 512 & 1,024 & 2,048 & 512 & 1,024 & 2,048 & 512 & 1,024 & 2,048 & 512 & 1,024 & 2,048 \\\\\n\\midrule\n"
           + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}}\n" + L["cap"] + "\n\\label{tab:sig}\n\\end{table*}")
    k = s.index("\\label{tab:sig}")
    a0 = s.rindex("\\begin{table}", 0, k); b0 = s.index("\\end{table}", k) + len("\\end{table}")
    s = s[:a0] + tab + s[b0:]
    for old, new in TEXT[name]:
        if s.count(old) < 1: sys.exit(f"{name}: missing {old[:40]}")
        s = s.replace(old, new)
    shutil.copy(p, p + ".bak_r45")
    open(p, "w", encoding="utf-8", newline="").write(s)
    print(name, "ok")
