"""Larger print size for single-column Tables 3 (tab:trained) and 4 (tab:components): group headers instead of long
row labels, two-line model headers, and adjustbox{max width=\\columnwidth} instead of resizebox (natural size when it
fits). Numbers unchanged. main.tex and main_zh.tex."""
import shutil, sys
D = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
M = r"\shortstack{Qwen\\7B} & \shortstack{Llama\\8B} & \shortstack{Qwen\\14B}"
COMMON = [  # applied inside both table blocks
    ("\\resizebox{\\columnwidth}{!}{%\n\\begin{tabular}", "\\begin{adjustbox}{max width=\\columnwidth}\n\\begin{tabular}"),
    ("\\end{tabular}}", "\\end{tabular}\n\\end{adjustbox}"),
]
E = {
 "main.tex": {
  "tab:trained": [
   (r"1,024 tokens & Model & Qwen-7B & Llama-8B & Qwen-14B & Avg. \\", r"1,024 tokens & Model & " + M + r" & Avg. \\"),
   (r"\multicolumn{6}{l}{\textit{\spk{} (no training)}} \\", r"\multicolumn{6}{l}{\textit{\spk{} with ranker (no training)}} \\"),
   (r"BGE-small + \spk{} &", r"BGE-small &"), (r"BGE-large + \spk{} &", r"BGE-large &"), (r"Reranker + \spk{} &", r"Reranker &"),
  ],
  "tab:components": [
   (r"\ + sentence padding (= \spk{}) &", r"\ + sentence padding &"),
   ("\\midrule\n\\spk{} w/o backfilling &", "\\midrule\n\\multicolumn{7}{l}{\\textit{Removing one operation from \\spk{}}} \\\\\n\\ w/o backfilling &"),
   (r"\spk{} w/o merging &", r"\ w/o merging &"),
   (r"MMR + chunk packing &", r"MMR re-ranking &"),
   (r"\caption{Build-up ablation with a fixed BGE ranking (1,024 tokens). Step", r"\caption{Build-up ablation with a fixed BGE ranking (1,024 tokens); the last build-up row is \spk{}. Step"),
  ],
 },
 "main_zh.tex": {
  "tab:trained": [
   (r"1,024 token & 模型 & Qwen-7B & Llama-8B & Qwen-14B & 平均 \\", r"1,024 token & 模型 & " + M + r" & 平均 \\"),
   (r"\multicolumn{6}{l}{\textit{\spk{}（无需训练）}} \\", r"\multicolumn{6}{l}{\textit{\spk{} 配合以下排序器（无需训练）}} \\"),
   (r"BGE-small + \spk{} &", r"BGE-small &"), (r"BGE-large + \spk{} &", r"BGE-large &"), (r"Reranker + \spk{} &", r"Reranker &"),
  ],
  "tab:components": [
   (r"\ + 句子对齐补全（= \spk{}） &", r"\ + 句子对齐补全 &"),
   ("\\midrule\n\\spk{} 去掉回填 &", "\\midrule\n\\multicolumn{7}{l}{\\textit{从 \\spk{} 中去掉一个操作}} \\\\\n\\ 去掉回填 &"),
   (r"\spk{} 去掉合并 &", r"\ 去掉合并 &"),
   (r"MMR 重排序 + 切块打包 &", r"MMR 重排序 &"),
   (r"跳过重叠块（不合并） &", r"跳过重叠块 &"),
   (r"\caption{固定 BGE 排序的逐步叠加消融（1,024 token）。", r"\caption{固定 BGE 排序的逐步叠加消融（1,024 token），逐步叠加的最后一行即 \spk{}。"),
  ],
 },
}
for name, tabs in E.items():
    p = D + "\\" + name
    t = open(p, encoding="utf-8").read()
    if "\\usepackage{adjustbox}" not in t:
        i = t.index("\\usepackage{booktabs}")
        t = t[:i] + "\\usepackage{adjustbox}\n" + t[i:]
    for lab, reps in tabs.items():
        k = t.index("\\label{%s}" % lab)
        a = t.rindex("\\begin{table}[t]", 0, k)
        b = t.index("\\end{table}", k)
        blk = t[a:b]
        for old, new in COMMON + reps:
            if blk.count(old) != 1:
                sys.exit(f"{name} {lab}: {blk.count(old)}x {old[:50]!r}")
            blk = blk.replace(old, new)
        t = t[:a] + blk + t[b:]
    shutil.copy(p, p + ".bak_r52")
    open(p, "w", encoding="utf-8", newline="").write(t)
    print(name, "ok")
