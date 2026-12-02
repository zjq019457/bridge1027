"""Table 4: add 'w/o document order' (run24, BGE ranking, 1,024 tokens); drop bold (Qwen-14B column ties).
Text: 6.3 sentence and the method lead sentence."""
import shutil
P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
EDITS = {
"main.tex": [
 ("\\ w/o sentence padding & 40.52 & 41.05 & 44.75 & 45.57 & 1.2 \\\\\n",
  "\\ w/o sentence padding & 40.52 & 41.05 & 44.75 & 45.57 & 1.2 \\\\\n\\ w/o document order & 39.96 & 41.01 & 45.18 & 45.31 & 1.3 \\\\\n"),
 (r"\spk{} & \textbf{40.76} & \textbf{41.67} & \textbf{45.18} & \textbf{46.28} & 1.3 \\",
  r"\spk{} & 40.76 & 41.67 & 45.18 & 46.28 & 1.3 \\"),
 (r" Chunk packing re-implements the baseline of Table~\ref{tab:main}. Bold: best.}",
  r" Chunk packing re-implements the baseline of Table~\ref{tab:main}.}"),
 (r"removing sentence-aligned padding lowers it by 0.24 to 0.71.",
  r"removing sentence-aligned padding lowers it by 0.24 to 0.71 on every model, and emitting the merged passages in rank order rather than document order lowers it by 0.66 to 0.97 on three models and leaves it unchanged on Qwen2.5-14B."),
 (r"\spk{} changes two operations of standard chunk packing: how the padded ranges of the selected spans are combined, and where the padding stops.",
  r"\spk{} changes how standard chunk packing combines and orders the padded ranges of the selected spans, and where the padding stops."),
],
"main_zh.tex": [
 ("\\ 去掉句子对齐补全 & 40.52 & 41.05 & 44.75 & 45.57 & 1.2 \\\\\n",
  "\\ 去掉句子对齐补全 & 40.52 & 41.05 & 44.75 & 45.57 & 1.2 \\\\\n\\ 去掉按原文顺序输出 & 39.96 & 41.01 & 45.18 & 45.31 & 1.3 \\\\\n"),
 (r"\spk{} & \textbf{40.76} & \textbf{41.67} & \textbf{45.18} & \textbf{46.28} & 1.3 \\",
  r"\spk{} & 40.76 & 41.67 & 45.18 & 46.28 & 1.3 \\"),
 (r"切块打包是对表~\ref{tab:main} 基线的重新实现。粗体：最好。}",
  r"切块打包是对表~\ref{tab:main} 基线的重新实现。}"),
 (r"去掉句子对齐补全会降低 0.24 到 0.71 F1。",
  r"去掉句子对齐补全会在每个模型上降低 0.24 到 0.71 F1；把合并后的段落按排名顺序而不是原文顺序输出，会在三个模型上降低 0.66 到 0.97 F1，在 Qwen2.5-14B 上持平。"),
 (r"\spk{} 改变了标准切块打包中的两个操作：选中片段补全后的区间如何组合，以及补全在哪里停止。",
  r"\spk{} 改变了标准切块打包中补全区间的组合与排列方式，以及补全在哪里停止。"),
],
}
for f, eds in EDITS.items():
    path = P + "\\" + f
    shutil.copy(path, path + ".bak_r63")
    t = open(path, encoding="utf-8").read()
    for old, new in eds:
        assert t.count(old) == 1, (f, old[:60], t.count(old))
        t = t.replace(old, new)
    open(path, "w", encoding="utf-8").write(t)
    print(f, "ok")
