"""Table 4 v3: baseline and controls on top, DedupPack with one operation removed, DedupPack last.
Text follows the leave-one-out reading; per-model ranges only."""
import shutil

P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"

TAB = {
"en": r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\columnwidth}
\begin{tabular}{lccccc}
\toprule
1,024 tokens & \shortstack{Qwen\\7B} & \shortstack{Llama\\8B} & \shortstack{Qwen\\14B} & \shortstack{Qwen\\32B} & Dup. \\
\midrule
\multicolumn{6}{l}{\textit{Baseline and controls}} \\
Chunk packing & 38.85 & 39.03 & 42.34 & 42.54 & 22.8 \\
MMR re-ranking & 40.22 & 39.95 & 43.21 & 43.50 & 8.7 \\
Skip overlaps & 39.53 & 40.26 & 44.24 & 43.90 & 1.2 \\
\midrule
\multicolumn{6}{l}{\textit{\spk{} with one operation removed}} \\
\ w/o merging & 39.98 & 40.10 & 43.32 & 44.39 & 19.7 \\
\ w/o sentence padding & 40.52 & 41.05 & 44.75 & 45.57 & 1.2 \\
\midrule
\spk{} & \textbf{40.76} & \textbf{41.67} & \textbf{45.18} & \textbf{46.28} & 1.3 \\
\bottomrule
\end{tabular}
\end{adjustbox}
\caption{Ablation with a fixed BGE ranking (1,024 tokens, macro F1). MMR re-ranking and skipping overlapping chunks are redundancy-aware variants of chunk packing. All rows admit spans under the exact budget and skip those that do not fit. Dup.: duplicated share of the context (\%). Chunk packing re-implements the baseline of Table~\ref{tab:main}. Bold: best.}
\label{tab:components}
\end{table}""",
"zh": r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\columnwidth}
\begin{tabular}{lccccc}
\toprule
1,024 token & \shortstack{Qwen\\7B} & \shortstack{Llama\\8B} & \shortstack{Qwen\\14B} & \shortstack{Qwen\\32B} & 重复率 \\
\midrule
\multicolumn{6}{l}{\textit{基线与对照}} \\
切块打包 & 38.85 & 39.03 & 42.34 & 42.54 & 22.8 \\
MMR 重排序 & 40.22 & 39.95 & 43.21 & 43.50 & 8.7 \\
跳过重叠块 & 39.53 & 40.26 & 44.24 & 43.90 & 1.2 \\
\midrule
\multicolumn{6}{l}{\textit{从 \spk{} 中去掉一个操作}} \\
\ 去掉合并 & 39.98 & 40.10 & 43.32 & 44.39 & 19.7 \\
\ 去掉句子对齐补全 & 40.52 & 41.05 & 44.75 & 45.57 & 1.2 \\
\midrule
\spk{} & \textbf{40.76} & \textbf{41.67} & \textbf{45.18} & \textbf{46.28} & 1.3 \\
\bottomrule
\end{tabular}
\end{adjustbox}
\caption{固定 BGE 排序的消融（1,024 token，宏平均 F1）。MMR 重排序和跳过重叠块是考虑冗余的切块打包变体。所有行都按精确预算纳入片段，放不下的跳过。重复率：上下文中重复部分的比例（\%）。切块打包是对表~\ref{tab:main} 基线的重新实现。粗体：最好。}
\label{tab:components}
\end{table}""",
}

EDITS = {
"en": [
 (r"merging overlapping spans is the largest step on every model (+1.67 to +3.03 F1), removing it lowers F1 on every model, and a generic",
  r"removing merging lowers F1 on every model (by 0.78 to 1.89), more than removing sentence-aligned padding, and a generic"),
 (r"Merging the padded ranges removes this waste and raises F1 by 1.67 to 3.03 on every model, more than",
  r"Merging the padded ranges removes this waste: even without sentence-aligned padding, \spk{} raises F1 over chunk packing by 1.67 to 3.03 on every model, more than"),
 (r"To find which operation produces the gain, we start from chunk packing and add the operations of \spk{} with the BGE ranking fixed (Table~\ref{tab:components}). Merging overlapping ranges, emitted in document order, is the largest step on every model: it raises F1 by 1.67 to 3.03 and removes almost all duplication (22.8\%$\rightarrow$1.2\%). Sentence-aligned padding then adds 0.24 to 0.71 F1 on every model. Conversely, removing merging from the full packer lowers F1 on every model, by 0.78 to 1.89, and brings duplication back to 19.7\%. A control that only skips chunks overlapping an already selected one, removing duplicates without joining pieces, improves on chunk packing on every model but stays below merging; MMR re-ranking \citep{carbonell1998mmr} stays below \spk{} on every model and still leaves 8.7\% of the context duplicated:",
  r"To find which operation produces the gain, we remove one operation at a time from \spk{} with the BGE ranking fixed (Table~\ref{tab:components}). Removing merging lowers F1 on every model, by 0.78 to 1.89, and brings duplication back to 19.7\%; removing sentence-aligned padding lowers it by 0.24 to 0.71. Even without sentence-aligned padding, \spk{} outperforms chunk packing on every model, by 1.67 to 3.03 F1, and removes almost all duplication (22.8\%$\rightarrow$1.2\%). Two redundancy-aware variants of chunk packing improve on it but stay below \spk{} on every model: skipping chunks that overlap an already selected one, which removes duplicates without joining pieces, and MMR re-ranking \citep{carbonell1998mmr}, which still leaves 8.7\% of the context duplicated:"),
],
"zh": [
 (r"合并重叠区间在每个模型上都是提升最大的一步（+1.67 到 +3.03 F1），去掉它在每个模型上都会降低 F1，而通用的",
  r"去掉合并在每个模型上都会降低 F1（0.78 到 1.89），降幅大于去掉句子对齐补全，而通用的"),
 (r"合并补全区间消除了这一浪费，在每个模型上把 F1 提高 1.67 到 3.03，大于",
  r"合并补全区间消除了这一浪费：即使不做句子对齐补全，\spk{} 也在每个模型上比切块打包高 1.67 到 3.03 F1，大于"),
 (r"为了找出提升来自哪个操作，我们从切块打包出发，在 BGE 排序固定的情况下逐步加入 \spk{} 的操作（表~\ref{tab:components}）。合并重叠区间（按原文顺序输出）在每个模型上都是提升最大的一步：F1 提高 1.67 到 3.03，几乎去掉了全部重复（22.8\%$\rightarrow$1.2\%）。句子对齐补全在每个模型上再提高 0.24 到 0.71 F1。反过来，从完整打包器中去掉合并会在每个模型上降低 F1（0.78 到 1.89），重复率回到 19.7\%。一个只去重的对照实验跳过与已选片段重叠的切块，去掉重复但不拼接片段，它在每个模型上都优于切块打包，但都低于合并；MMR 重排序 \citep{carbonell1998mmr} 在每个模型上都低于 \spk{}，上下文中仍有 8.7\% 是重复的：",
  r"为了找出提升来自哪个操作，我们在 BGE 排序固定的情况下，每次从 \spk{} 中去掉一个操作（表~\ref{tab:components}）。去掉合并会在每个模型上降低 F1（0.78 到 1.89），重复率回到 19.7\%；去掉句子对齐补全会降低 0.24 到 0.71 F1。即使不做句子对齐补全，\spk{} 也在每个模型上比切块打包高 1.67 到 3.03 F1，并几乎去掉了全部重复（22.8\%$\rightarrow$1.2\%）。两种考虑冗余的切块打包变体都优于切块打包，但在每个模型上都低于 \spk{}：一种跳过与已选片段重叠的切块，去掉重复但不拼接片段；另一种是 MMR 重排序 \citep{carbonell1998mmr}，上下文中仍有 8.7\% 是重复的："),
],
}

for f, lang in [("main.tex", "en"), ("main_zh.tex", "zh")]:
    path = P + "\\" + f
    shutil.copy(path, path + ".bak_r60")
    t = open(path, encoding="utf-8").read()
    k = t.index(r"\label{tab:components}")
    a = t.rindex(r"\begin{table", 0, k)
    b = t.index(r"\end{table}", k) + len(r"\end{table}")
    t = t[:a] + TAB[lang] + t[b:]
    for old, new in EDITS[lang]:
        assert t.count(old) == 1, (f, old[:60], t.count(old))
        t = t.replace(old, new)
    open(path, "w", encoding="utf-8").write(t)
    print(f, "ok")
