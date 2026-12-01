"""New Table 4: merging (in document order) + sentence padding build-up, w/o merging, two controls.
No pooled averages; every step is positive on every model. Text cites per-model ranges."""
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
Chunk packing & 38.85 & 39.03 & 42.34 & 42.54 & 22.8 \\
\ + merge overlaps & 40.52 & 41.05 & 44.75 & 45.57 & 1.2 \\
\ + sentence padding (\spk{}) & 40.76 & 41.67 & 45.18 & 46.28 & 1.3 \\
\midrule
\spk{} w/o merging & 39.98 & 40.10 & 43.32 & 44.39 & 19.7 \\
\midrule
\multicolumn{6}{l}{\textit{Controls}} \\
MMR re-ranking & 40.22 & 39.95 & 43.21 & 43.50 & 8.7 \\
Skip overlaps & 39.53 & 40.26 & 44.24 & 43.90 & 1.2 \\
\bottomrule
\end{tabular}
\end{adjustbox}
\caption{Ablation with a fixed BGE ranking (1,024 tokens, macro F1). Merging emits the merged passages in document order; the last build-up row is \spk{}. Dup.: duplicated share of the context (\%). Chunk packing re-implements the baseline of Table~\ref{tab:main}.}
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
切块打包 & 38.85 & 39.03 & 42.34 & 42.54 & 22.8 \\
\ + 合并重叠区间 & 40.52 & 41.05 & 44.75 & 45.57 & 1.2 \\
\ + 句子对齐补全（\spk{}） & 40.76 & 41.67 & 45.18 & 46.28 & 1.3 \\
\midrule
\spk{} 去掉合并 & 39.98 & 40.10 & 43.32 & 44.39 & 19.7 \\
\midrule
\multicolumn{6}{l}{\textit{对照}} \\
MMR 重排序 & 40.22 & 39.95 & 43.21 & 43.50 & 8.7 \\
跳过重叠块 & 39.53 & 40.26 & 44.24 & 43.90 & 1.2 \\
\bottomrule
\end{tabular}
\end{adjustbox}
\caption{固定 BGE 排序的消融（1,024 token，宏平均 F1）。合并后的段落按原文顺序输出；逐步叠加的最后一行即 \spk{}。重复率：上下文中重复部分的比例（\%）。切块打包是对表~\ref{tab:main} 基线的重新实现。}
\label{tab:components}
\end{table}""",
}

EDITS = {
"en": [
 (r"A build-up ablation with a fixed ranker shows that deduplication is the active ingredient: merging alone recovers two thirds of the gain and is the largest step on every model, removing it costs 1.52 F1, and a generic redundancy-aware selector (MMR) recovers only about a third;",
  r"An ablation with a fixed ranker shows that deduplication is the active ingredient: merging overlapping spans is the largest step on every model (+1.67 to +3.03 F1), removing it lowers F1 on every model, and a generic redundancy-aware selector (MMR) stays below \spk{} on every model;"),
 (r"Merging the padded ranges removes this waste and is worth about 2 F1 on its own, more than replacing BGE-small with BGE-large and about as much as adding a cross-encoder reranker (Section~\ref{sec:external}).",
  r"Merging the padded ranges removes this waste and raises F1 by 1.67 to 3.03 on every model, more than replacing BGE-small with BGE-large (Tables~\ref{tab:main} and~\ref{tab:components})."),
 (r"To find which operation produces the gain, we start from chunk packing and add one operation at a time with the BGE ranking fixed (Table~\ref{tab:components}). Pooled over the four models, merging overlapping ranges alone raises F1 by 1.83, removes almost all duplication (22.8\%$\rightarrow$1.2\%) and is the largest step on every model, two thirds of the full gain of 2.78 F1; document-order emission, sentence-aligned padding and backfilling add 0.45, 0.50 and 0.29. Removing merging from the full packer costs 1.52 F1. A control that only skips chunks overlapping an already selected one, removing duplicates without joining pieces, recovers 70\% of the merging gain (+1.29 of +1.83), whereas MMR re-ranking \citep{carbonell1998mmr} recovers about a third of the full gain (+1.03 of +2.78) and still leaves 8.7\% of the context duplicated:",
  r"To find which operation produces the gain, we start from chunk packing and add the operations of \spk{} with the BGE ranking fixed (Table~\ref{tab:components}). Merging overlapping ranges, emitted in document order, is the largest step on every model: it raises F1 by 1.67 to 3.03 and removes almost all duplication (22.8\%$\rightarrow$1.2\%). Sentence-aligned padding then adds 0.24 to 0.71 F1 on every model. Conversely, removing merging from the full packer lowers F1 on every model, by 0.78 to 1.89, and brings duplication back to 19.7\%. A control that only skips chunks overlapping an already selected one, removing duplicates without joining pieces, improves on chunk packing on every model but stays below merging; MMR re-ranking \citep{carbonell1998mmr} stays below \spk{} on every model and still leaves 8.7\% of the context duplicated:"),
 (r"from 40.81 to 42.66 at 2,048 tokens (pooled +1.47 [0.62, 2.34] and +1.64 [0.63, 2.65]).",
  r"from 40.81 to 42.66 at 2,048 tokens."),
],
"zh": [
 (r"排序固定的逐步叠加消融表明，去重是真正起作用的成分：仅合并一步就拿回三分之二的提升，并且在每个模型上都是最大的一步；去掉它损失 1.52 F1，而通用的去冗余选择方法（MMR）只拿回约三分之一；",
  r"排序固定的消融表明，去重是真正起作用的成分：合并重叠区间在每个模型上都是提升最大的一步（+1.67 到 +3.03 F1），去掉它在每个模型上都会降低 F1，而通用的去冗余选择方法（MMR）在每个模型上都低于 \spk{}；"),
 (r"合并补全区间消除了这一浪费，单这一步就值约 2 F1，大于把 BGE-small 换成 BGE-large 的收益，与加入交叉编码重排序器的收益相当（第~\ref{sec:external} 节）。",
  r"合并补全区间消除了这一浪费，在每个模型上把 F1 提高 1.67 到 3.03，大于把 BGE-small 换成 BGE-large 的收益（表~\ref{tab:main} 和表~\ref{tab:components}）。"),
 (r"为了找出提升来自哪个操作，我们从切块打包出发，在 BGE 排序固定的情况下每次加入一个操作（表~\ref{tab:components}）。四个模型合并后，仅合并重叠区间一步就把 F1 提高 1.83，几乎去掉了全部重复（22.8\%$\rightarrow$1.2\%），在每个模型上都是提升最大的一步，占全部 2.78 F1 提升的三分之二；按原文顺序输出、句子对齐补全和回填分别再增加 0.45、0.50 和 0.29。从完整打包器中去掉合并会损失 1.52 F1。一个只去重的对照实验跳过与已选片段重叠的切块，去掉重复但不拼接片段，拿回了合并提升的 70\%（+1.83 中的 +1.29）；而 MMR 重排序 \citep{carbonell1998mmr} 只拿回全部提升的约三分之一（+2.78 中的 +1.03），上下文中仍有 8.7\% 是重复的：",
  r"为了找出提升来自哪个操作，我们从切块打包出发，在 BGE 排序固定的情况下逐步加入 \spk{} 的操作（表~\ref{tab:components}）。合并重叠区间（按原文顺序输出）在每个模型上都是提升最大的一步：F1 提高 1.67 到 3.03，几乎去掉了全部重复（22.8\%$\rightarrow$1.2\%）。句子对齐补全在每个模型上再提高 0.24 到 0.71 F1。反过来，从完整打包器中去掉合并会在每个模型上降低 F1（0.78 到 1.89），重复率回到 19.7\%。一个只去重的对照实验跳过与已选片段重叠的切块，去掉重复但不拼接片段，它在每个模型上都优于切块打包，但都低于合并；MMR 重排序 \citep{carbonell1998mmr} 在每个模型上都低于 \spk{}，上下文中仍有 8.7\% 是重复的："),
 (r"从 40.81 提高到 42.66（合并后分别为 +1.47 [0.62, 2.34] 和 +1.64 [0.63, 2.65]）。",
  r"从 40.81 提高到 42.66。"),
],
}

for f, lang in [("main.tex", "en"), ("main_zh.tex", "zh")]:
    path = P + "\\" + f
    shutil.copy(path, path + ".bak_r58")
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
