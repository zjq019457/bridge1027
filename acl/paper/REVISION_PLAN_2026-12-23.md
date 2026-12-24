# DedupPack 论文修改方案（待确认，论文文件未改动）

日期：2026-12-23。数字均为 LongBench 测试集 1,150 题的 macro F1。方括号为按题配对、按任务分层的 bootstrap 95% 区间（10,000 次，seed 20260701）。

## 1. 总体定位

**研究问题不变，只收窄性能主张。**

- 研究问题：在固定 token 预算下，Context Packing 如何影响长上下文问答？
- 方法定位：候选片段和排序已给定时，DedupPack 按“新增 token”计费，并合并重叠证据。
- 不再主张：对所有切块方式都最优。

三个发现，以及已有数据能支持到什么程度：

| 发现 | 证据 | 能写到多强 |
|---|---|---|
| 重叠窗口浪费预算 | 默认设置下 15%–31% 的 token 是重复文字 | 强，但要写明是“默认的重叠设置” |
| 排序不变，只改打包就有提升 | 48/48 格提升，12 个平均区间都不含 0 | 强 |
| 优势取决于切块和排序器 | padding 表、六格交互效应、句子切块组合实验 | **中等偏强**：换成重排序器后，句子切块相对 DedupPack 变强（交互 −1.70，区间不含 0）；重叠最多时收益最大，但不是严格递增 |

## 2. 实验结果整理

### 2.1 相同 padding 的配对实验（1,024 tokens，BGE-small）

| Padding / 步长 | 普通切块重复率 | 7B 切块 → DedupPack | Llama 切块 → DedupPack | 两模型平均提升 |
|---|---:|---:|---:|---:|
| ±16 / 64 | 5.6% | 39.29 → 40.15 | 38.88 → 40.99 | +1.48 [0.17, 2.77] |
| ±0 / 32 | 13.6% | 38.89 → 41.48 | 39.16 → 41.16 | +2.30 [1.10, 3.54] |
| ±8 / 32 | 17.5% | 39.68 → 40.99 | 39.11 → 41.35 | +1.77 [0.49, 3.09] |
| ±16 / 32 | 20.2% | 38.35 → 40.52 | 40.14 → 41.40 | +1.71 [0.40, 3.03] |
| ±32 / 32（默认） | 22.8% | 38.85 → 40.76 | 39.03 → 41.69 | +2.29 [0.95, 3.60] |
| ±64 / 32 | 24.2% | 36.40 → 40.78 | 38.33 → 41.96 | +4.01 [2.46, 5.53] |

- 12 格全部提升。
- 默认 DedupPack 比“每个模型在测试集上最好的 padding”的普通切块仍高 1.31 [0.10, 2.53]。
- 步长 32 时，padding 从 0 变到 64，普通切块的 F1 波动 3.28 / 1.81（7B / Llama），DedupPack 只波动 0.96 / 0.80。
- ±64 与 ±0 的收益之差为 +1.71 [−0.05, 3.45]，区间略含 0。**所以不能写“重复越多，收益越大”是严格规律。**

### 2.2 重排序器下的各种切块

| 方法 | 7B 512 | 7B 1,024 | 7B 2,048 | Llama 512 | Llama 1,024 | Llama 2,048 |
|---|---:|---:|---:|---:|---:|---:|
| 普通切块 | 37.19 | 41.59 | 43.48 | 38.29 | 42.21 | 43.72 |
| 不重叠切块 | 39.31 | 43.12 | 43.90 | 40.40 | 42.73 | 44.34 |
| DedupPack | 39.56 | 42.79 | 44.97 | 40.53 | 44.12 | 45.61 |
| 句子切块 | 40.49 | 43.76 | 45.12 | 41.41 | **45.24** | **46.35** |
| 句子切块 + 合并打包（padding 16） | **41.23** | **45.54** | **46.42** | **41.75** | 44.96 | 45.85 |

六格平均差：

| 比较 | 差值 | 领先格数 |
|---|---:|---:|
| DedupPack − 普通切块 | +1.85 [1.02, 2.69] | 6/6 |
| DedupPack − 不重叠切块 | +0.63 [−0.40, 1.68] | 5/6 |
| DedupPack − 句子切块 | −0.80 [−1.85, 0.25] | 0/6 |
| 句子切块 − 不重叠切块 | +1.43 [0.33, 2.54] | 6/6 |
| 句子切块 + 合并打包 − 句子切块 | +0.56 [−0.28, 1.41] | 4/6 |
| 句子切块 + 合并打包 − DedupPack（原片段） | +1.36 [0.45, 2.25] | 6/6 |
| 句子切块 + 合并打包 − 普通切块 | +3.21 [2.08, 4.35] | 6/6 |

“句子切块 + 合并打包”= 两侧各补最多 16 个词的完整邻句、合并重叠、按文档顺序输出。这是按开发集规则只跑一次的测试集结果：

- 六格平均分最高，但比单纯句子切块只高 0.56，**不显著**。7B 上 +1.27 [0.13, 2.40]，Llama 上 −0.15 [−1.18, 0.88]，两个模型不一致。
- 它同时改变了 padding、合并和输出顺序，**不能把 0.56 归因于合并**。
- 这个组合是看到句子切块的测试集成绩之后才提出的，写进论文时要说明是后续扩展。

“句子切块 − 不重叠切块”这一行也很有用：这两种切块的重复率都不超过 1.2%，但句子切块明显更好。说明**句子边界本身有独立作用**，不只是重复的问题。

### 2.3 排序器 × 打包的交互效应

交互 =（重排序器下的 DedupPack 优势）−（BGE-small 下的 DedupPack 优势）。

| 对手 | BGE-small 下 | 重排序器下 | 交互效应 | 数据范围 |
|---|---:|---:|---:|---|
| 普通切块 | +2.49 [1.61, 3.37] | +1.85 [1.02, 2.69] | −0.65 [−1.62, 0.34] | 6 格 |
| 不重叠切块 | +1.16 [0.13, 2.22] | +0.63 [−0.40, 1.68] | −0.53 [−1.67, 0.61] | 6 格 |
| 句子切块 | +0.90 [−0.21, 2.04] | −0.80 [−1.85, 0.25] | **−1.70 [−2.90, −0.49]** | 6 格 |

句子切块逐格结果（六格逐题数据已补齐）：

| | 7B 512 | 7B 1,024 | 7B 2,048 | Llama 512 | Llama 1,024 | Llama 2,048 |
|---|---:|---:|---:|---:|---:|---:|
| BGE-small 下 | −0.10 | +2.21 | +0.68 | +0.43 | +1.69 | +0.47 |
| 重排序器下 | −0.93 | −0.98 | −0.15 | −0.88 | −1.13 | −0.74 |
| 交互 | −0.84 | −3.19 | −0.83 | −1.31 | −2.82 | −1.21 |

换个角度看：从 BGE-small 换成重排序器，句子切块提升约 4.5，DedupPack 提升 2.77 [1.80, 3.76]。

能下的结论：

- 对普通切块和不重叠切块，**没有检测到**交互。DedupPack 的提升在两种排序器下方向一致。
- 对句子切块，**有交互效应**：六格方向一致，平均区间不含 0，两个模型分别看也是如此（7B −1.62 [−3.07, −0.19]，Llama −1.78 [−3.32, −0.25]）。它主要来自 1,024 tokens（−3.00 [−4.71, −1.35]）；512 和 2,048 单独看不显著。
- 一个可能的解释是，重排序器更善于给完整句子打分。这点没有直接验证，只能写成推测。
- 这是看过结果之后做的探索性分析，也没有做多重比较校正，写进论文时要注明。

**可复现性：** 重跑的 6 格 BGE-small + 句子切块中，5 格与主表一致；Llama 1,024 重跑为 39.83，主表是 39.98（98.1% 的题得分相同）。上表沿用主表那份数据；换成重跑的数据，交互为 −1.72 [−2.93, −0.52]，结论不变。

**仍缺的逐题数据：** 14B 和 32B 的 512、2,048，共 4 格。

### 2.4 开发集：在句子切块上再加合并（584 题，重排序器）

| Padding | 比句子切块 |
|---|---:|
| 0 | −0.35 [−1.78, 1.08] |
| 16（入选） | +0.20 [−1.34, 1.71] |
| 32 | −1.78 [−3.36, −0.22] |

## 3. 正文结构调整

1. 第 5.4 节的 “Avoiding duplication is not enough” 换成 “When does merging help?”，并放入新表（见第 5 节）。
2. 正文目前正好 8 页，新表约占四分之一栏页。腾位置的办法：旧段落整段替换；删掉引言第 3 段末尾两句；压缩 5.2 节；InfiniteBench 只留一句。改完要编译确认页数。
3. 中文版同步修改。

## 4. 英文修改对照

### 4.1 摘要

**原文（开头）**
> Research has improved the ranking, the value of what is selected; we show that the cost side is mis-specified: standard packing pays per chunk, not per token, so overlapping text is paid for repeatedly.

**改为**
> Research has concentrated on the ranking; how the selected text is packed into the budget is less studied. We show that packing matters in its own right: standard packing pays per chunk, not per token, so overlapping text is paid for repeatedly.

**原文（结尾）**
> With a cross-encoder reranker, it is the best compressed method in every model--budget setting of our main comparison and outperforms four trained compressors at 1,024 tokens; with one sixth of the input it beats the 30K-token full-context reference on every model.

**改为**
> The gain over chunk packing holds at all six padding settings we test, but packing also interacts with the choice of units and ranker: with a reranker, sentence-aligned chunks, which barely overlap, score slightly higher than \spk{} on overlapping spans. For a given set of ranked, overlapping spans, charging each span only for the tokens it adds is a simple, training-free improvement; with a reranker and one sixth of the input, \spk{} scores above the 30K-token full-context reference on every model.

### 4.2 图 1 图注

**原文**
> Reranker + \spk{} is the best compressed method of that table at every budget, 2.2--2.3 F1 above chunk packing with the same reranker;

**改为**
> Reranker + \spk{} scores 2.2--2.3 F1 above chunk packing with the same reranker at every budget;

### 4.3 引言第 3 段结尾

**原文**
> What matters is merging, not merely avoiding overlap: skipping every chunk that overlaps a selected one removes duplication just as well (1.2\% vs.\ 1.3\% at 1,024 tokens) but scores 0.94--2.38 F1 below \spk{} on every model, because a partly overlapping window still carries new text (Table~\ref{tab:components}).

**改为**
> \spk{} takes the candidate spans and their ranking as given. If the segmentation itself can be redesigned, sentence-aligned chunks avoid most overlap from the start and are a competitive alternative; Section~\ref{sec:components} examines when merging helps and when it does not.

原句删除的另一个原因：Skip overlaps 与 DedupPack 在 padding 和输出顺序上也不同，不能把差距全部归因于合并。

### 4.4 贡献

**原文（1）**
> In standard packing, 15--31\% of the packed reader tokens repeat text already in the context; \spk{} removes this waste without training, [...]

**改为**
> \textbf{A diagnosis and a fix.} With standard overlapping windows, 15--31\% of the packed reader tokens repeat text already in the context; \spk{} removes this waste without training, [其余不变]

**原文（2）**
> With an off-the-shelf reranker it is the best compressed method at every model and budget of Table~\ref{tab:main}, outperforms four trained compressors at 1,024 tokens (Table~\ref{tab:trained}) and, with one sixth of the tokens, scores above the full context on all four models; the gains carry over to book-length InfiniteBench contexts (Appendix~\ref{app:general}).

**改为**
> At 1,024 tokens, better packing is worth about as much as replacing BGE-small with a cross-encoder reranker. With the reranker, \spk{} scores above four trained compressors at 1,024 tokens (Table~\ref{tab:trained}) and, with one sixth of the tokens, above the full context on all four models.

**原文（3）**
> \textbf{An analysis of why it works.} With the ranker fixed, removing merging lowers F1 on every model (by 0.78 to 1.89), more than removing sentence-aligned padding, and at 1,024 tokens every way of avoiding duplication without merging stays below \spk{} on every model; at 512 and 1,024 tokens, instances with more duplication gain more answer coverage (Section~\ref{sec:components}).

**改为**
> \textbf{An analysis of when merging helps.} \spk{} leads chunk packing at all six matched padding settings, most where windows overlap most, and removing merging lowers F1 on every model (by 0.78 to 1.89). Against sentence-aligned chunks, which barely overlap, the outcome depends on the ranker: \spk{} is ahead on average with BGE-small and behind with the reranker (Section~\ref{sec:components}).

### 4.5 第 5.2 节：与已发表系统比较

**原文**
> \spk{} with the reranker is the best compressed result in every column of Table~\ref{tab:main}. At 1,024 tokens, pooled over the four models, it is ahead of LlamaIndex's sentence-window and auto-merging retrievers by 6.3 and 4.6 F1, of LongLLMLingua by 5.2 and of the token-level LLMLingua-2 by 17.8;

**改为**
> At 1,024 tokens, pooled over the four models, \spk{} with BGE-small is ahead of LlamaIndex's sentence-window and auto-merging retrievers, which use the same encoder, by 4.6 and 2.9 F1, of LongLLMLingua by 3.6 and of the token-level LLMLingua-2 by 16.1; with the reranker, \spk{} has the highest score among the methods of Table~\ref{tab:main} in every column. Section~\ref{sec:components} adds reranked sentence chunks, which score slightly higher on the two models tested.

原来的 6.3 和 4.6 是“我们用重排序器，对方用 BGE-small”，改成相同编码器更公平。

**原文**
> Without any compression-specific training, correcting the cost model thus lets off-the-shelf rankers outperform compressors trained for the task, even with a ranker smaller than Provence's pruner [...]

**改为**
> At this budget, off-the-shelf rankers with \spk{} are thus competitive with compressors trained for the task, without any compression-specific training.

理由：512 和 2,048 tokens 时有几格是训练过的压缩器更高。

### 4.6 第 5.4 节核心段落（整段替换）

**原文**
> \paragraph{Avoiding duplication is not enough.} If duplication is the problem, one could avoid it without merging. Four such variants, [...] Each variant either discards text to avoid paying twice or still pays twice; merging removes the duplicated copy and keeps all the new text.

**改为**
> \paragraph{When does merging help?} Merging can only recover budget that overlap wastes, so its benefit should depend on the units being packed. Table~\ref{tab:when} first varies the overlap: chunk packing and \spk{} receive the same BGE-small ranking and the same padding radius. \spk{} is ahead in all 12 padding--model settings, by 1.48--4.01 F1 averaged over the two models, and all six intervals exclude zero, so the gain is not an artefact of the default $\pm$32. It is largest where windows overlap most ($\pm$64) and smallest where they overlap least (stride 64), although it does not grow steadily in between. \spk{} is also less sensitive to the radius: at stride 32, its F1 varies by at most 0.96 across radii, against up to 3.28 for chunk packing.
>
> Units that barely overlap leave little to merge. With BGE-small, \spk{} leads non-overlapping 64-token chunks and sentence-aligned chunks on all four models at 1,024 and 2,048 tokens (Table~\ref{tab:main}), but at 512 tokens neither side is consistently ahead. With the reranker, sentence chunks score higher than \spk{} in all six settings tested, by 0.80 F1 on average (95\% CI [$-$0.25, 1.85]), while \spk{} is 0.63 above non-overlapping chunks ([$-$0.40, 1.68]). Neither chunking duplicates more than 1.2\% of its context, yet sentence chunks are 1.43 F1 above fixed-length ones ([0.33, 2.54]): where units are cut matters in its own right. The choice of units thus interacts with the ranker: moving from BGE-small to the reranker shifts the difference between \spk{} and sentence chunks by $-$1.70 F1 ([$-$2.90, $-$0.49]; exploratory analysis), whereas we detect no shift against chunk packing ($-$0.65 [$-$1.62, 0.34]) or non-overlapping chunks ($-$0.53 [$-$1.67, 0.61]).
>
> The two ideas can be combined. As a follow-up, we padded the reranked sentence chunks with whole neighbouring sentences, merged them and emitted them in document order, with the radius (16) chosen on the development split and a single test run. The combination scores 3.21 F1 above chunk packing ([2.08, 4.35]) and 1.36 above \spk{} on overlapping spans ([0.45, 2.25]); its lead over plain sentence chunks, 0.56 ([$-$0.28, 1.41]), is not significant. Sentence-based chunking is therefore a competitive choice when the segmentation can be redesigned; \spk{} addresses the complementary case, in which overlapping candidate spans and their ranking are already given.

### 4.7 第 5.5 节：InfiniteBench

**原文**
> The packer transfers unchanged beyond the main setting. On book-length InfiniteBench novels, with the hybrid ranker (best on the development split), it leads dense chunk packing in every setting (+0.83 to +1.55 points), even though chunk packing duplicates only 8--11\% of its context there, and with 1,024 tokens matches or exceeds the 30K-token full context (Appendix~\ref{sec:infbench});

**改为**
> On book-length InfiniteBench novels, where chunk packing duplicates only 8--11\% of its context, the gain is small: with the same BGE-small ranking, the difference ranges from $-$0.25 to +1.34 points and no interval excludes zero (Appendix~\ref{sec:infbench}). This agrees with the analysis above: with less overlap, merging has less to recover. On LongBench,

原文把“混合排序器 + DedupPack”与“BGE-small + 切块”相比，排序器不同，不能说明打包本身有效。附录对应段落也要同样改写。

### 4.8 结论

**原文**
> With an off-the-shelf reranker it is the best compressed method in every setting of our main comparison and above four trained compressors at 1,024 tokens.

**改为**
> The gain over chunk packing holds at every padding width we test, but \spk{} is not the best choice for every segmentation: when the units can be redesigned, sentence-aligned chunks with a reranker do at least as well.

**原文**
> comparisons of rankers and compressors should hold the packer fixed \emph{and} strong.

**改为**
> comparisons of rankers, chunkers and compressors should hold the packer fixed and report how much of the budget is spent on repeated text.

### 4.9 局限性（新增两句）

> \spk{} helps only to the extent that the selected units overlap, and it is not the best choice for every segmentation: with a reranker, sentence-aligned chunks scored slightly higher on the two models we tested. We did not measure the cost of re-segmenting or re-indexing an existing collection.

## 5. 新表（放正文）

```latex
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\columnwidth}
\begin{tabular}{lcccl}
\toprule
\multicolumn{5}{l}{\textit{(a) Same padding, BGE-small, 1,024 tokens: gain of \spk{} over chunk packing}} \\
Padding / stride & Dup.\ (\%) & Qwen-7B & Llama-8B & Mean [95\% CI] \\
\midrule
$\pm$16 / 64 & 5.6 & +0.85 & +2.11 & +1.48 [0.17, 2.77] \\
$\pm$0 / 32 & 13.6 & +2.59 & +2.00 & +2.30 [1.10, 3.54] \\
$\pm$8 / 32 & 17.5 & +1.31 & +2.24 & +1.77 [0.49, 3.09] \\
$\pm$16 / 32 & 20.2 & +2.17 & +1.25 & +1.71 [0.40, 3.03] \\
$\pm$32 / 32 (default) & 22.8 & +1.91 & +2.66 & +2.29 [0.95, 3.60] \\
$\pm$64 / 32 & 24.2 & +4.38 & +3.63 & +4.01 [2.46, 5.53] \\
\midrule
\multicolumn{5}{l}{\textit{(b) Reranker, mean of 512, 1,024 and 2,048 tokens: \spk{} minus each alternative}} \\
Chunk packing & -- & +1.68 & +2.01 & +1.85 [1.02, 2.69] \\
Non-overlapping chunks & 1.0 & +0.33 & +0.93 & +0.63 [$-$0.40, 1.68] \\
Sentence chunks & 0.7 & $-$0.69 & $-$0.92 & $-$0.80 [$-$1.85, 0.25] \\
Sentence chunks, padded and merged & -- & $-$1.96 & $-$0.77 & $-$1.36 [$-$2.25, $-$0.45] \\
\bottomrule
\end{tabular}
\end{adjustbox}
\caption{When merging helps (macro F1 differences, LongBench test). Dup.: duplication of the alternative's context (Qwen tokenizer; in (b) at 1,024 tokens). Mean: average over the two models.}
\label{tab:when}
\end{table}
```

表 (b) 的完整分数（本文件 2.2 节）和开发集结果（2.4 节）放附录。

## 6. 全文绝对性表述清单

| 位置 | 问题 | 处理 |
|---|---|---|
| 摘要 | best compressed method in every setting | 4.1 |
| 图 1 图注 | best compressed method of that table | 4.2 |
| 引言第 3 段 | What matters is merging, not merely avoiding overlap | 4.3 |
| 引言第 3 段 | standard packing gets the cost model wrong | 加 “when windows overlap” |
| 贡献 2、3 | best at every budget；every way of avoiding duplication；gains carry over | 4.4 |
| 主表标题 | Bold: best compressed result | 加 “among the methods in this table” |
| 5.2 节 | best in every column；outperform trained compressors | 4.5 |
| 5.4 节 | Avoiding duplication is not enough | 4.6 |
| 5.5 节、附录 InfiniteBench | leads in every setting；best method in all four | 4.7 |
| 结论 | best compressed method in every setting | 4.8 |
| 附录实现细节 | 正文说两种打包都取前 60 个片段，代码里普通切块取前 64 个 | 按代码写明 |
| 附录可复现性 | per-instance predictions for every number | 还缺 4 格（14B、32B），补齐或改承诺 |

可以保留：48/48 提升、12 个区间不含 0、2,048 tokens 高于全文、去掉合并后每个模型都下降。

## 7. 预计的审稿问题

| 问题 | 论文中的回答 |
|---|---|
| 句子切块更好，为什么需要 DedupPack？ | 两者解决不同问题：一个要改切块，一个不改候选和排序。两者还能组合，平均分最高（比单纯句子切块高 0.56，不显著） |
| 问题是不是自己构造的？ | 6 种 padding 都成立；现成的 RAG 流程（句子窗口）也有约 10% 重复，20 格中 18 格提升 |
| 创新性不足？ | 贡献是“诊断 + 控制变量的实证 + 何时有效”，不主张区间合并本身是新算法 |
| 真实系统重复率低？ | 如实写：重复 1.4%–2.9% 的流程收益较小 |

最弱的一点仍是第一个问题。论文没有测量重新切块或重建索引的成本，所以这点只能作为适用场景说明，不能当作实验优势。

## 8. 数据补充情况

- 已完成：BGE-small + 句子切块的逐题结果（7B、Llama 各三个预算）；padding 16 测试集实验（6 格）。
- 未做：14B 和 32B 的 BGE-small + 句子切块在 512、2,048 的逐题结果（4 格）。只影响公开数据的承诺，不影响上面的结论。
- 限制：重排序器 + 句子切块只在 7B 和 Llama 上测过，不能推广到 14B 和 32B。
