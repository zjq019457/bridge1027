"""Clarity pass: unclear wording, defensive sentences reframed to advance the argument, two claims aligned with data.
Every (old, new) pair must match exactly `count` times (default 1)."""
import shutil, sys
P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"

EN = [
# abstract
(r"With \spk{} frozen on a development split, we run the LongBench test set once with four LLMs (7B--32B), five off-the-shelf rankers and budgets of 512--2,048 tokens.",
 r"Designed on a development split, \spk{} is applied unchanged to four LLMs (7B--32B), five off-the-shelf rankers and budgets of 512--2,048 tokens on the LongBench test set."),
# intro p3
(r"In addition, 94\% of packed pieces end in the middle of a sentence, and greedy admission leaves part of the budget unused. Under a hard budget, every duplicated or broken token is a token not spent on evidence.",
 r"In addition, 94\% of packed pieces end in the middle of a sentence, and admitting whole fixed-size chunks leaves part of the budget unused. Under a hard budget, every duplicated or unused token is a token not spent on evidence."),
# intro p4 cross-reference
(r"removing it helps strong rankers as well as weak ones (Section~\ref{sec:external}).",
 r"removing it helps strong rankers as well as weak ones (Section~\ref{sec:agnostic})."),
# intro p5
(r"We evaluate \spk{} under a protocol designed to leave little room for doubt. Every design choice of the packer was fixed on a development split built from LongBench-E with all LongBench test questions removed; the LongBench test set was then run once with each ranker. All methods share the candidate spans, the prompt wrapper, the model, greedy decoding, the scorer, and a budget counted with the downstream tokenizer. We test four instruction models from 7B to 32B parameters, five off-the-shelf rankers and three budgets, and report paired bootstrap tests. Our contributions are:",
 r"Because \spk{} changes only the packing step, our evaluation holds everything else fixed: all methods share the prompt wrapper, the model, greedy decoding, the scorer and a budget counted with the downstream tokenizer, and all span-based methods share the candidate spans, so the difference between two packers with the same ranker is the difference in how they build the context. The packer was designed on a development split built from LongBench-E without any LongBench test question, and then applied unchanged to four instruction models from 7B to 32B parameters, five off-the-shelf rankers and three budgets; we report paired bootstrap tests. Our contributions are:"),
# contributions
(r"15--30\%", r"15--29\%", 2),
(r"and it runs on one CPU core in 0.4\,s per instance, about 40$\times$ faster than LongLLMLingua",
 r"and it adds 0.4\,s of single-core CPU time per instance; with its BGE-small ranker it builds a context about 40$\times$ faster than LongLLMLingua"),
(r"With the packer frozen on a development split, \spk{} outperforms chunk packing with the same ranker in all 48",
 r"\spk{} outperforms chunk packing with the same ranker in all 48"),
# related work
(r"spends on duplicated text within a single long document,", r"spends on duplicated text within a single long context,"),
# Table 2 caption
(r"each \spk{} row pairs the same packer, fixed on the development split before testing, with the ranker of the corresponding chunk-packing row.",
 r"each \spk{} row pairs the same packer with the ranker of the corresponding chunk-packing row, so the two rows differ only in packing."),
# Section 3
(r"We measure three kinds of waste in the contexts produced by standard packers on the LongBench test set (Section~\ref{sec:setup}), before any model reads them (Table~\ref{tab:diag}).",
 r"We measure three kinds of waste in the contexts produced by two standard packers on the LongBench test set (Section~\ref{sec:setup}), before any model reads them (Table~\ref{tab:diag}): dense chunk packing (BGE chunks), which admits the top-ranked 64-token spans in rank order, each padded by $\pm$32 tokens, and a structured pair packer. We call each contiguous passage of a packed context a \emph{piece}."),
(r"Padding each span by $\pm$32 tokens then makes neighbouring windows overlap almost completely. ",
 r"Padding each span by $\pm$32 tokens then makes neighbouring windows overlap almost completely. LlamaIndex's sentence-window retriever pads each retrieved sentence with its neighbouring sentences in the same way (Section~\ref{sec:external}). "),
(r"the remaining 94\% stop mid-sentence, often inside the phrase that answers the question.",
 r"the remaining 94\% stop mid-sentence, because a fixed window ends wherever its token count runs out."),
(r"\paragraph{Unused budget.} Greedy admission that stops or skips on long units leaves part of the budget unfilled: on average 39 of 1,024 tokens for chunk packing and 104 for pair packing.",
 r"\paragraph{Unused budget.} Admitting whole fixed-size chunks leaves a remainder that no further chunk fits: on average 39 of 1,024 tokens stay unused with chunk packing, and 104 with pair packing, which stops at the first pair that does not fit."),
(r"\paragraph{Consequence.} The three effects combine into lower answer coverage: at every budget, the gold answer is less often present in the packed context than it could be. The packer we describe next removes all three:",
 r"\paragraph{Consequence.} Each of the three effects lowers answer coverage, the share of instances whose gold answer appears in the packed context (Appendix~\ref{app:mechanism}). The packer we describe next reduces all three:"),
# Method
(r"Instead of a fixed window, \spk{} stops the padding at the nearest sentence terminator (\texttt{.}, \texttt{?}, \texttt{!}) within that radius, so padded ranges are never longer than the fixed window and usually end on a sentence boundary.",
 r"Instead of always using the full radius, \spk{} extends each side only up to the first sentence terminator (\texttt{.}, \texttt{?}, \texttt{!}) it reaches within that radius, and uses the full radius only when there is none; padded ranges are therefore never longer than the fixed window and usually end on a sentence boundary."),
(r"All packer choices---sentence rather than fixed repair, $r$, the list length, merging, backfilling and emission order---were made on a development split of 584 instances: the HotpotQA and 2WikiMultihopQA portions of LongBench-E \citep{bai2023longbench} after removing every question that also appears in the LongBench test set. The development experiments used a 4-bit Qwen2.5-7B model on a separate GPU. The packer was then frozen and the test set was run once with every ranker, model and budget reported here; no test result was used to change the packer.",
 r"All packer choices---sentence-aligned rather than fixed padding, $r$, the list length, merging, backfilling and emission order---were made on a development split of 584 instances: the HotpotQA and 2WikiMultihopQA portions of LongBench-E \citep{bai2023longbench} after removing every question that also appears in the LongBench test set, read by a 4-bit Qwen2.5-7B model. The packer was then frozen and applied unchanged to every test setting: designed on two multi-hop tasks with one model, it is evaluated on six tasks, four models from 7B to 32B parameters and five rankers."),
# Setup
(r"\emph{BGE chunks}, the standard dense recipe, admits the spans most similar to the question, each padded by $\pm$32 tokens, in similarity order while they fit;",
 r"\emph{chunk packing}, the standard recipe, admits the top-ranked spans in rank order, each padded by $\pm$32 tokens, skipping any that no longer fits; with BGE-small (``BGE chunks'') it is our main baseline, and Table~\ref{tab:main} runs it with every ranker;"),
# 6.1
(r"(Appendix~\ref{app:rankers}); it adds to the gain from a better ranker: at 1,024 tokens, better packing with BGE-small (+2.83) is worth more than replacing BGE-small with BGE-large (+0.45) and about as much as switching to the reranker (+2.67).",
 r"(Appendix~\ref{app:rankers}). Packing and ranking are separate levers of similar size: at 1,024 tokens, better packing with BGE-small (+2.83) is worth more than replacing BGE-small with BGE-large (+0.45) and about as much as switching to the reranker (+2.67), and the two combine, since \spk{} also improves on chunk packing with the reranker."),
(r"in all twelve model--budget settings (+2.30 to +3.63 F1 pooled),", r"in all twelve model--budget settings (by 2.30 to 3.63 F1 pooled over models),"),
# 6.2
(r"and \spk{} with the reranker leads CPC, the strongest, by 0.91 F1 pooled, although CPC scores every sentence with a fine-tuned 7B encoder and \spk{} needs no training.",
 r"and \spk{} with the reranker leads CPC, the strongest, by 0.91 F1 pooled. Without any compression-specific training, correcting the cost model thus lets off-the-shelf rankers outperform compressors trained for the task, even with a ranker smaller than Provence's pruner (BGE-large, 335M vs.\ 435M parameters)."),
# 6.3
(r"skipping chunks that overlap an already selected one, which removes duplicates without joining pieces,",
 r"skipping chunks that overlap an already selected one, which avoids duplicates but discards the new text of every overlapping chunk,"),
# 6.4
(r"on book-length InfiniteBench novels, where chunk packing duplicates only 8--11\% of its context, it leads dense chunk packing in every setting (+0.83 to +1.55 F1) and with 1,024 tokens matches or exceeds the 30K-token full context (Appendix~\ref{sec:infbench}); and its gain over chunk packing does not shrink from 7B to 32B parameters (Appendix~\ref{sec:scale}).",
 r"on book-length InfiniteBench novels it leads dense chunk packing in every setting (+0.83 to +1.55 F1), even though chunk packing duplicates only 8--11\% of its context there, and with 1,024 tokens matches or exceeds the 30K-token full context (Appendix~\ref{sec:infbench}); and its gain over chunk packing holds from 7B to 32B parameters and is largest on Qwen2.5-32B at 1,024 and 2,048 tokens (Appendix~\ref{sec:scale})."),
# Discussion
(r"so their padding overlaps and a quarter of the budget is spent twice.",
 r"so their padding overlaps, and almost a quarter of a 1,024-token budget goes to text that is already in the context."),
# Limitations
(r"We study question answering over long single documents, where relevant passages cluster and their padded windows overlap; retrieval over collections of many short documents may produce less duplication. The development split covers two multi-hop tasks; the packer was frozen on it before testing, and the rankers are used off the shelf.",
 r"Our contexts are long documents or concatenated passages in which relevant text clusters; corpora of many short, unrelated documents may give merging less to merge. The packer was designed on two multi-hop tasks and applied unchanged to the others; we did not tune it per task or per model."),
# Appendix A
(r"\State $R\gets$ sentence-repaired ranges of $\mathcal S\cup\{s\}$", r"\State $R\gets$ sentence-aligned padded ranges of $\mathcal S\cup\{s\}$"),
(r"merge overlapping ranges of $R$; render in document order after the prefix", r"merge overlapping ranges of $R$; render them in document order"),
(r"Hybrid ranker & $z(\text{lexical})+z(\text{dense})$ \\",
 r"Hybrid ranker & $z(\text{lexical})+z(\text{dense})$ \\" "\n" r"Reranker & \texttt{bge-reranker-v2-m3} on the top 100 BGE-small spans \\"),
(r"Repair radius & 32 regex tokens per side, within page \\", r"Padding radius & 32 regex tokens per side, within page \\"),
(r"\caption{Implementation constants (all frozen before testing).}", r"\caption{Implementation constants, identical for every ranker, model and budget.}"),
# Appendix B
(r"admitted in similarity order while they fit and emitted in that order;", r"admitted in similarity order, skipping any that does not fit, and emitted in that order;"),
(r"repairs each span with a fixed $\pm$32 window,", r"pads each span with a fixed $\pm$32 window,"),
# Appendix C
(r"mean of QA F1 and MC accuracy. No setting was tuned on this benchmark.}", r"mean of QA F1 and MC accuracy. \spk{} uses the settings fixed on LongBench.}"),
(r"\caption{The gain of \spk{} (hybrid ranker) over BGE chunk packing does not shrink as the reader grows from 7B to 32B parameters. Bottom row:",
 r"\caption{Gain of \spk{} (hybrid ranker) over BGE chunk packing from 7B to 32B parameters; at 1,024 and 2,048 tokens it is largest on Qwen2.5-32B. Bottom row:"),
(r"The gain of \spk{} over BGE chunk packing does not shrink as the reader grows from 7B to 32B parameters. At 2,048 tokens,",
 r"\spk{} improves on BGE chunk packing at every scale, and at 1,024 and 2,048 tokens its gain is largest on the 32B model. At 2,048 tokens,"),
# Appendix G
(r"fills the budget almost exactly; removing merging brings duplication back to 22.1\%", r"fills the budget almost exactly; with the hybrid ranker, removing merging brings duplication back to 22.1\%"),
]

ZH = [
(r"\spk{} 在开发集上定型后，我们在 LongBench 测试集上只运行一次，覆盖 7B 到 32B 的四个大模型、五种现成排序器和 512--2,048 token 的预算。",
 r"\spk{} 在开发集上设计完成后，不做任何修改，直接用于 LongBench 测试集上 7B 到 32B 的四个大模型、五种现成排序器和 512--2,048 token 的预算。"),
(r"此外，94\% 的打包片段在句子中间结束，贪心纳入策略还会留下一部分预算没有用上。在严格的预算下，每一个重复或残缺的 token，都是一个没有用在证据上的 token。",
 r"此外，94\% 的打包片段在句子中间结束，按整块纳入固定大小的切块还会留下一部分预算没有用上。在严格的预算下，每一个重复或闲置的 token，都是一个没有用在证据上的 token。"),
(r"对强排序器和弱排序器同样有效（第~\ref{sec:external} 节）。", r"对强排序器和弱排序器同样有效（第~\ref{sec:agnostic} 节）。"),
(r"我们在一个尽量不留疑点的协议下评测 \spk{}。打包器的所有设计选择都在一个由 LongBench-E 构建、并去掉了全部 LongBench 测试问题的开发集上确定；之后对每种排序器只在 LongBench 测试集上运行一次。所有方法共享同样的候选片段、提示模板、模型、贪心解码、评分脚本，以及用下游分词器计量的预算。我们测试 7B 到 32B 的四个指令模型、五种现成的排序器和三档预算，并报告配对 bootstrap 检验。本文的主要贡献如下：",
 r"由于 \spk{} 只改变打包这一步，我们的评测固定其余一切：所有方法共享同样的提示模板、模型、贪心解码、评分脚本，以及用下游分词器计量的预算，所有基于片段的方法还共享同样的候选片段，因此同一排序器下两种打包器之间的差别，就是它们构建上下文方式的差别。打包器在一个由 LongBench-E 构建、不含任何 LongBench 测试问题的开发集上设计完成，之后不做任何修改，直接用于 7B 到 32B 的四个指令模型、五种现成的排序器和三档预算；我们报告配对 bootstrap 检验。本文的主要贡献如下："),
(r"15--30\%", r"15--29\%", 2),
(r"它在单个 CPU 核上每个样本只需 0.4 秒，比 LongLLMLingua 快约 40 倍",
 r"它每个样本只增加 0.4 秒单核 CPU 时间，连同 BGE-small 排序器，构建上下文的速度约为 LongLLMLingua 的 40 倍"),
(r"在开发集上冻结打包器后，\spk{} 在全部 48 个", r"\spk{} 在全部 48 个"),
(r"在单篇长文档内部花在重复文字上的预算比例", r"在单个长上下文内部花在重复文字上的预算比例"),
(r"每个 \spk{} 行都是同一个打包器（测试前在开发集上固定）与对应切块打包行的排序器的组合。",
 r"每个 \spk{} 行都是同一个打包器与对应切块打包行的排序器的组合，两行只在打包上不同。"),
(r"在任何模型读取之前，我们先测量标准打包器在 LongBench 测试集（第~\ref{sec:setup} 节）上生成的上下文中的三种浪费（表~\ref{tab:diag}）。",
 r"在任何模型读取之前，我们先测量两种标准打包器在 LongBench 测试集（第~\ref{sec:setup} 节）上生成的上下文中的三种浪费（表~\ref{tab:diag}）：稠密切块打包（BGE 切块）按排名顺序纳入排名最高的 64 token 片段，每个两侧各补 32 个 token；另一种是结构化的配对打包器。我们把打包上下文中每一段连续的文字称为一个\emph{打包片段}。"),
(r"再给每个片段两侧各补 32 个 token，相邻窗口就几乎完全重叠。",
 r"再给每个片段两侧各补 32 个 token，相邻窗口就几乎完全重叠。LlamaIndex 的句子窗口检索器也以同样的方式给每个检索到的句子补上前后相邻的句子（第~\ref{sec:external} 节）。"),
(r"其余 94\% 停在句子中间，常常正好停在回答问题的那个短语里。", r"其余 94\% 停在句子中间，因为固定窗口只按 token 数截止，不管句子在哪里结束。"),
(r"\paragraph{未用完的预算。}遇到长单元就停止或跳过的贪心纳入策略会留下部分预算没有填满：切块打包平均 1,024 个 token 中剩下 39 个，配对打包剩下 104 个。",
 r"\paragraph{未用完的预算。}按整块纳入固定大小的切块，最后总会剩下一段放不下任何切块的预算：切块打包平均 1,024 个 token 中剩下 39 个；配对打包遇到第一个放不下的片段对就停止，剩下 104 个。"),
(r"\paragraph{后果。}这三种效应叠加起来，降低了答案覆盖率：在每档预算下，标准答案出现在打包上下文中的频率都低于本可以达到的水平。下文介绍的打包器消除了这三种浪费：",
 r"\paragraph{后果。}这三种效应都会降低答案覆盖率，即标准答案出现在打包上下文中的样本比例（附录~\ref{app:mechanism}）。下文介绍的打包器减少了这三种浪费："),
(r"不同于固定窗口，\spk{} 在这个半径内遇到最近的句末标点（\texttt{.}、\texttt{?}、\texttt{!}）就停止补全，所以补全后的区间不会比固定窗口长，且通常在句子边界结束。",
 r"\spk{} 不总是补满整个半径：每一侧向外补全时，遇到半径内的第一个句末标点（\texttt{.}、\texttt{?}、\texttt{!}）就停止，半径内没有句末标点时才补满；因此补全后的区间不会比固定窗口长，且通常在句子边界结束。"),
(r"打包器的所有选择——句子补全还是固定窗口补全、$r$、列表长度、合并、回填和输出顺序——都在一个 584 个样本的开发集上确定：即 LongBench-E \citep{bai2023longbench} 中的 HotpotQA 和 2WikiMultihopQA 部分，并去掉了所有在 LongBench 测试集中出现的问题。开发实验使用 4-bit 的 Qwen2.5-7B 模型，在另一块 GPU 上进行。随后打包器被冻结，测试集以文中报告的每种排序器、每个模型和每个预算只运行一次；没有任何测试结果被用于修改打包器。",
 r"打包器的所有选择——句子对齐补全还是固定窗口补全、$r$、列表长度、合并、回填和输出顺序——都在一个 584 个样本的开发集上确定：即 LongBench-E \citep{bai2023longbench} 中的 HotpotQA 和 2WikiMultihopQA 部分，去掉了所有在 LongBench 测试集中出现的问题，阅读模型为 4-bit 的 Qwen2.5-7B。随后打包器被冻结，原样用于所有测试设置：它在两个多跳任务和一个模型上设计，在六个任务、7B 到 32B 的四个模型和五种排序器上评测。"),
(r"\emph{BGE 切块}是标准的稠密做法：按相似度顺序纳入与问题最相似的片段，每个两侧各补 32 个 token，直到放不下为止；",
 r"\emph{切块打包}是标准做法：按排名顺序纳入排名最高的片段，每个两侧各补 32 个 token，跳过放不下的片段；使用 BGE-small 时（“BGE 切块”）它是我们的主要基线，表~\ref{tab:main} 对每种排序器都运行了它；"),
(r"（附录~\ref{app:rankers}）。它还能与更好的排序器叠加：在 1,024 token 下，使用 BGE-small 时更好的打包带来的提升（+2.83）大于把 BGE-small 换成 BGE-large（+0.45），与换成重排序器（+2.67）相当。",
 r"（附录~\ref{app:rankers}）。打包和排序是两个独立、作用相当的杠杆：在 1,024 token 下，使用 BGE-small 时更好的打包带来的提升（+2.83）大于把 BGE-small 换成 BGE-large（+0.45），与换成重排序器（+2.67）相当；两者还可以叠加，配合重排序器时 \spk{} 同样优于切块打包。"),
(r"（合并后高 2.30--3.63 F1）", r"（各模型合并后高 2.30--3.63 F1）"),
(r"配合重排序器的 \spk{} 合并后比最强的 CPC 高 0.91 F1，而 CPC 要用微调过的 7B 编码器为每个句子打分，\spk{} 则无需训练。",
 r"配合重排序器的 \spk{} 合并后比最强的 CPC 高 0.91 F1。也就是说，无需任何针对压缩的训练，只要修正成本模型，现成的排序器就能超过专门为此训练的压缩器，即使排序器比 Provence 的剪枝模型还小（BGE-large，3.35 亿对 4.35 亿参数）。"),
(r"一种跳过与已选片段重叠的切块，去掉重复但不拼接片段；", r"一种跳过与已选片段重叠的切块，避免了重复，但也丢掉了重叠切块中新增的文字；"),
(r"在整本书长度的 InfiniteBench 小说上，切块打包只有 8--11\% 的上下文是重复的，它在每个设置上都高于稠密切块打包（+0.83 到 +1.55 F1），并且只用 1,024 token 就达到或超过了读取 3 万 token 的完整上下文（附录~\ref{sec:infbench}）；从 7B 到 32B 参数，它相对切块打包的提升没有缩小（附录~\ref{sec:scale}）。",
 r"在整本书长度的 InfiniteBench 小说上，即使切块打包只有 8--11\% 的上下文是重复的，它也在每个设置上都高于稠密切块打包（+0.83 到 +1.55 F1），并且只用 1,024 token 就达到或超过了读取 3 万 token 的完整上下文（附录~\ref{sec:infbench}）；从 7B 到 32B 参数，它相对切块打包的提升都成立，在 1,024 和 2,048 token 下以 Qwen2.5-32B 上最大（附录~\ref{sec:scale}）。"),
(r"所以补全互相重叠，四分之一的预算被花了两次。", r"所以补全互相重叠，1,024 token 预算中近四分之一花在了上下文里已有的文字上。"),
(r"我们研究单篇长文档上的问答，相关段落在其中聚集，补全后的窗口互相重叠；在由许多短文档组成的检索库中，重复可能更少。开发集只包含两个多跳任务；打包器在测试前已在开发集上冻结，排序器均为现成模型。",
 r"我们的上下文是长文档或拼接起来的段落，相关文字在其中聚集；在由许多互不相关的短文档组成的语料中，可供合并的内容可能更少。打包器在两个多跳任务上设计，并原样用于其他任务；我们没有按任务或按模型调整它。"),
(r"中各片段经句子补全后的区间", r"中各片段经句子对齐补全后的区间"),
(r"合并 $R$ 中重叠的区间；在前缀之后按原文顺序渲染", r"合并 $R$ 中重叠的区间，并按原文顺序渲染"),
(r"混合排序器 & $z(\text{词法})+z(\text{稠密})$ \\",
 r"混合排序器 & $z(\text{词法})+z(\text{稠密})$ \\" "\n" r"重排序器 & \texttt{bge-reranker-v2-m3}，对 BGE-small 排名前 100 的片段重新打分 \\"),
(r"\caption{实现常数（全部在测试前冻结）。}", r"\caption{实现常数，对每种排序器、模型和预算都相同。}"),
(r"按相似度顺序在放得下时纳入，并按该顺序输出；", r"按相似度顺序纳入、跳过放不下的片段，并按该顺序输出；"),
(r"取问答 F1 与选择题准确率的平均。该基准上没有调过任何设置。}", r"取问答 F1 与选择题准确率的平均。\spk{} 沿用在 LongBench 上确定的设置。}"),
(r"\caption{\spk{}（混合排序器）相对 BGE 切块打包的提升，没有随阅读模型从 7B 增大到 32B 而缩小。",
 r"\caption{从 7B 到 32B 参数，\spk{}（混合排序器）相对 BGE 切块打包的提升；在 1,024 和 2,048 token 下，Qwen2.5-32B 上的提升最大。"),
(r"从 7B 到 32B，\spk{} 相对 BGE 切块打包的提升没有随模型变大而缩小。", r"\spk{} 在每个规模上都优于 BGE 切块打包，在 1,024 和 2,048 token 下，32B 模型上的提升最大。"),
(r"并且几乎恰好填满预算；去掉合并后，重复率回到 22.1\%", r"并且几乎恰好填满预算；在混合排序器下，去掉合并后，重复率回到 22.1\%"),
]

ok = True
for fname, edits in (("main.tex", EN), ("main_zh.tex", ZH)):
    path = P + "\\" + fname
    t = open(path, encoding="utf-8").read()
    for e in edits:
        old, new = e[0], e[1]
        n = e[2] if len(e) > 2 else 1
        c = t.count(old)
        if c != n:
            print("MISMATCH", fname, c, "expected", n, "::", old[:90]); ok = False
            continue
        t = t.replace(old, new)
    if "--apply" in sys.argv and ok:
        shutil.copy(path, path + ".bak_r77")
        open(path, "w", encoding="utf-8").write(t)
        print(fname, "written")
print("all matched" if ok else "fix mismatches first")
