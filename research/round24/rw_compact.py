"""Rewrite Related Work compactly (all new citations and control ties kept) so the Conclusion stays on page 8."""
import shutil, sys
P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"

EN_START, EN_END = "\\section{Related Work}\n", "% =====================================================================\n\\section{Where Does the Budget Go?}"
ZH_START, ZH_END = "\\section{相关工作}\n", "% =====================================================================\n\\section{预算花在了哪里？}"

EN_RW = r"""
\paragraph{Prompt and context compression.}
Selective Context removes lexical units with low self-information \citep{li2023selectivecontext}. LLMLingua and LongLLMLingua estimate token importance with a small LM, the latter with question-aware coarse-to-fine compression \citep{jiang2023llmlingua,jiang2024longllmlingua}; LLMLingua-2 distils keep/drop labels into a bidirectional encoder \citep{pan2024llmlingua2}. Trained compressors score or classify sentences, as in CPC, EXIT, Provence, XProvence, EnComp and LEAN \citep{liskavets2025cpc,hwang2025exit,chirkova2025provence,mohamed2026xprovence,do2026encomp,lee2026lean}, or extract and rewrite them, as in RECOMP and CompAct \citep{xu2023recomp,yoon2024compact}; we compare with four of them (Section~\ref{sec:external}). Soft compressors map passages to vectors for a trained or adapted reader \citep{cheng2024xrag,louis2025pisco,louis2025oscar}. \spk{} is training-free, outputs verbatim text that any reader can use and users can check, and can take its ranking from any learned scorer.

\paragraph{Retrieval-style context construction.}
Retrieval-augmented generation ranks passages with sparse \citep{robertson2009probabilistic} or dense \citep{karpukhin2020dense,xiao2023cpack} retrievers and concatenates the top results \citep{lewis2020retrieval,izacard2021leveraging}. Multi-hop retrieval \citep{xiong2021answering,trivedi2023interleaving} and better retrievers or enriched indices \citep{mangla2026upgrade} refine \emph{which} units are selected, and chunking work decides what the units are \citep{chen2024densex,duarte2024lumberchunker,sarthi2024raptor,zhao2026qeschunker,bennani2026chunking}. We study how the selected units are turned into a context under an exact budget; this step alone moves F1 by 2--4 points, about as much as switching to a cross-encoder reranker (Section~\ref{sec:agnostic}).
Redundancy-aware selectors penalise chunks similar to those already chosen \citep{carbonell1998mmr,peng2025adagres,khurshid2026bubble}, overlapping chunks have been observed to waste prompt budget in deployment \citep{sundar2026overlap}, and byte-identical chunks have been deduplicated in RAG corpora \citep{bytedup2026}. The duplication we measure is exact, so merging removes it without discarding new text; MMR re-ranking and skipping overlapping chunks stay below \spk{} on every model (Table~\ref{tab:components}). Other systems expand retrieved chunks with their neighbours or parents, some merging the result \citep{lim2025macrag,nainwani2025search,rastogi2026qasc,langlois2026scar}; LlamaIndex's sentence-window retriever, reported to retrieve precisely but answer less well \citep{eibich2024aragog}, and its auto-merging retriever stay below \spk{} with the same ranker at every budget on every model (Table~\ref{tab:main}). OP-RAG keeps chunks in document order \citep{yu2024oprag}; emitted in rank order, \spk{} still beats chunk packing on every model, by 1.11--2.91 F1 (Table~\ref{tab:components}). \citet{bala2026recall} shows that whether the gold answer survives packing explains accuracy beyond retrieval recall, and selects snippets under 96--224-token budgets. These works build merging or selection into a retrieval architecture; we hold the ranking fixed, isolate packing under an exact budget and show that removing duplication is what raises accuracy. To our knowledge, the share of the budget that standard packing spends on duplicated text within a single long context, and its effect on accuracy, have not been quantified before.

\paragraph{Long-context evaluation and KV-cache compression.}
LongBench \citep{bai2023longbench} and later benchmarks \citep{hsieh2024ruler,yen2025helmet,bai2025longbenchv2} evaluate long-context models, which under-use evidence in the middle of long inputs \citep{liu2024lost}. Whether retrieval or the full context works better depends on the model and the amount of retrieved text \citep{li2024selfroute,jin2025longcontext,yu2024oprag}; with \spk{} and a reranker, one sixth of the tokens beats the full context on all four models. KV-cache methods evict, merge or quantise cached states during generation \citep{xiao2023streamingllm,zhang2023h2o,li2024snapkv,liu2024kivi}; \spk{} instead shortens the input before prefill.

"""

ZH_RW = r"""
\paragraph{提示与上下文压缩。}
Selective Context 删除自信息量低的词汇单元 \citep{li2023selectivecontext}。LLMLingua 和 LongLLMLingua 用一个小型语言模型估计 token 的重要性，后者还采用了感知问题的由粗到细压缩 \citep{jiang2023llmlingua,jiang2024longllmlingua}；LLMLingua-2 把保留/删除标签蒸馏到一个双向编码器中 \citep{pan2024llmlingua2}。训练过的压缩器或者给句子打分、分类，如 CPC、EXIT、Provence、XProvence、EnComp 和 LEAN \citep{liskavets2025cpc,hwang2025exit,chirkova2025provence,mohamed2026xprovence,do2026encomp,lee2026lean}，或者抽取、改写句子，如 RECOMP 和 CompAct \citep{xu2023recomp,yoon2024compact}；我们与其中四种进行了比较（第~\ref{sec:external} 节）。软压缩方法把段落映射为向量，由经过训练或适配的阅读模型读取 \citep{cheng2024xrag,louis2025pisco,louis2025oscar}。\spk{} 无需训练，输出逐字原文，任何阅读模型都能直接使用，用户也能核对，并且可以采用任何学习型打分器给出的排序。

\paragraph{检索式上下文构建。}
检索增强生成用稀疏 \citep{robertson2009probabilistic} 或稠密 \citep{karpukhin2020dense,xiao2023cpack} 检索器对段落排序，并拼接排名靠前的结果 \citep{lewis2020retrieval,izacard2021leveraging}。多跳检索 \citep{xiong2021answering,trivedi2023interleaving} 以及更好的检索器或增强后的索引 \citep{mangla2026upgrade} 改进的是\emph{选哪些}单元，切块研究决定的则是单元本身 \citep{chen2024densex,duarte2024lumberchunker,sarthi2024raptor,zhao2026qeschunker,bennani2026chunking}。我们研究的是在精确预算下如何把选中的单元变成上下文；仅这一步就能让 F1 变化 2--4 分，与换用交叉编码器重排序器的收益相当（第~\ref{sec:agnostic} 节）。
考虑冗余的选择方法会惩罚与已选内容相似的切块 \citep{carbonell1998mmr,peng2025adagres,khurshid2026bubble}；已有部署经验指出重叠切块会浪费提示预算 \citep{sundar2026overlap}，也有工作对 RAG 语料中逐字节相同的切块做了去重 \citep{bytedup2026}。我们测量的重复是逐字的，因此合并能去掉它而不丢弃任何新文字；MMR 重排序和跳过重叠切块都在每个模型上低于 \spk{}（表~\ref{tab:components}）。另一些系统用相邻切块或父切块扩展检索结果，其中一些会合并扩展后的文本 \citep{lim2025macrag,nainwani2025search,rastogi2026qasc,langlois2026scar}；在相同排序器下，LlamaIndex 的句子窗口检索器（有报告指出它检索精确但答案质量较低 \citep{eibich2024aragog}）和自动合并检索器在每个预算、每个模型上都低于 \spk{}（表~\ref{tab:main}）。OP-RAG 按原文顺序排列切块 \citep{yu2024oprag}；按排名顺序输出时，\spk{} 仍在每个模型上比切块打包高 1.11--2.91 F1（表~\ref{tab:components}）。\citet{bala2026recall} 指出，标准答案能否保留到打包后的上下文中，在检索召回之外还能解释准确率，并在 96--224 token 的预算下挑选短片段。这些工作把合并或选择内置在检索架构里；我们则固定排序，在精确预算下单独考察打包这一步，并证明正是去掉重复带来了准确率的提升。据我们所知，标准打包在单个长上下文内部花在重复文字上的预算比例，以及它对准确率的影响，此前尚未被量化。

\paragraph{长上下文评测与 KV 缓存压缩。}
LongBench \citep{bai2023longbench} 及后续基准 \citep{hsieh2024ruler,yen2025helmet,bai2025longbenchv2} 评测长上下文模型，而模型对位于长输入中间的证据利用不足 \citep{liu2024lost}。检索与读取完整上下文孰优孰劣，取决于模型以及检索文本的多少 \citep{li2024selfroute,jin2025longcontext,yu2024oprag}；借助 \spk{} 和重排序器，六分之一的 token 就能在四个模型上都超过完整上下文。KV 缓存方法在生成过程中淘汰、合并或量化缓存的状态 \citep{xiao2023streamingllm,zhang2023h2o,li2024snapkv,liu2024kivi}；\spk{} 则是在预填充之前缩短输入。

"""

texts, ok = {}, True
for fname, a, z, body in (("main.tex", EN_START, EN_END, EN_RW), ("main_zh.tex", ZH_START, ZH_END, ZH_RW)):
    t = open(P + "\\" + fname, encoding="utf-8").read()
    if t.count(a) != 1 or t.count(z) != 1:
        print("MARKER MISMATCH", fname, t.count(a), t.count(z)); ok = False; continue
    i, j = t.index(a) + len(a), t.index(z)
    texts[fname] = t[:i] + body + t[j:]
if ok and "--apply" in sys.argv:
    for fname, t in texts.items():
        shutil.copy(P + "\\" + fname, P + "\\" + fname + ".bak_r80")
        open(P + "\\" + fname, "w", encoding="utf-8").write(t)
        print(fname, "written")
print("all matched" if ok else "fix mismatches first")
