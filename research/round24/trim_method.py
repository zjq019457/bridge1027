"""Trim Section 4 (coverage framing, rankers, admission) and drop the re-chunking sentence in Section 3."""
import shutil
P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"

EN = [
 # Section 3: drop the last sentence of the duplication paragraph
 (r" The duplication comes from overlapping units and neighbour expansion, which are common in retrieval pipelines (e.g., sentence-window and parent-document retrieval); \spk{} removes it at packing time, without re-chunking the corpus.", ""),
 # coverage framing
 (r"Each candidate span $s$ covers an interval $I(s)$ of the document. A packer chooses a set $S$ of spans from the priority list and renders the text they cover. Its value is the evidence it covers, which the ranker estimates; its cost is what the context slot is charged. Standard packing renders each selected chunk separately and is charged $\sum_{s\in S}|I(s)|_\tau$, so text in overlapping intervals is paid for, and shown, once per chunk. \spk{} renders the union and is charged $|\bigcup_{s\in S} I(s)|_\tau$: a span that is already covered costs nothing and adds nothing, and a partially covered span costs only its new part. Choosing $S$ to maximise the covered evidence subject to $|\bigcup_{s\in S} I(s)|_\tau\le B$ is an instance of budgeted maximum coverage \citep{khuller1999budgeted}. In this view the ranker supplies the value model and the packer the cost model. Standard packing charges overlaps twice; \spk{} corrects the cost model and leaves the ranking unchanged, which is why its gain adds to that of a better ranker (Section~\ref{sec:agnostic}). The share of the budget lost to the per-chunk cost is $1-|\bigcup_{s}I(s)|/\sum_{s}|I(s)|$, the duplication rate measured in Section~\ref{sec:diag}.",
  r"Each candidate span $s$ covers an interval $I(s)$ of the document. Standard packing renders each selected chunk separately and is charged $\sum_{s\in S}|I(s)|_\tau$, so text in overlapping intervals is paid for once per chunk; \spk{} renders the union and is charged $|\bigcup_{s\in S} I(s)|_\tau$. Choosing $S$ to maximise the covered evidence subject to $|\bigcup_{s\in S} I(s)|_\tau\le B$ is an instance of budgeted maximum coverage \citep{khuller1999budgeted}, in which the ranker supplies the value model and the packer the cost model. \spk{} corrects the cost model and leaves the ranking unchanged, which is why its gain adds to that of a better ranker (Section~\ref{sec:agnostic}); the share of the budget lost to the per-chunk cost is the duplication rate of Section~\ref{sec:diag}."),
 # rankers
 (r"\spk{} accepts any function that scores spans against $q$. We use five off-the-shelf rankers, none of which sees gold answers. The \emph{lexical} ranker fuses $z$-normalised BM25 ($k_1{=}1.2$, $b{=}0.75$) and TF-IDF scores computed over the spans of the instance. The \emph{dense} rankers are the cosine similarity between the question (with BGE's query instruction) and the span under \texttt{bge-small-en-v1.5} or \texttt{bge-large-en-v1.5} \citep{xiao2023cpack}. The \emph{hybrid} ranker adds the $z$-normalised lexical and BGE-small scores. The \emph{reranker} rescores the top 100 BGE-small spans with the cross-encoder \texttt{bge-reranker-v2-m3}. The top 60 spans form the priority list $P$, ordered by score with ties broken by position. The packer is the same for every ranker, and we report \spk{} with each of them.",
  r"\spk{} accepts any function that scores spans against $q$. We use five off-the-shelf rankers: a \emph{lexical} ranker (BM25 and TF-IDF), two \emph{dense} rankers (\texttt{bge-small-en-v1.5} and \texttt{bge-large-en-v1.5}; \citealp{xiao2023cpack}), a \emph{hybrid} of the lexical and BGE-small scores, and a \emph{reranker} that rescores the top 100 BGE-small spans with the cross-encoder \texttt{bge-reranker-v2-m3} (details in Appendix~\ref{app:impl}). The top 60 spans form the priority list $P$, and the packer is the same for every ranker."),
 # admission
 (r"\paragraph{Admission.} As in standard chunk packing, spans are considered in priority order, a span is admitted if the rendered context still fits the budget, and a span that does not fit is skipped. The only difference is that the rendered context is the merged one: \spk{} renders the current selection plus the span (padded, merged and joined after the prefix ``Question: $q$ / Selected evidence:'') and counts its tokens under $\tau$, so a span that merging makes nearly free is charged only for what it adds, and short spans further down the list can use the remaining budget. If re-joining changes the token count, the context is clipped to $B$, so $|\hat C|_\tau\le B$ always holds. Algorithm~\ref{alg:sp} (Appendix~\ref{app:impl}) gives the procedure.",
  r"\paragraph{Admission.} As in standard chunk packing, spans are considered in priority order and admitted while the rendered context fits the budget; a span that does not fit is skipped. The only difference is that \spk{} counts the tokens of the merged context under $\tau$, so a span adjacent to selected evidence is charged only for what it adds, and short spans further down the list can use the remaining budget. Algorithm~\ref{alg:sp} (Appendix~\ref{app:impl}) gives the procedure."),
 # appendix constants: keep the tie-breaking detail
 (r"Priority list & top 60 spans \\", r"Priority list & top 60 spans, ties broken by position \\"),
]

ZH = [
 (r"这种重复来自相互重叠的单元和邻近扩展，而它们在检索流水线中很常见（例如句子窗口检索和父文档检索）；\spk{} 在打包时就把它去掉，无需重新切分语料。", ""),
 (r"每个候选片段 $s$ 覆盖文档中的一个区间 $I(s)$。打包器从优先列表中选出片段集合 $S$，并输出它们覆盖的文本。它的价值是覆盖到的证据，由排序器估计；它的代价是上下文槽位被计入的 token 数。标准打包把每个选中的块分别输出，计入 $\sum_{s\in S}|I(s)|_\tau$，因此重叠区间里的文字每出现在一个块中就被付费、被展示一次。\spk{} 输出区间的并集，计入 $|\bigcup_{s\in S} I(s)|_\tau$：已被覆盖的片段不花预算也不增加内容，部分被覆盖的片段只为新增部分付费。在 $|\bigcup_{s\in S} I(s)|_\tau\le B$ 的约束下选择 $S$ 使覆盖的证据最多，是有预算的最大覆盖问题 \citep{khuller1999budgeted} 的一个实例。从这个角度看，排序器提供价值模型，打包器提供代价模型。标准打包对重叠部分重复计费；\spk{} 修正了代价模型而不改变排序，因此它的提升可以叠加在更好的排序器之上（第~\ref{sec:agnostic} 节）。按块计费所浪费的预算比例为 $1-|\bigcup_{s}I(s)|/\sum_{s}|I(s)|$，即第~\ref{sec:diag} 节测得的重复率。",
  r"每个候选片段 $s$ 覆盖文档中的一个区间 $I(s)$。标准打包把每个选中的块分别输出，计入 $\sum_{s\in S}|I(s)|_\tau$，因此重叠区间里的文字在每个块中都被付费一次；\spk{} 输出区间的并集，计入 $|\bigcup_{s\in S} I(s)|_\tau$。在 $|\bigcup_{s\in S} I(s)|_\tau\le B$ 的约束下选择 $S$ 使覆盖的证据最多，是有预算的最大覆盖问题 \citep{khuller1999budgeted} 的一个实例：排序器提供价值模型，打包器提供代价模型。\spk{} 修正了代价模型而不改变排序，因此它的提升可以叠加在更好的排序器之上（第~\ref{sec:agnostic} 节）；按块计费所浪费的预算比例就是第~\ref{sec:diag} 节测得的重复率。"),
 (r"\spk{} 接受任何对片段与 $q$ 打分的函数。我们使用五种现成的排序器，均不接触标准答案。\emph{词法}排序器融合在当前样本所有片段上计算并经 $z$ 标准化的 BM25（$k_1{=}1.2$，$b{=}0.75$）与 TF-IDF 分数。\emph{稠密}排序器是问题（加 BGE 的查询指令）与片段在 \texttt{bge-small-en-v1.5} 或 \texttt{bge-large-en-v1.5} \citep{xiao2023cpack} 下的余弦相似度。\emph{混合}排序器把 $z$ 标准化后的词法分数和 BGE-small 分数相加。\emph{重排序器}用交叉编码器 \texttt{bge-reranker-v2-m3} 对 BGE-small 排名前 100 的片段重新打分。排名前 60 的片段构成优先列表 $P$，按分数排序，同分时按位置排序。打包器对每种排序器都完全相同，我们报告 \spk{} 与每一种排序器的组合。",
  r"\spk{} 接受任何对片段与 $q$ 打分的函数。我们使用五种现成的排序器：\emph{词法}排序器（BM25 与 TF-IDF）、两种\emph{稠密}排序器（\texttt{bge-small-en-v1.5} 和 \texttt{bge-large-en-v1.5}；\citealp{xiao2023cpack}）、词法与 BGE-small 分数相加的\emph{混合}排序器，以及用交叉编码器 \texttt{bge-reranker-v2-m3} 对 BGE-small 排名前 100 的片段重新打分的\emph{重排序器}（细节见附录~\ref{app:impl}）。排名前 60 的片段构成优先列表 $P$，打包器对每种排序器都完全相同。"),
 (r"\paragraph{纳入。}与标准切块打包一样，片段按优先顺序逐个考虑：渲染出的上下文仍在预算之内就纳入该片段，放不下就跳过。唯一的区别是渲染的是合并后的上下文：\spk{} 把当前选择加上该片段（补全、合并，并接在前缀“Question: $q$ / Selected evidence:”之后）渲染出来，在 $\tau$ 下计数，因此因合并而几乎不占空间的片段只按新增部分计费，列表后面较短的片段也能用上剩余的预算。如果重新拼接改变了 token 数，就把上下文截断到 $B$，从而始终满足 $|\hat C|_\tau\le B$。算法~\ref{alg:sp}（附录~\ref{app:impl}）给出了完整流程。",
  r"\paragraph{纳入。}与标准切块打包一样，片段按优先顺序逐个考虑：渲染出的上下文仍在预算之内就纳入，放不下就跳过。唯一的区别是 \spk{} 在 $\tau$ 下计算合并后上下文的 token 数，因此与已选证据相邻的片段只按新增部分计费，列表后面较短的片段也能用上剩余的预算。算法~\ref{alg:sp}（附录~\ref{app:impl}）给出了完整流程。"),
 (r"优先列表 & 前 60 个片段 \\", r"优先列表 & 前 60 个片段，同分时按位置排序 \\"),
]

for f, eds in [("main.tex", EN), ("main_zh.tex", ZH)]:
    path = P + "\\" + f
    shutil.copy(path, path + ".bak_r62")
    t = open(path, encoding="utf-8").read()
    n0 = len(t)
    for old, new in eds:
        assert t.count(old) == 1, (f, old[:60], t.count(old))
        t = t.replace(old, new)
    open(path, "w", encoding="utf-8").write(t)
    print(f, "ok, chars", n0, "->", len(t))
