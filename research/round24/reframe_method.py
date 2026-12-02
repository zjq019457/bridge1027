"""Reframe the packer as two operations (merging, emitted in document order; sentence-aligned padding)
plus the admission rule shared with chunk packing, so that Table 4 ablates every operation."""
import shutil

P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"

EDITS = {
"main.tex": [
 # abstract
 (r"it merges overlapping spans so that no text is paid for twice, extends them to sentence boundaries, fills the exact token budget and emits it in document order.",
  r"it merges overlapping spans so that no text is paid for twice and extends them to sentence boundaries, filling the exact token budget with verbatim passages in document order."),
 # introduction
 (r"the padded ranges of all selected spans that touch or overlap are merged into a single passage, so every token of the source is paid for at most once, and the cost of a new span is the number of tokens it actually adds. Around this core, \spk{} admits spans in rank order under the exact downstream token count and \emph{backfills} (keeps admitting later spans after one does not fit), aligns the padding to sentence boundaries, and emits the merged passages verbatim in document order. None of these operations requires training, and all of them run on the CPU before the model is called.",
  r"the padded ranges of all selected spans that touch or overlap are merged into a single passage, and the passages are emitted verbatim in document order, so every token of the source is paid for at most once and the cost of a new span is the number of tokens it actually adds. Its second operation aligns the padding to sentence boundaries. Spans are admitted in rank order under the exact downstream token count, measured on the merged context. Neither operation requires training, and both run on the CPU before the model is called."),
 # method: lead sentence
 ("\\subsection{The Packer}\n\\paragraph{Deduplication by merging (core).}",
  "\\subsection{The Packer}\n\\spk{} changes two operations of standard chunk packing: how the padded ranges of the selected spans are combined, and where the padding stops.\n\n\\paragraph{Deduplication by merging (core).}"),
 # method: merging emits in document order
 (r"and merges every pair that overlaps or touches into one range. Overlapping evidence",
  r"and merges every pair that overlaps or touches into one range; the merged passages are emitted verbatim in this document order, separated by blank lines. Overlapping evidence"),
 # method: admission replaces 'exact admission with backfill' and 'document-order emission'
 (r"""\paragraph{Exact admission with backfill.} Spans are considered in priority order. A span is admitted if the context rendered from the current selection plus the span (padded, merged and joined after the prefix ``Question: $q$ / Selected evidence:'') has at most $B$ tokens under $\tau$. Because merging can make a new span nearly free, the cost of a span depends on what is already selected; admission therefore measures the rendered, deduplicated context rather than summing per-span lengths. If a span does not fit, \spk{} skips it and continues with the next one, so short spans further down the list can still use the remaining budget.

\paragraph{Document-order emission.} The merged passages are emitted verbatim in document order, separated by blank lines. If re-joining changes the token count, the context is clipped to $B$, so $|\hat C|_\tau\le B$ always holds. Algorithm~\ref{alg:sp} (Appendix~\ref{app:impl}) gives the procedure.""",
  r"""\paragraph{Admission.} As in standard chunk packing, spans are considered in priority order, a span is admitted if the rendered context still fits the budget, and a span that does not fit is skipped. The only difference is that the rendered context is the merged one: \spk{} renders the current selection plus the span (padded, merged and joined after the prefix ``Question: $q$ / Selected evidence:'') and counts its tokens under $\tau$, so a span that merging makes nearly free is charged only for what it adds, and short spans further down the list can use the remaining budget. If re-joining changes the token count, the context is clipped to $B$, so $|\hat C|_\tau\le B$ always holds. Algorithm~\ref{alg:sp} (Appendix~\ref{app:impl}) gives the procedure."""),
],
"main_zh.tex": [
 (r"它合并重叠的片段，使任何文字都不被付费两次，把片段扩展到句子边界，按精确 token 数填满预算，并按原文顺序输出证据。",
  r"它合并重叠的片段，使任何文字都不被付费两次，并把片段扩展到句子边界，用按原文顺序排列的逐字段落填满精确的 token 预算。"),
 (r"就合并成一段，因此原文中的每个 token 至多被付费一次，而一个新片段的成本就是它实际新增的 token 数。在这一核心之外，\spk{} 按排名顺序、以下游模型的精确 token 数纳入片段，并且\emph{回填}（在某个片段放不下之后继续尝试后面的片段），把补全对齐到句子边界，最后把合并后的段落按原文顺序逐字输出。这些操作都不需要训练，全部在调用模型之前在 CPU 上完成。",
  r"就合并成一段，合并后的段落按原文顺序逐字输出，因此原文中的每个 token 至多被付费一次，而一个新片段的成本就是它实际新增的 token 数。第二个操作是把补全对齐到句子边界。片段按排名顺序纳入，预算用下游模型的精确 token 数在合并后的上下文上计算。这两个操作都不需要训练，全部在调用模型之前在 CPU 上完成。"),
 ("\\subsection{打包器}\n\\paragraph{通过合并去重（核心）。}",
  "\\subsection{打包器}\n\\spk{} 改变了标准切块打包中的两个操作：选中片段补全后的区间如何组合，以及补全在哪里停止。\n\n\\paragraph{通过合并去重（核心）。}"),
 (r"并把所有重叠或相接的区间合并成一个。因此重叠的证据",
  r"并把所有重叠或相接的区间合并成一个；合并后的段落按这一原文顺序逐字输出，段落之间用空行分隔。因此重叠的证据"),
 (r"""\paragraph{带回填的精确纳入。}片段按优先顺序逐个考虑。如果由当前选择加上该片段渲染出的上下文（补全、合并，并接在前缀“Question: $q$ / Selected evidence:”之后）在 $\tau$ 下不超过 $B$ 个 token，就纳入该片段。由于合并可能使新片段几乎不占额外空间，片段的成本取决于已经选了什么；因此纳入判断测量的是渲染并去重后的上下文，而不是把各片段长度相加。如果一个片段放不下，\spk{} 跳过它继续考虑下一个，这样列表后面较短的片段仍然可以用上剩余的预算。

\paragraph{按原文顺序输出。}合并后的段落按原文顺序逐字输出，段落之间用空行分隔。如果重新拼接改变了 token 数，就把上下文截断到 $B$，从而始终满足 $|\hat C|_\tau\le B$。算法~\ref{alg:sp}（附录~\ref{app:impl}）给出了完整流程。""",
  r"""\paragraph{纳入。}与标准切块打包一样，片段按优先顺序逐个考虑：渲染出的上下文仍在预算之内就纳入该片段，放不下就跳过。唯一的区别是渲染的是合并后的上下文：\spk{} 把当前选择加上该片段（补全、合并，并接在前缀“Question: $q$ / Selected evidence:”之后）渲染出来，在 $\tau$ 下计数，因此因合并而几乎不占空间的片段只按新增部分计费，列表后面较短的片段也能用上剩余的预算。如果重新拼接改变了 token 数，就把上下文截断到 $B$，从而始终满足 $|\hat C|_\tau\le B$。算法~\ref{alg:sp}（附录~\ref{app:impl}）给出了完整流程。"""),
],
}

for f, eds in EDITS.items():
    path = P + "\\" + f
    shutil.copy(path, path + ".bak_r61")
    t = open(path, encoding="utf-8").read()
    for old, new in eds:
        assert t.count(old) == 1, (f, old[:60], t.count(old))
        t = t.replace(old, new)
    open(path, "w", encoding="utf-8").write(t)
    print(f, "ok")
