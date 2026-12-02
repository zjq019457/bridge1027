"""Value-cost framing in abstract, introduction and conclusion (EN + ZH); abstract kept within 200 words."""
import re, shutil, sys
P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
DRY = "--dry" in sys.argv

EN_ABS_OLD = r"""Answering questions about a long document under a hard token budget usually means ranking chunks, padding each with neighbouring text and concatenating the top ones. Research has focused on \emph{which} text to select; we show that \emph{how} it is packed is an overlooked bottleneck. On LongBench, standard chunk packing spends 23\% of a 1,024-token budget on duplicated text, because neighbouring top-ranked chunks are padded into each other. We present \spk{}, a training-free packing stage that can follow any ranker: it merges overlapping spans so that no text is paid for twice and extends them to sentence boundaries, filling the exact token budget with verbatim passages in document order. With \spk{} frozen on a development split, we run the LongBench test set once with four LLMs (7B--32B), five off-the-shelf rankers and budgets of 512--2,048 tokens. With the same ranker, \spk{} outperforms chunk packing in all 48 ranker--model--budget settings, including with a cross-encoder reranker (+1.9--3.7 F1 pooled, all significant). With the reranker, it is the best compressed method in 10 of the 12 model--budget settings and outperforms four trained compressors at 1,024 tokens; with one sixth of the input it beats the full context on all four models, by 2.7 F1 on Qwen2.5-32B."""
EN_ABS_NEW = r"""Answering questions about a long document under a hard token budget usually means ranking chunks, padding each with neighbouring text and concatenating the top ones. Research has improved the ranking, the value of what is selected; we show that the cost side is mis-specified: standard packing pays per chunk, not per token, so overlapping text is paid for repeatedly. On LongBench, standard chunk packing spends 23\% of a 1,024-token budget on duplicated text. We present \spk{}, a training-free packer that corrects this cost and can follow any ranker: it merges overlapping spans so that no text is paid for twice and extends them to sentence boundaries, filling the exact token budget with verbatim passages in document order. With \spk{} frozen on a development split, we run the LongBench test set once with four LLMs (7B--32B), five off-the-shelf rankers and budgets of 512--2,048 tokens. With the same ranker, \spk{} outperforms chunk packing in all 48 ranker--model--budget settings (+1.9--3.7 F1 pooled, all significant). With a cross-encoder reranker, it is the best compressed method in 10 of 12 model--budget settings and outperforms four trained compressors at 1,024 tokens; with one sixth of the input it beats the full context on every model."""

EN = [
    (EN_ABS_OLD, EN_ABS_NEW),
    (r"\spk{} is a plug-and-play packing stage that can be placed behind any span ranker (Figure~\ref{fig:overview}); it is therefore complementary to work on better rankers rather than an alternative to it.",
     r"Under a budget, packing has a value model and a cost model: the ranker estimates what each unit is worth, and the packer decides what it costs. Work on compression has improved the value model; standard packing gets the cost model wrong, charging every chunk in full even when part of its text is already in the context. \spk{} is a plug-and-play packing stage that corrects the cost model and leaves the value model to any span ranker (Figure~\ref{fig:overview}); it is therefore complementary to work on better rankers rather than an alternative to it."),
    (r"and showed that the step that turns ranked spans into a context is a major, under-studied lever.",
     r"and showed that the cost model of packing, not only the ranking, is a major, under-studied lever: standard packing pays per chunk rather than per token."),
]
ZH = [
    (r"已有研究关注\emph{选哪些}文字；我们表明，文字\emph{如何打包}是一个被忽视的瓶颈。",
     r"已有研究不断改进排序，也就是所选内容的价值；我们表明，成本一侧被算错了：标准打包按块计费而不是按 token 计费，重叠块共享的文字被重复付费。"),
    (r"标准切块打包把 1,024 token 预算的 23\% 花在了重复文字上，原因是相邻的高排名块在补全时互相重叠。",
     r"标准切块打包把 1,024 token 预算的 23\% 花在了重复文字上。"),
    (r"我们提出 \spk{}，一种无需训练、可接在任何排序器之后的打包模块：",
     r"我们提出 \spk{}，一种无需训练、修正成本模型、可接在任何排序器之后的打包模块："),
    (r"都优于切块打包，配合交叉编码重排序器时也是如此（合并后领先 1.9--3.7 F1，均显著）。配合重排序器时，",
     r"都优于切块打包（合并后领先 1.9--3.7 F1，均显著）。配合交叉编码重排序器时，"),
    (r"它在全部四个模型上都超过完整上下文，在 Qwen2.5-32B 上高出 2.7 F1。",
     r"它在全部四个模型上都超过完整上下文。"),
    (r"\spk{} 是一个即插即用的打包模块，可以接在任何片段排序器之后（图~\ref{fig:overview}）；因此它与改进排序器的工作互补，而不是替代。",
     r"在预算约束下，打包有一个价值模型和一个成本模型：排序器估计每个单元值多少，打包器决定它花多少。压缩方面的工作一直在改进价值模型；标准打包的成本模型却是错的：即使一个块的部分文字已经在上下文中，它仍按整块计费。\spk{} 是一个即插即用的打包模块，修正成本模型，把价值模型留给任何片段排序器（图~\ref{fig:overview}）；因此它与改进排序器的工作互补，而不是替代。"),
    (r"并表明“把排序后的片段变成上下文”这一步是一个重要但研究不足的杠杆。",
     r"并表明除了排序之外，打包的成本模型也是一个重要但研究不足的杠杆：标准打包按块计费，而不是按 token 计费。"),
]


def words(s):
    s = s.replace(r"\spk{}", "DedupPack")
    s = re.sub(r"\\emph\{([^}]*)\}", r"\1", s)
    return len(s.split())


print("abstract words:", words(EN_ABS_OLD), "->", words(EN_ABS_NEW))
if DRY:
    sys.exit()
for f, eds in (("main.tex", EN), ("main_zh.tex", ZH)):
    path = P + "\\" + f
    shutil.copy(path, path + ".bak_r74")
    t = open(path, encoding="utf-8").read()
    for old, new in eds:
        assert t.count(old) == 1, (f, old[:60], t.count(old))
        t = t.replace(old, new)
    open(path, "w", encoding="utf-8").write(t)
    print(f, "ok")
