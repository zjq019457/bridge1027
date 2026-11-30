"""Shrink Section 6 (Results) to four subsections and move the detailed text and four tables, unchanged, to a new
appendix section "Further Results". Same structure for main.tex and main_zh.tex (ten subsections in the same order).
Labels kept in the body: sec:agnostic, sec:external, sec:components (+ new sec:results, sec:general).
Labels that move with their text to the appendix: sec:extra, sec:infbench, sec:scale, sec:cost."""
import re, shutil, sys
D = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
TABLE = re.compile(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", re.S)

EN = dict(
 head="\\section{Results}", nxt="\\section{Discussion}",
 sub=["\\subsection{\\spk{} versus standard packing}",
      "\\subsection{Comparison with published systems and trained compressors}",
      "\\subsection{Deduplication is the active ingredient}",
      "\\subsection{Generality and cost}"],
 t1="Table~\\ref{tab:main} gives macro F1 for every method, model and budget, and Table~\\ref{tab:sig} the paired tests pooled over the four models. With the ranking held fixed, \\spk{} outperforms chunk packing in all 48 ranker--model--budget settings (four rankers, four models, three budgets); pooled over the models the gain is 1.85--3.66 F1, and every interval excludes zero. The gain holds for lexical, dense, hybrid and cross-encoder rankers (Appendix~\\ref{app:rankers}) and adds to the gain from a better ranker: at 1,024 tokens, better packing with BGE-small (+2.83) is worth more than replacing BGE-small with BGE-large (+0.45) and about as much as switching to the reranker (+2.67). With the same BGE-small ranker, \\spk{} also outperforms the structured pair packer in all twelve model--budget settings (+2.30 to +3.63 F1 pooled), including on the multi-hop tasks it was designed for (Appendix~\\ref{app:pertask}). At 2,048 tokens, one sixth of the mean prompt, \\spk{} with the reranker scores above the full context on all four models (by 1.92--2.68 F1), and at 1,024 tokens it retains 98--102\\% of full-context F1.",
 t2="\\spk{} with the reranker is the best compressed result in every column of Table~\\ref{tab:main}; counting the trained compressors (Appendix~\\ref{app:trained}), it is the best in 10 of the 12 model--budget settings and second in the other two. At 1,024 tokens, pooled over the four models, it is ahead of LlamaIndex's sentence-window and auto-merging retrievers by 6.3 and 4.6 F1, of LongLLMLingua by 5.2 and of the token-level LLMLingua-2 by 17.8; the LlamaIndex retrievers spend their budget on overlapping windows and whole parent chunks, the waste of Section~\\ref{sec:diag}. Provence and RECOMP, the two trained compressors we run on all four models, trail it by 2.0 and 1.8 F1. Table~\\ref{tab:trained} adds EXIT and CPC on three models: all four trained compressors are below \\spk{} with BGE-large or the reranker on every model, and \\spk{} with the reranker leads CPC, the strongest, by 0.91 F1 pooled, although CPC scores every sentence with a fine-tuned 7B encoder and \\spk{} needs no training. Packing non-overlapping sentence-aligned chunks, which avoids duplication by construction, recovers part of the gain, as the diagnosis predicts; \\spk{} with the same ranker remains 1.7 F1 higher. Appendix~\\ref{app:compare} gives the details.",
 t3="To find which operation produces the gain, we start from chunk packing and add one operation at a time with the BGE ranking fixed (Table~\\ref{tab:components}). Merging overlapping ranges alone raises F1 by 2.11, removes almost all duplication (22.8\\%$\\rightarrow$1.2\\%) and accounts for 77\\% of the full gain of 2.74 F1; document-order emission, sentence-aligned padding and backfilling add 0.11, 0.52 and 0.38. Removing merging from the full packer costs 1.71 F1. A control that only skips chunks overlapping an already selected one, removing duplicates without joining pieces, recovers about three quarters of the merging gain (+1.57 of +2.11), whereas MMR re-ranking \\citep{carbonell1998mmr} recovers about a third of the full gain (+0.90 of +2.74): penalising similar chunks is not the same as never paying twice for the same tokens. Consistently, instances whose chunk-packed context is more redundant gain more, up to about +7 F1 in the most redundant tercile at 512 tokens. Appendix~\\ref{app:ablationdetails} gives the details, and Appendices~\\ref{app:ablation}, \\ref{app:rankers} and~\\ref{app:mechanism} further ablations, five rankers and the context diagnostics.",
 t4="The packer transfers unchanged beyond the main setting. Over all eleven query-bearing LongBench tasks it outperforms chunk packing by 5.08 F1 pooled over two models (Appendix~\\ref{sec:extra}); on book-length InfiniteBench novels, where chunk packing duplicates only 8--11\\% of its context, it leads dense chunk packing by 1.21 F1 and with 1,024 tokens matches or exceeds the 30K-token full context (Appendix~\\ref{sec:infbench}); and its gain over chunk packing does not shrink from 7B to 32B parameters (Appendix~\\ref{sec:scale}). \\spk{} adds 0.40\\,s of single-core CPU time per instance, needs no training and no GPU memory beyond the ranker, and costs about one fortieth of LongLLMLingua (Appendix~\\ref{sec:cost}).",
 app_title="Further Results", app_intro="This appendix gives the details behind Section~\\ref{sec:results}.",
 compare="\\subsection{Comparison details}", ablation="\\subsection{Ablation details}",
 refs=[(r"Sections~\\ref\{sec:method\} and~\\ref\{sec:cost\}", r"Section~\\ref{sec:method} and Appendix~\\ref{sec:cost}"),
       (r"Sections~\\ref\{sec:extra\}, \\ref\{sec:infbench\} and~\\ref\{sec:scale\}", r"Appendices~\\ref{sec:extra}, \\ref{sec:infbench} and~\\ref{sec:scale}"),
       (r"Section~\\ref\{sec:(extra|infbench|scale|cost)\}", r"Appendix~\\ref{sec:\1}")],
)
ZH = dict(
 head="\\section{结果}", nxt="\\section{讨论}",
 sub=["\\subsection{\\spk{} 与标准打包的对比}",
      "\\subsection{与已发表系统和需要训练的压缩器的比较}",
      "\\subsection{去重是真正起作用的成分}",
      "\\subsection{推广性与成本}"],
 t1="表~\\ref{tab:main} 给出了每种方法、每个模型、每档预算的宏平均 F1，表~\\ref{tab:sig} 给出了四个模型合并后的配对检验。在排序固定时，\\spk{} 在全部 48 个排序器--模型--预算组合（四种排序器、四个模型、三档预算）上都优于切块打包；各模型合并后提升 1.85--3.66 F1，每个区间都不包含 0。这一提升在词法、稠密、混合和交叉编码排序器上都成立（附录~\\ref{app:rankers}），并能与更好的排序器叠加：在 1,024 token 下，使用 BGE-small 时更好的打包带来的提升（+2.83）大于把 BGE-small 换成 BGE-large（+0.45），与换成重排序器（+2.67）相当。在相同的 BGE-small 排序器下，\\spk{} 在全部 12 个模型--预算组合上也都优于结构化配对打包器（合并后高 2.30--3.63 F1），在它专为其设计的多跳任务上也是如此（附录~\\ref{app:pertask}）。在 2,048 token（约为平均提示长度的六分之一）下，配合重排序器的 \\spk{} 在全部四个模型上都高于完整上下文（高 1.92--2.68 F1）；在 1,024 token 下，它保留了完整上下文 98--102\\% 的 F1。",
 t2="配合重排序器的 \\spk{} 在表~\\ref{tab:main} 的每一列中都是最好的压缩结果；若把需要训练的压缩器也算上（附录~\\ref{app:trained}），它在 12 个模型--预算组合中的 10 个上最好，在其余 2 个上排第二。在 1,024 token 下合并四个模型，它比 LlamaIndex 的句子窗口检索器和自动合并检索器分别高 6.3 和 4.6 F1，比 LongLLMLingua 高 5.2，比 token 级的 LLMLingua-2 高 17.8；LlamaIndex 的两种检索器把预算花在了重叠的窗口和整块父节点上，正是第~\\ref{sec:diag} 节所说的浪费。Provence 和 RECOMP 是我们在全部四个模型上运行的两种需要训练的压缩器，它们分别低 2.0 和 1.8 F1。表~\\ref{tab:trained} 在三个模型上补充了 EXIT 和 CPC：四种需要训练的压缩器在每个模型上都低于配合 BGE-large 或重排序器的 \\spk{}；配合重排序器的 \\spk{} 合并后比最强的 CPC 高 0.91 F1，而 CPC 要用微调过的 7B 编码器为每个句子打分，\\spk{} 则无需训练。把不重叠的句子对齐切块打包，从构造上就避免了重复，能拿回一部分提升，这与我们的诊断一致；使用相同排序器的 \\spk{} 仍高 1.7 F1。细节见附录~\\ref{app:compare}。",
 t3="为了找出提升来自哪个操作，我们从切块打包出发，在 BGE 排序固定的情况下每次加入一个操作（表~\\ref{tab:components}）。仅合并重叠区间一步就把 F1 提高 2.11，几乎去掉了全部重复（22.8\\%$\\rightarrow$1.2\\%），占全部 2.74 F1 提升的 77\\%；按原文顺序输出、句子对齐补全和回填分别再增加 0.11、0.52 和 0.38。从完整打包器中去掉合并会损失 1.71 F1。一个只去重的对照实验跳过与已选片段重叠的切块，去掉重复但不拼接片段，拿回了合并提升的约四分之三（+2.11 中的 +1.57）；而 MMR 重排序 \\citep{carbonell1998mmr} 只拿回全部提升的约三分之一（+2.74 中的 +0.90）：惩罚相似的切块，并不等于不为同样的 token 付两次费。与此一致，切块打包上下文重复越多的样本获益越大，在 512 token 下重复最多的三分位中提升约 +7 F1。细节见附录~\\ref{app:ablationdetails}；更多消融、五种排序器和上下文诊断见附录~\\ref{app:ablation}、\\ref{app:rankers} 和~\\ref{app:mechanism}。",
 t4="打包器无需任何修改就能推广到主实验之外。在 LongBench 全部 11 个带查询的任务上，它在两个模型上合并后比切块打包高 5.08 F1（附录~\\ref{sec:extra}）；在整本书长度的 InfiniteBench 小说上，切块打包只有 8--11\\% 的上下文是重复的，它仍比稠密切块打包高 1.21 F1，并且只用 1,024 token 就达到或超过了读取 3 万 token 的完整上下文（附录~\\ref{sec:infbench}）；从 7B 到 32B 参数，它相对切块打包的提升没有缩小（附录~\\ref{sec:scale}）。\\spk{} 每个样本只增加 0.40 秒单核 CPU 时间，无需训练，除排序器外不占用 GPU 显存，成本约为 LongLLMLingua 的四十分之一（附录~\\ref{sec:cost}）。",
 app_title="更多结果", app_intro="本附录给出第~\\ref{sec:results} 节所概括结果的细节。",
 compare="\\subsection{比较的细节}", ablation="\\subsection{消融细节}",
 refs=[(r"第~\\ref\{sec:extra\}、\\ref\{sec:infbench\} 和~\\ref\{sec:scale\} 节", r"附录~\\ref{sec:extra}、\\ref{sec:infbench} 和~\\ref{sec:scale}"),
       (r"第~\\ref\{sec:(extra|infbench|scale|cost)\} 节", r"附录~\\ref{sec:\1}")],
)


def tables(text):
    return {re.search(r"\\label\{([^}]*)\}", m.group(0)).group(1): m.group(0) for m in TABLE.finditer(text)}


def clean(body, drop_labels):
    body = TABLE.sub("", body)
    for l in drop_labels: body = body.replace("\\label{%s}" % l, "")
    return re.sub(r"\n{3,}", "\n\n", body).strip()


for name, c in (("main.tex", EN), ("main_zh.tex", ZH)):
    p = D + "\\" + name
    t = open(p, encoding="utf-8").read()
    a, b = t.index(c["head"]), t.index(c["nxt"])
    sec = t[a:b]
    pos = [m.start() for m in re.finditer(r"^\\subsection\{", sec, flags=re.M)]
    assert len(pos) == 10, (name, len(pos))
    pre = sec[:pos[0]]
    subs = []
    for i, s in enumerate(pos):
        chunk = sec[s:pos[i + 1] if i + 1 < len(pos) else len(sec)]
        head, body = chunk.split("\n", 1)
        subs.append((head, body))
    tb = tables(sec)
    need = ["tab:sig", "tab:trained", "tab:extra", "tab:infbench", "tab:scale", "tab:components", "tab:cost"]
    assert all(k in tb for k in need), (name, list(tb))
    labs = [re.findall(r"\\label\{(sec:[^}]*)\}", body) for _, body in subs]
    assert labs[1] == ["sec:agnostic"] and labs[2] == ["sec:external"] and labs[3] == ["sec:extra"] and labs[4] == ["sec:infbench"] \
        and labs[6] == ["sec:scale"] and labs[8] == ["sec:components"] and labs[9] == ["sec:cost"], (name, labs)
    keep = ["sec:agnostic", "sec:external", "sec:components"]
    S = c["sub"]
    new_sec = (c["head"] + "\n\\label{sec:results}\n\n" + tb["tab:sig"] + "\n\n"
               + S[0] + "\n\\label{sec:agnostic}\n" + c["t1"] + "\n\n"
               + S[1] + "\n\\label{sec:external}\n" + c["t2"] + "\n\n" + tb["tab:trained"] + "\n\n"
               + S[2] + "\n\\label{sec:components}\n\n" + tb["tab:components"] + "\n\n" + c["t3"] + "\n\n"
               + S[3] + "\n\\label{sec:general}\n" + c["t4"] + "\n\n% =====================================================================\n")
    app = ("\\section{%s}\n\\label{app:general}\n\n%s\n\n" % (c["app_title"], c["app_intro"])
           + c["compare"] + "\n\\label{app:compare}\n" + "\n\n".join(clean(subs[i][1], keep) for i in (0, 1, 2)) + "\n\n"
           + subs[5][0] + "\n" + clean(subs[5][1], keep) + "\n\n"
           + subs[7][0] + "\n" + clean(subs[7][1], keep) + "\n\n"
           + c["ablation"] + "\n\\label{app:ablationdetails}\n" + clean(subs[8][1], keep) + "\n\n"
           + "".join(subs[i][0] + "\n" + subs[i][1].rstrip() + "\n\n" for i in (3, 4, 6, 9)))
    # the old section ended with a separator comment before \section{Discussion}; avoid doubling it
    t = t[:a] + new_sec + t[b:].lstrip()
    t = t.replace("% =====================================================================\n% =====================================================================\n",
                  "% =====================================================================\n")
    k = t.index("\\label{app:trained}")
    s0 = t.rindex("\\section", 0, k)
    t = t[:s0] + app + t[s0:]
    for pat, rep in c["refs"]:
        t = re.sub(pat, rep, t)
    shutil.copy(p, p + ".bak_r38")
    open(p, "w", encoding="utf-8", newline="").write(t)
    print(name, "ok")
