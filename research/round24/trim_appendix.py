"""Trim the appendix to data that answers reviewer questions; drop Figure 3 (worked example).
Keeps every data table except the hybrid leave-one-out table; cuts prose that repeats the main text."""
import shutil

P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"

TXT = {
    "en": dict(
        general="\\section{Generality and Cost}",
        scale_head="\\subsection{Larger models}",
        abl_head="\\section{Further Ablations and Rankers}",
        rank_par="\\paragraph{Rankers.} ",
        dev_head="\\section{Development Results}",
        dev_par="\\paragraph{Development split.} ",
        extra="Table~\\ref{tab:extra} adds the five further English LongBench tasks that come with a query, with the packer unchanged. Over all eleven tasks, \\spk{} with the hybrid ranker outperforms chunk packing by 5.08 F1 and the pair packer by 4.06 F1 pooled over the two models, and on Llama-3.1-8B it is above the 30K-token full context (44.93 vs.\\ 44.70). The largest gain is on passage retrieval (95.6 vs.\\ 56.6 accuracy on Qwen2.5-14B, 59.5 vs.\\ 12.5 on Llama-3.1-8B), where duplicated padding pushes candidate paragraphs out of the context.",
        inf="Table~\\ref{tab:infbench} runs \\spk{} unchanged on InfiniteBench's English novel QA and multiple-choice tasks \\citep{zhang2024infinitebench}, whose contexts are about ten times longer than LongBench's. With the hybrid ranker, \\spk{} is the best method in three of the four model--budget settings, outperforms the pair packer by 4.54 F1 and dense chunk packing by 1.21 F1 pooled, and with only 1,024 tokens matches or exceeds the models reading 30K tokens of the book (38.03 vs.\\ 36.44 for Qwen2.5-14B, 38.36 vs.\\ 38.16 for Llama-3.1-8B).",
        scale="Table~\\ref{tab:scale} repeats the comparison with Qwen2.5-32B-Instruct (official AWQ 4-bit release). The gain of \\spk{} over BGE chunk packing does not shrink as the reader grows from 7B to 32B parameters. At 2,048 tokens, the 32B model scores 49.15 F1 with \\spk{} and the hybrid ranker and 50.47 with the reranker, against 47.79 with the 30K-token full context; on the same GPU, generating the 1,150 answers took about 20 minutes from these contexts and about 130 minutes from the full contexts.",
        cost="Table~\\ref{tab:cost} measures the cost of building each context. \\spk{} adds 0.40\\,s of single-core CPU time to the shared BGE encoding pass, 0.13\\,s more than chunk packing, and needs no training and no GPU memory beyond the 33M-parameter encoder; the reranker adds 0.16\\,s and 1.3\\,GB. LongLLMLingua takes 21\\,s per instance and 18\\,GB of GPU memory, about 40 times the cost of \\spk{} with BGE-small. Every \\spk{} context respects the exact budget and fills it almost completely (1,015 tokens on average vs.\\ 985 for chunk packing; Table~\\ref{tab:diag}).",
        mech="Table~\\ref{tab:mechanism} gives the context statistics behind Section~\\ref{sec:diag}. At every budget \\spk{} contains the most gold answers, spends almost no budget on duplicates and fills the budget almost exactly; removing merging brings duplication back to 22.1\\% and loses 2.7 points of answer coverage.",
        terc="Table~\\ref{tab:terciles} gives the tercile analysis summarised in Section~\\ref{sec:components}. At 512 tokens the F1 gain in the most redundant tercile is +6.80 (Qwen2.5-7B) and +7.08 (Llama-3.1-8B), and at 512 and 1,024 tokens the gain in answer coverage grows monotonically with duplication on both models.",
        base="Table~\\ref{tab:base18} adds head truncation, middle truncation and Selective Context under the same 1,024-token budget; all three stay 15--20 F1 below BGE-small + \\spk{}.",
        keep=dict(
            trained="Table~\\ref{tab:trainedall} gives",
            pertask="Table~\\ref{tab:pertask} lists",
            merge="\\paragraph{Merging at other budgets.}",
            rankers="Table~\\ref{tab:rankers} pairs",
            sens="\\paragraph{Packer settings.}",
            samp="\\paragraph{Sampling.}",
            b256="\\paragraph{A 256-token budget.}",
        ),
        main_edits=[
            (" Appendix~\\ref{app:compare} gives the details.", ""),
            (" Appendix~\\ref{app:ablationdetails} gives the details, and Appendices~\\ref{app:ablation}, \\ref{app:rankers} and~\\ref{app:mechanism} further ablations, five rankers and the context diagnostics.",
             " Appendices~\\ref{app:ablation} and~\\ref{app:mechanism} give further ablations, five rankers and the context diagnostics."),
            (" Per-task scores are in Appendix~\\ref{app:pertask}.}", "}"),
        ],
    ),
    "zh": dict(
        general="\\section{通用性与成本}",
        scale_head="\\subsection{更大的模型}",
        abl_head="\\section{更多消融与排序器}",
        rank_par="\\paragraph{排序器。}",
        dev_head="\\section{开发集结果}",
        dev_par="\\paragraph{开发集。}",
        extra="表~\\ref{tab:extra} 在不改动打包器的情况下，补充了 LongBench 中另外五个带查询的英文任务。在全部 11 个任务上，两个模型合并后，配合混合排序器的 \\spk{} 比切块打包高 5.08 F1，比配对打包器高 4.06 F1；在 Llama-3.1-8B 上它高于 3 万 token 的完整上下文（44.93 对 44.70）。提升最大的是段落检索（Qwen2.5-14B 上准确率 95.6 对 56.6，Llama-3.1-8B 上 59.5 对 12.5）：在这个任务中，重复的补全把候选段落挤出了上下文。",
        inf="表~\\ref{tab:infbench} 在 InfiniteBench 的英文小说问答和选择题任务 \\citep{zhang2024infinitebench} 上原样运行 \\spk{}，其上下文长度约为 LongBench 的十倍。配合混合排序器的 \\spk{} 在四个模型--预算组合中的三个上是最好的方法，合并后比配对打包器高 4.54 F1，比稠密切块打包高 1.21 F1；只用 1,024 个 token，它就达到或超过了读取该书 3 万 token 的模型（Qwen2.5-14B 上 38.03 对 36.44，Llama-3.1-8B 上 38.36 对 38.16）。",
        scale="表~\\ref{tab:scale} 用 Qwen2.5-32B-Instruct（官方 AWQ 4-bit 版本）重复了这一比较。从 7B 到 32B，\\spk{} 相对 BGE 切块打包的提升没有随模型变大而缩小。在 2,048 token 时，32B 模型配合 \\spk{} 在使用混合排序器时得到 49.15 F1，使用重排序器时得到 50.47，而 3 万 token 的完整上下文为 47.79；在同一张 GPU 上生成 1,150 个答案，用这些上下文约需 20 分钟，用完整上下文约需 130 分钟。",
        cost="表~\\ref{tab:cost} 测量了构建各上下文的成本。\\spk{} 在共享的 BGE 编码之外只增加 0.40 秒单核 CPU 时间，比切块打包多 0.13 秒，除了 3,300 万参数的编码器之外，既不需要训练，也不需要额外显存；重排序器再增加 0.16 秒和 1.3 GB 显存。LongLLMLingua 每个样本需要 21 秒和 18 GB 显存，成本约为使用 BGE-small 的 \\spk{} 的 40 倍。每个 \\spk{} 上下文都满足精确预算，而且几乎把预算填满（平均 1,015 token，切块打包为 985；表~\\ref{tab:diag}）。",
        mech="表~\\ref{tab:mechanism} 给出第~\\ref{sec:diag} 节背后的上下文统计。在每个预算下，\\spk{} 包含的标准答案最多，几乎不把预算花在重复内容上，并且几乎恰好填满预算；去掉合并后，重复率回到 22.1\\%，答案覆盖下降 2.7 个百分点。",
        terc="表~\\ref{tab:terciles} 给出第~\\ref{sec:components} 节概括的三等分分析。在 512 token 时，重复最多的一组的 F1 提升为 +6.80（Qwen2.5-7B）和 +7.08（Llama-3.1-8B）；在 512 和 1,024 token 下，两个模型的答案覆盖提升都随重复率单调增加。",
        base="表~\\ref{tab:base18} 在相同的 1,024 token 预算下补充了开头截断、中间截断和 Selective Context，三者都比 BGE-small + \\spk{} 低 15--20 F1。",
        keep=dict(
            trained="表~\\ref{tab:trainedall} 给出",
            pertask="表~\\ref{tab:pertask} ",
            merge="\\paragraph{其他预算下的合并。}",
            rankers="表~\\ref{tab:rankers} 将",
            sens="\\paragraph{打包器设置。}",
            samp="\\paragraph{采样解码。}",
            b256="\\paragraph{256 token 预算。}",
        ),
        main_edits=[
            ("细节见附录~\\ref{app:compare}。", ""),
            ("细节见附录~\\ref{app:ablationdetails}；更多消融、五种排序器和上下文诊断见附录~\\ref{app:ablation}、\\ref{app:rankers} 和~\\ref{app:mechanism}。",
             "更多消融、五种排序器和上下文诊断见附录~\\ref{app:ablation} 和~\\ref{app:mechanism}。"),
            ("各任务分数见附录~\\ref{app:pertask}。}", "}"),
        ],
    ),
}


def run(fname, L):
    path = P + "\\" + fname
    shutil.copy(path, path.replace(".tex", ".tex.bak_r56"))
    lines = open(path, encoding="utf-8").read().split("\n")

    def idx(pred):
        hits = [k for k, l in enumerate(lines) if pred(l)]
        assert len(hits) == 1, hits
        return hits[0]

    def flt(label):
        i = idx(lambda l: "\\label{%s}" % label in l)
        a = i
        while not lines[a].lstrip().startswith(("\\begin{table", "\\begin{figure")):
            a -= 1
        b = i
        while not lines[b].lstrip().startswith("\\end{table"):
            b += 1
        return "\n".join(lines[a:b + 1])

    def par(prefix):
        return lines[idx(lambda l: l.startswith(prefix))]

    def head(label):
        return lines[idx(lambda l: l.strip() == "\\label{%s}" % label) - 1]

    K = L["keep"]
    tail = [
        L["general"], "\\label{app:general}", "",
        head("sec:extra"), "\\label{sec:extra}", "", flt("tab:extra"), "", L["extra"], "",
        head("sec:infbench"), "\\label{sec:infbench}", "", flt("tab:infbench"), "", L["inf"], "",
        L["scale_head"], "\\label{sec:scale}", "", flt("tab:scale"), "", L["scale"], "",
        head("sec:cost"), "\\label{sec:cost}", "", flt("tab:cost"), "", L["cost"], "",
        head("app:trained"), "\\label{app:trained}", "", par(K["trained"]), "", flt("tab:trainedall"), "",
        head("app:pertask"), "\\label{app:pertask}", "", flt("tab:pertask"), "", par(K["pertask"]), "",
        flt("tab:pertask512"), "", flt("tab:pertask2048"), "",
        L["abl_head"], "\\label{app:ablation}", "\\label{app:rankers}", "", par(K["merge"]), "",
        flt("tab:rankers"), "", L["rank_par"] + par(K["rankers"]), "",
        head("app:mechanism"), "\\label{app:mechanism}", "", flt("tab:mechanism"), "", L["mech"], "",
        flt("tab:terciles"), "", L["terc"], "",
        head("app:robust"), "\\label{app:robust}", par(K["sens"]), "", par(K["samp"]), "", par(K["b256"]), "",
        flt("tab:sens"), "", flt("tab:samp"), "", flt("tab:b256"), "",
        head("app:extra"), "\\label{app:extra}", "", flt("tab:base18"), "", L["base"], "",
        "\\end{document}", "",
    ]
    start = idx(lambda l: l.strip() == "\\label{app:general}") - 1
    end = idx(lambda l: l.strip() == "\\end{document}")
    old_tail = len(lines) - start
    lines = lines[:start] + tail

    # development results: a paragraph of the experimental details, not its own section
    i = idx(lambda l: l.strip() == L["dev_head"])
    assert lines[i + 1].strip() == "\\label{app:dev}"
    lines[i + 2] = L["dev_par"] + lines[i + 2]
    del lines[i:i + 2]

    text = "\n".join(lines)
    for old, new in L["main_edits"]:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    open(path, "w", encoding="utf-8").write(text)
    print(fname, "appendix tail lines:", old_tail, "->", len(tail))


run("main.tex", TXT["en"])
run("main_zh.tex", TXT["zh"])
