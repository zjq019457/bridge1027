"""Shrink Section 5 (Experimental Setup): short Data / Models and budgets / Baselines / Statistics paragraphs in the
body; the original Data, Models and Baselines paragraphs move unchanged to a new appendix section (app:setup)
placed after Implementation Details. Table 2, which sits at the start of Section 5, is untouched."""
import re, shutil
D = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
C = {
 "main.tex": dict(
  head="\\section{Experimental Setup}", nxt="\\section{Results}", app_before="\\section{Development Results}",
  keep=("Data.", "Models and decoding.", "Baselines."), app_title="Experimental Details",
  new=r"""\paragraph{Data and metric.} The six English single- and multi-document QA tasks of LongBench \citep{bai2023longbench} (Qasper \citep{dasigi2021qasper}, MultiFieldQA-en, HotpotQA \citep{yang2018hotpotqa}, 2WikiMultihopQA \citep{ho2020constructing}, MuSiQue \citep{trivedi2022musique} and NarrativeQA \citep{kocisky2018narrativeqa}; 1,150 instances), scored with LongBench's F1 and macro-averaged over tasks; ``MH'' averages the three multi-hop tasks.

\paragraph{Models and budgets.} Qwen2.5-7B/14B-Instruct \citep{qwen2025qwen25}, Llama-3.1-8B-Instruct \citep{grattafiori2024llama3} and Qwen2.5-32B-Instruct (official AWQ 4-bit release), run with vLLM, LongBench's prompts in each model's chat template and greedy decoding. Each model reads contexts packed with its own tokenizer, under budgets $B\in\{512, 1{,}024, 2{,}048\}$, about 4\%, 8\% and 16\% of the 12.5K-token mean prompt.

\paragraph{Baselines.} All methods fill the same context slot under the same exact budget. \emph{BGE chunks}, the standard dense recipe, admits the spans most similar to the question, each padded by $\pm$32 tokens, in similarity order while they fit; \emph{pair packing} selects query--support span pairs with lexical scores; the \emph{full context} is middle-truncated to 30K tokens as in LongBench. We also run LLMLingua-2 \citep{pan2024llmlingua2}, LongLLMLingua \citep{jiang2024longllmlingua}, LlamaIndex's sentence-window and auto-merging retrievers \citep{liu2022llamaindex}, two LangChain transformers \citep{chase2022langchain}, sentence-aligned chunks and four trained compressors, Provence \citep{chirkova2025provence}, RECOMP \citep{xu2023recomp}, EXIT \citep{hwang2025exit} and CPC \citep{liskavets2025cpc}, each with its released code or checkpoint and official settings (Appendix~\ref{app:setup}).

\paragraph{Statistics.} Comparisons are paired on instances: a task-stratified paired bootstrap \citep{efron1993bootstrap} (10,000 resamples, seed 20260701) on the macro average of per-task differences, resampling within model--task strata when pooling models. We report 95\% percentile intervals and two-sided $p$-values."""),
 "main_zh.tex": dict(
  head="\\section{实验设置}", nxt="\\section{结果}", app_before="\\section{开发集结果}",
  keep=("数据。", "模型与解码。", "基线。"), app_title="实验设置细节",
  new=r"""\paragraph{数据与指标。}LongBench \citep{bai2023longbench} 中的六个英文单文档和多文档问答任务（Qasper \citep{dasigi2021qasper}、MultiFieldQA-en、HotpotQA \citep{yang2018hotpotqa}、2WikiMultihopQA \citep{ho2020constructing}、MuSiQue \citep{trivedi2022musique} 和 NarrativeQA \citep{kocisky2018narrativeqa}；共 1,150 个样本），使用 LongBench 的 F1 并对各任务取宏平均；“MH”表示三个多跳任务的平均。

\paragraph{模型与预算。}Qwen2.5-7B/14B-Instruct \citep{qwen2025qwen25}、Llama-3.1-8B-Instruct \citep{grattafiori2024llama3} 和 Qwen2.5-32B-Instruct（官方 AWQ 4-bit 版本），均在 vLLM 上运行，把 LongBench 的提示放入各模型的对话模板，使用贪心解码。每个模型读取用它自己的分词器打包的上下文，预算为 $B\in\{512, 1{,}024, 2{,}048\}$，约为平均 1.25 万 token 提示的 4\%、8\% 和 16\%。

\paragraph{基线。}所有方法都在相同的精确预算下填充同一个上下文位置。\emph{BGE 切块}是标准的稠密做法：按相似度顺序纳入与问题最相似的片段，每个两侧各补 32 个 token，直到放不下为止；\emph{配对打包}用词法分数选择“查询--支撑”片段对；\emph{完整上下文}按 LongBench 的做法从中间截断到 3 万个 token。我们还运行了 LLMLingua-2 \citep{pan2024llmlingua2}、LongLLMLingua \citep{jiang2024longllmlingua}、LlamaIndex 的句子窗口和自动合并检索器 \citep{liu2022llamaindex}、两个 LangChain 变换器 \citep{chase2022langchain}、句子对齐切块，以及四种需要训练的压缩器 Provence \citep{chirkova2025provence}、RECOMP \citep{xu2023recomp}、EXIT \citep{hwang2025exit} 和 CPC \citep{liskavets2025cpc}，均使用其发布的代码或检查点和官方设置（附录~\ref{app:setup}）。

\paragraph{统计方法。}所有比较都按样本配对：使用按任务分层的配对 bootstrap \citep{efron1993bootstrap}（重采样 10,000 次，随机种子 20260701），统计量为各任务差值的宏平均，合并多个模型时在模型--任务分层内重采样。我们报告 95\% 百分位区间和双侧 $p$ 值。"""),
}
for name, c in C.items():
    p = D + "\\" + name
    t = open(p, encoding="utf-8").read()
    a, b = t.index(c["head"]), t.index(c["nxt"])
    sec = t[a:b]
    tend = sec.index("\\end{table*}", sec.index("\\label{tab:main}")) + len("\\end{table*}")
    old = sec[tend:]
    paras = ["\\paragraph{" + x.rstrip() for x in old.split("\\paragraph{")[1:]]
    moved = [x for x in paras if x[len("\\paragraph{"):].startswith(c["keep"])]
    assert len(moved) == 3, (name, len(moved))
    moved = [re.sub(r"\n*% =+\s*$", "", m).rstrip() for m in moved]
    sec = sec[:tend] + "\n\n" + c["new"] + "\n\n% =====================================================================\n"
    t = t[:a] + sec + t[b:]
    k = t.index(c["app_before"])
    app = "\\section{%s}\n\\label{app:setup}\n\n%s\n\n" % (c["app_title"], "\n\n".join(moved))
    t = t[:k] + app + t[k:]
    shutil.copy(p, p + ".bak_r39")
    open(p, "w", encoding="utf-8", newline="").write(t)
    print(name, "ok; old prose words:", len(old.split()), "-> new:", len(c["new"].split()))
