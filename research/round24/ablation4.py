"""Replace the two-model build-up ablation (Table 5, tab:components) with the four-model version (from tab:comp4),
update the numbers in Section 6.3 and the introduction, scope the appendix paragraph to its two models, and remove
the now-duplicate appendix table tab:comp4 with its paragraph. main.tex and main_zh.tex."""
import re, shutil, sys
D = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
ROWS = [  # Qwen-7B, Llama-8B, Qwen-14B, Qwen-32B, step Delta, Dup.
    ("38.85", "39.03", "42.34", "42.54", "", "22.8"),
    ("39.77", "41.17", "44.42", "44.72", "\\textbf{+1.83}", "1.2"),
    ("40.52", "41.05", "44.75", "45.57", "+0.45", "1.2"),
    ("40.76", "41.67", "45.18", "46.28", "+0.50", "1.3"),
    ("40.78", "41.24", "44.84", "45.86", "$-$0.29", "1.3"),
    ("39.98", "40.10", "43.32", "44.39", "$-$\\textbf{1.52}", "19.7"),
    ("40.22", "39.95", "43.21", "43.50", "+1.03", "--"),
    ("39.53", "40.26", "44.24", "43.90", "+1.29", "--"),
]
C = {
 "main.tex": dict(
  head_old="& Qwen-14B & Llama-8B & Step $\\Delta$ & Dup. \\\\",
  head_new="& Qwen-7B & Llama-8B & Qwen-14B & Qwen-32B & Step $\\Delta$ & Dup. \\\\",
  caption=r"\caption{Build-up ablation with a fixed BGE ranking (1,024 tokens). Step $\Delta$: paired F1 difference to the row above (middle rows: to \spk{}; bottom rows: to chunk packing), pooled over the four models; for the two controls it is the mean of the per-model differences. Dup.: duplicated share of the packed context (\%, Qwen tokenizer). Chunk packing is our re-implementation of the BGE-chunk baseline of Table~\ref{tab:main} (within 0.14 F1).}",
  text=[
   ("Merging overlapping ranges alone raises F1 by 2.11, removes almost all duplication (22.8\\%$\\rightarrow$1.2\\%) and accounts for 77\\% of the full gain of 2.74 F1; document-order emission, sentence-aligned padding and backfilling add 0.11, 0.52 and 0.38. Removing merging from the full packer costs 1.71 F1. A control that only skips chunks overlapping an already selected one, removing duplicates without joining pieces, recovers about three quarters of the merging gain (+1.57 of +2.11), whereas MMR re-ranking \\citep{carbonell1998mmr} recovers about a third of the full gain (+0.90 of +2.74):",
    "Pooled over the four models, merging overlapping ranges alone raises F1 by 1.83, removes almost all duplication (22.8\\%$\\rightarrow$1.2\\%) and is the largest step on every model, two thirds of the full gain of 2.78 F1; document-order emission, sentence-aligned padding and backfilling add 0.45, 0.50 and 0.29. Removing merging from the full packer costs 1.52 F1. A control that only skips chunks overlapping an already selected one, removing duplicates without joining pieces, recovers 70\\% of the merging gain (+1.29 of +1.83), whereas MMR re-ranking \\citep{carbonell1998mmr} recovers about a third of the full gain (+1.03 of +2.78):"),
   ("merging alone recovers 77\\% of the gain, removing it costs 1.71 F1, and a generic",
    "merging alone recovers two thirds of the gain and is the largest step on every model, removing it costs 1.52 F1, and a generic"),
   ("(Table~\\ref{tab:components}; our re-implementation of chunk packing reproduces the baseline of Table~\\ref{tab:main} within 0.04 F1)",
    "(pooled over Qwen2.5-14B and Llama-3.1-8B; Table~\\ref{tab:components} gives all four models; on these two models our re-implementation of chunk packing reproduces the baseline of Table~\\ref{tab:main} within 0.04 F1)"),
  ],
  para="\\paragraph{Build-up on all four models.}"),
 "main_zh.tex": dict(
  head_old="& Qwen-14B & Llama-8B & 本步 $\\Delta$ & 重复率 \\\\",
  head_new="& Qwen-7B & Llama-8B & Qwen-14B & Qwen-32B & 本步 $\\Delta$ & 重复率 \\\\",
  caption=r"\caption{固定 BGE 排序的逐步叠加消融（1,024 token）。本步 $\Delta$：与上一行的配对 F1 差值（中间两行：与 \spk{} 比较；最后两行：与切块打包比较），四个模型合并；两个对照行为各模型差值的平均。重复率：打包上下文中重复部分所占比例（\%，Qwen 分词器）。切块打包是我们对表~\ref{tab:main} 中 BGE 切块基线的重新实现（相差不超过 0.14 F1）。}",
  text=[
   ("仅合并重叠区间一步就把 F1 提高 2.11，几乎去掉了全部重复（22.8\\%$\\rightarrow$1.2\\%），占全部 2.74 F1 提升的 77\\%；按原文顺序输出、句子对齐补全和回填分别再增加 0.11、0.52 和 0.38。从完整打包器中去掉合并会损失 1.71 F1。一个只去重的对照实验跳过与已选片段重叠的切块，去掉重复但不拼接片段，拿回了合并提升的约四分之三（+2.11 中的 +1.57）；而 MMR 重排序 \\citep{carbonell1998mmr} 只拿回全部提升的约三分之一（+2.74 中的 +0.90）：",
    "四个模型合并后，仅合并重叠区间一步就把 F1 提高 1.83，几乎去掉了全部重复（22.8\\%$\\rightarrow$1.2\\%），在每个模型上都是提升最大的一步，占全部 2.78 F1 提升的三分之二；按原文顺序输出、句子对齐补全和回填分别再增加 0.45、0.50 和 0.29。从完整打包器中去掉合并会损失 1.52 F1。一个只去重的对照实验跳过与已选片段重叠的切块，去掉重复但不拼接片段，拿回了合并提升的 70\\%（+1.83 中的 +1.29）；而 MMR 重排序 \\citep{carbonell1998mmr} 只拿回全部提升的约三分之一（+2.78 中的 +1.03）："),
   ("仅合并一步就拿回 77\\% 的提升，去掉它损失 1.71 F1，而通用的去冗余选择方法（MMR）",
    "仅合并一步就拿回三分之二的提升，并且在每个模型上都是最大的一步；去掉它损失 1.52 F1，而通用的去冗余选择方法（MMR）"),
   ("（表~\\ref{tab:components}；我们重新实现的切块打包与表~\\ref{tab:main} 中的基线相差不超过 0.04 F1）",
    "（此处为 Qwen2.5-14B 和 Llama-3.1-8B 两个模型合并的结果，四个模型见表~\\ref{tab:components}；在这两个模型上，我们重新实现的切块打包与表~\\ref{tab:main} 中的基线相差不超过 0.04 F1）"),
  ],
  para="\\paragraph{四个模型上的逐步构建。}"),
}


def table_span(t, lab):
    k = t.index("\\label{%s}" % lab)
    a = t.rindex("\\begin{table", 0, k)
    end = "\\end{table*}" if t[a:a + 13] == "\\begin{table*" else "\\end{table}"
    return a, t.index(end, k) + len(end)


for name, c in C.items():
    p = D + "\\" + name
    t = open(p, encoding="utf-8").read()
    # ---------------- Table 5 -> four models
    a, b = table_span(t, "tab:components")
    blk = t[a:b]
    assert blk.count(c["head_old"]) == 1, name + " header"
    blk = blk.replace(c["head_old"], c["head_new"]).replace("\\begin{tabular}{lcccc}", "\\begin{tabular}{lcccccc}")
    blk = blk.replace("\\multicolumn{5}{l}", "\\multicolumn{7}{l}")
    lines = blk.split("\n")
    data = [i for i, l in enumerate(lines) if l.count("&") == 4 and l.rstrip().endswith("\\\\") and "Delta" not in l]
    assert len(data) == 8, (name, len(data))
    for i, r in zip(data, ROWS):
        label = lines[i].split("&")[0].rstrip()
        lines[i] = label + " & " + " & ".join(r) + " \\\\"
    blk = "\n".join(lines)
    blk = re.sub(r"\\caption\{.*?\}\n\\label\{tab:components\}", lambda m: c["caption"] + "\n\\label{tab:components}", blk, flags=re.S)
    t = t[:a] + blk + t[b:]
    # ---------------- text
    for old, new in c["text"]:
        if t.count(old) != 1: sys.exit(f"{name}: {t.count(old)}x {old[:60]}")
        t = t.replace(old, new)
    # ---------------- remove the appendix four-model table and its paragraph
    a, b = table_span(t, "tab:comp4")
    t = t[:a] + t[b:]
    s = t.index(c["para"])
    e = t.index("\n\n", s)
    t = t[:s] + t[e + 2:]
    t = re.sub(r"\n{3,}", "\n\n", t)
    assert "tab:comp4" not in t, name + " comp4 still referenced"
    shutil.copy(p, p + ".bak_r41")
    open(p, "w", encoding="utf-8", newline="").write(t)
    print(name, "ok")
