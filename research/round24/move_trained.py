"""Move Provence and RECOMP out of Table 2 (tab:main), recompute bold/underline, move Table 2 to the start of
the setup section, add an appendix table with both compressors at every budget, and repoint the text.
Applies to main.tex and main_zh.tex; asserts every replacement."""
import re, shutil, sys
D = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
CELL = re.compile(r"\\(?:textbf|underline)\{([^}]*)\}")

L = {
 "main.tex": dict(
   rows=("Provence (BGE + pruning)$^\\dagger$ &", "RECOMP (extractive)$^\\dagger$ &"),
   dagger=" $^\\dagger$Uses a compressor trained with supervision for this purpose (Provence: context pruner; RECOMP: extractive sentence compressor); \\spk{} needs no training. ",
   dagger_new=" Trained compressors are compared in Table~\\ref{tab:trained} (1,024 tokens) and Appendix~\\ref{app:trained} (every budget). ",
   setup="\\label{sec:setup}\n",
   text=[
     ("\\spk{} with the reranker is the best compressed result in 10 of the 12 model--budget columns and second in the other two, and on Llama-3.1-8B at 1,024 tokens it scores above the 30K-token full context (44.13 vs.\\ 43.13).",
      "\\spk{} with the reranker is the best compressed result in every column of Table~\\ref{tab:main}; counting the trained compressors (Appendix~\\ref{app:trained}), it is the best in 10 of the 12 model--budget settings and second in the other two. On Llama-3.1-8B at 1,024 tokens it scores above the 30K-token full context (44.13 vs.\\ 43.13)."),
     ("and at 2,048 tokens all four \\spk{} variants are above it on every model.",
      "and at 2,048 tokens all four \\spk{} variants are above it on every model. Appendix~\\ref{app:trained} lists both compressors at every budget."),
     ("RECOMP is compared at every budget in Table~\\ref{tab:main}.",
      "RECOMP is compared at every budget in Appendix~\\ref{app:trained}."),
   ],
   sec_title="Trained compressors at every budget",
   intro="Table~\\ref{tab:trainedall} gives the two trained compressors of Section~\\ref{sec:external} at every budget on all four models, next to \\spk{} with the reranker.",
   head=("Budget (tokens)", "Qwen2.5-7B", "Llama-3.1-8B", "Qwen2.5-14B", "Qwen2.5-32B"),
   names=("Provence (BGE + pruning)", "RECOMP (extractive)"),
   caption="Trained compressors at every budget (macro F1, 1,150 LongBench QA instances; same prompt wrapper and exact budgets as Table~\\ref{tab:main}). Provence prunes the top 60 BGE chunks with its released DeBERTa-v3-large pruner; RECOMP uses its released extractive compressor trained on HotpotQA. Bold: best in each column.",
 ),
 "main_zh.tex": dict(
   rows=("Provence（BGE + 剪枝）$^\\dagger$ &", "RECOMP（抽取式）$^\\dagger$ &"),
   dagger=" $^\\dagger$使用专门为此有监督训练的压缩模型（Provence 为上下文剪枝模型，RECOMP 为抽取式句子压缩器）；\\spk{} 无需训练。",
   dagger_new=" 需要训练的压缩器见表~\\ref{tab:trained}（1,024 token）和附录~\\ref{app:trained}（每档预算）。",
   setup="\\label{sec:setup}\n",
   text=[
     ("配合重排序器的 \\spk{} 在 12 个模型--预算组合中的 10 个上是最好的压缩结果，在其余 2 个上排第二，在 Llama-3.1-8B 上 1,024 token 时甚至超过了 3 万 token 的完整上下文（44.13 对 43.13）。",
      "配合重排序器的 \\spk{} 在表~\\ref{tab:main} 的每一列中都是最好的压缩结果；若把需要训练的压缩器也算上（附录~\\ref{app:trained}），它在 12 个模型--预算组合中的 10 个上最好，在其余 2 个上排第二。在 Llama-3.1-8B 上 1,024 token 时，它甚至超过了 3 万 token 的完整上下文（44.13 对 43.13）。"),
     ("在 2,048 token 时，全部四个 \\spk{} 变体在每个模型上都高于它。",
      "在 2,048 token 时，全部四个 \\spk{} 变体在每个模型上都高于它。两种压缩器在每档预算下的结果见附录~\\ref{app:trained}。"),
     ("RECOMP 在每档预算下的结果见表~\\ref{tab:main}。",
      "RECOMP 在每档预算下的结果见附录~\\ref{app:trained}。"),
   ],
   sec_title="需要训练的压缩器在每档预算下的结果",
   intro="表~\\ref{tab:trainedall} 给出了第~\\ref{sec:external} 节中两种需要训练的压缩器在全部四个模型、每档预算下的结果，并列出配合重排序器的 \\spk{} 作为对照。",
   head=("预算（token）", "Qwen2.5-7B", "Llama-3.1-8B", "Qwen2.5-14B", "Qwen2.5-32B"),
   names=("Provence（BGE + 剪枝）", "RECOMP（抽取式）"),
   caption="需要训练的压缩器在每档预算下的结果（宏平均 F1，LongBench 1,150 个问答样本；提示模板和精确预算与表~\\ref{tab:main} 相同）。Provence 用其发布的 DeBERTa-v3-large 剪枝器处理 BGE 排名前 60 的切块；RECOMP 使用其发布的、在 HotpotQA 上训练的抽取式压缩器。加粗：每列最好。",
 ),
}


def cells(line):
    label, rest = line.split(" & ", 1)
    vals = [c.strip() for c in rest.rstrip().removesuffix("\\\\").split("&")]
    return label, [CELL.sub(r"\1", v) for v in vals]


def bold_table(rows):
    """rows: list of (label, [12 strings]) -> formatted lines with bold best / underlined second per column"""
    out = [[v for v in r[1]] for r in rows]
    for j in range(12):
        col = [float(r[1][j]) for r in rows]
        top = sorted(set(col), reverse=True)
        for i, v in enumerate(col):
            if v == top[0]: out[i][j] = "\\textbf{%s}" % rows[i][1][j]
            elif len(top) > 1 and v == top[1]: out[i][j] = "\\underline{%s}" % rows[i][1][j]
    return out


for name, c in L.items():
    p = D + "\\" + name
    t = open(p, encoding="utf-8").read()
    # ---------------- Table 2 block
    lab = t.index("\\label{tab:main}")
    b0 = t.rindex("\\begin{table*}", 0, lab); b1 = t.index("\\end{table*}", lab) + len("\\end{table*}")
    block = t[b0:b1]
    lines = block.split("\n")
    pv, rc = [l for l in lines if l.startswith(c["rows"][0])], [l for l in lines if l.startswith(c["rows"][1])]
    assert len(pv) == 1 and len(rc) == 1, name
    trained_rows = [cells(pv[0])[1], cells(rc[0])[1]]
    lines = [l for l in lines if l not in (pv[0], rc[0])]
    # data rows: 12 numeric cells, not the full-context / budget rows
    idx = [i for i, l in enumerate(lines) if l.count("&") == 12 and l.rstrip().endswith("\\\\") and re.search(r"&\s*\\?(textbf|underline)?\{?\d+\.\d\d", l)]
    data = [cells(lines[i]) for i in idx]
    fmt = bold_table(data)
    for i, (label, _), f in zip(idx, data, fmt):
        lines[i] = label + " & " + " & ".join(f) + " \\\\"
    rr = [d for d in data if d[1][9:] == ["44.05", "47.32", "50.47"]]
    assert len(rr) == 1, "reranker row"
    rr_label, rr_vals = rr[0]
    block = "\n".join(lines)
    assert block.count(c["dagger"]) == 1, name + " dagger"
    block = block.replace(c["dagger"], c["dagger_new"])
    # ---------------- move Table 2 to the start of the setup section
    t = t[:b0] + t[b1:]
    t = re.sub(r"\n{3,}", "\n\n", t)
    assert t.count(c["setup"]) == 1
    t = t.replace(c["setup"], c["setup"] + block + "\n\n")
    # ---------------- text
    for old, new in c["text"]:
        if t.count(old) != 1: sys.exit(f"{name}: {t.count(old)}x {old[:60]}")
        t = t.replace(old, new)
    # ---------------- appendix table
    rows3 = [(c["names"][0], trained_rows[0]), (c["names"][1], trained_rows[1]), (rr_label, rr_vals)]
    f3 = []
    for j in range(12):
        col = [float(r[1][j]) for r in rows3]
        f3.append(max(col))
    body = "\n".join(n + " & " + " & ".join(("\\textbf{%s}" % v) if float(v) == f3[j] else v for j, v in enumerate(vals)) + " \\\\"
                     for n, vals in rows3)
    h = c["head"]
    app = ("\\section{%s}\n\\label{app:trained}\n\n%s\n\n\\begin{table*}[t]\n\\centering\n\\small\n\\setlength{\\tabcolsep}{3pt}\n"
           "\\resizebox{\\textwidth}{!}{%%\n\\begin{tabular}{l ccc ccc ccc ccc}\n\\toprule\n"
           "& \\multicolumn{3}{c}{%s} & \\multicolumn{3}{c}{%s} & \\multicolumn{3}{c}{%s} & \\multicolumn{3}{c}{%s} \\\\\n"
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-13}\n"
           "%s & 512 & 1,024 & 2,048 & 512 & 1,024 & 2,048 & 512 & 1,024 & 2,048 & 512 & 1,024 & 2,048 \\\\\n\\midrule\n%s\n\\bottomrule\n"
           "\\end{tabular}}\n\\caption{%s}\n\\label{tab:trainedall}\n\\end{table*}\n\n") % (
        c["sec_title"], c["intro"], h[1], h[2], h[3], h[4], h[0], body, c["caption"])
    k = t.index("\\label{app:pertask}")
    s0 = t.rindex("\\section", 0, k)
    t = t[:s0] + app + t[s0:]
    shutil.copy(p, p + ".bak_r37")
    open(p, "w", encoding="utf-8", newline="").write(t)
    print(name, "ok | data rows:", len(data), "| reranker row label:", rr_label)
    for (label, _), f in zip(data, fmt):
        marks = [("B" if x.startswith("\\textbf") else "u" if x.startswith("\\underline") else ".") for x in f]
        if any(m != "." for m in marks):
            print(f"   {label[:34]:34} {''.join(marks)}")
