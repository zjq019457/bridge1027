"""Make room for the two-column Table 3: shorter Table 4 caption, two Discussion sentences that repeat Section 6 removed."""
import re, shutil, sys
D = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
E = {
 "main.tex": dict(
  cap=r"\caption{Trained compressors and \spk{} at an exact budget of 1,024 tokens (macro F1). Model: parameters run at inference besides the reader (for \spk{}, the ranker). Bold: best; underlined: second best.}",
  drop=[" Simpler designs that avoid overlap by construction, such as non-overlapping sentence chunks, recover part of the gain, consistent with this diagnosis; \\spk{} achieves it behind any existing chunking and ranker, without re-indexing.",
        " The benefit is largest in pipelines that pad or expand retrieved units with neighbouring text, such as overlapping chunks, sentence-window retrieval and parent-document retrieval."]),
 "main_zh.tex": dict(
  cap=r"\caption{精确 1,024 token 预算下需要训练的压缩器与 \spk{} 的对比（宏平均 F1）。模型：除阅读模型外推理时运行的模型参数量（对 \spk{} 而言是排序器）。加粗：最好；下划线：第二好。}",
  drop=["从构造上就避免重叠的简单设计（例如互不重叠的句子块）能拿回部分提升，这与我们的诊断一致；而 \\spk{} 可以接在任何现有的切块方式和排序器之后实现这一点，无需重建索引。",
        "收益最大的是对检索单元做邻近补全或扩展的流水线，例如带重叠的切块、句子窗口检索和父文档检索。"]),
}
for name, c in E.items():
    p = D + "\\" + name
    t = open(p, encoding="utf-8").read()
    k = t.index("\\label{tab:trained}"); c0 = t.rindex("\\caption{", 0, k)
    t = t[:c0] + c["cap"] + "\n" + t[k:]
    for s in c["drop"]:
        if t.count(s) != 1: sys.exit(f"{name}: {t.count(s)}x {s[:40]}")
        t = t.replace(s, "")
    shutil.copy(p, p + ".bak_r46")
    open(p, "w", encoding="utf-8", newline="").write(t)
    print(name, "ok")
