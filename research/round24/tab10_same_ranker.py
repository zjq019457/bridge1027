"""Table 10 (tab:scale): compare DedupPack and chunk packing with the same BGE-small ranker (differences of Table 2 cells)."""
import shutil, sys
P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"

ROWS_OLD = ("Qwen2.5-7B & +3.69 & +1.79 & +2.62 \\\\\n"
            "Qwen2.5-14B & +4.17 & +1.98 & +2.21 \\\\\n")
ROWS_NEW = ("Qwen2.5-7B & +2.59 & +1.91 & +2.16 \\\\\n"
            "Qwen2.5-14B & +2.94 & +2.84 & +2.81 \\\\\n")

EN = [
(r"Gain over BGE chunks & 512 & 1,024 & 2,048 \\", r"Gain (same BGE-small ranker) & 512 & 1,024 & 2,048 \\"),
(ROWS_OLD, ROWS_NEW),
(r"Qwen2.5-32B (AWQ) & +3.36 & \textbf{+2.67} & \textbf{+3.07} \\", r"Qwen2.5-32B (AWQ) & +2.82 & \textbf{+3.88} & \textbf{+2.93} \\"),
(r"32B: \spk{} / chunks & 40.88 / 37.52 & 45.07 / 42.40 & 49.15 / 46.08 \\", r"32B: \spk{} / chunks & 40.34 / 37.52 & 46.28 / 42.40 & 49.01 / 46.08 \\"),
(r"\caption{Gain of \spk{} (hybrid ranker) over BGE chunk packing from 7B to 32B parameters;",
 r"\caption{Gain of \spk{} over chunk packing with the same BGE-small ranker, from 7B to 32B parameters;"),
(r"the 32B model scores 49.15 F1 with \spk{} and the hybrid ranker and 50.47 with the reranker,",
 r"the 32B model scores 49.01 F1 with \spk{} and BGE-small and 50.47 with the reranker,"),
]
ZH = [
(r"相对 BGE 切块的提升 & 512 & 1,024 & 2,048 \\", r"提升（同一 BGE-small 排序器） & 512 & 1,024 & 2,048 \\"),
(ROWS_OLD, ROWS_NEW),
(r"Qwen2.5-32B（AWQ） & +3.36 & \textbf{+2.67} & \textbf{+3.07} \\", r"Qwen2.5-32B（AWQ） & +2.82 & \textbf{+3.88} & \textbf{+2.93} \\"),
(r"32B：\spk{} / 切块 & 40.88 / 37.52 & 45.07 / 42.40 & 49.15 / 46.08 \\", r"32B：\spk{} / 切块 & 40.34 / 37.52 & 46.28 / 42.40 & 49.01 / 46.08 \\"),
(r"\caption{从 7B 到 32B 参数，\spk{}（混合排序器）相对 BGE 切块打包的提升；",
 r"\caption{从 7B 到 32B 参数，使用同一 BGE-small 排序器时 \spk{} 相对切块打包的提升；"),
(r"32B 模型配合 \spk{} 在使用混合排序器时得到 49.15 F1", r"32B 模型配合 \spk{} 在使用 BGE-small 排序器时得到 49.01 F1"),
]

texts, ok = {}, True
for fname, edits in (("main.tex", EN), ("main_zh.tex", ZH)):
    t = open(P + "\\" + fname, encoding="utf-8").read()
    for old, new in edits:
        if t.count(old) != 1:
            print("MISMATCH", fname, t.count(old), old[:70]); ok = False; continue
        t = t.replace(old, new)
    texts[fname] = t
if ok and "--apply" in sys.argv:
    for fname, t in texts.items():
        shutil.copy(P + "\\" + fname, P + "\\" + fname + ".bak_r78")
        open(P + "\\" + fname, "w", encoding="utf-8").write(t)
        print(fname, "written")
print("all matched" if ok else "fix mismatches first")
