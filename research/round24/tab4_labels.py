"""Single-column Table 4 (tab:components) at a readable size: shorter row labels and two-line model headers,
so the resized table prints at about the size of Table 3. Numbers unchanged. main.tex and main_zh.tex."""
import shutil, sys
D = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
HEAD = r"\shortstack{Qwen\\7B} & \shortstack{Llama\\8B} & \shortstack{Qwen\\14B} & \shortstack{Qwen\\32B}"
E = {
 "main.tex": [
  (r"Packer (BGE ranking, 1,024 tokens) & Qwen-7B & Llama-8B & Qwen-14B & Qwen-32B & Step $\Delta$ & Dup. \\",
   r"1,024 tokens & " + HEAD + r" & \shortstack{Step\\$\Delta$} & Dup. \\"),
  (r"\ + merge overlapping ranges &", r"\ + merge overlaps &"),
  (r"\ + document-order emission &", r"\ + document order &"),
  (r"\ + sentence-aligned padding (= \spk{}) &", r"\ + sentence padding (= \spk{}) &"),
  (r"\spk{} without backfilling &", r"\spk{} w/o backfilling &"),
  (r"\spk{} without merging &", r"\spk{} w/o merging &"),
  (r"MMR re-ranking + chunk packing &", r"MMR + chunk packing &"),
  (r"Skip overlapping chunks (no merging) &", r"Skip overlapping chunks &"),
 ],
 "main_zh.tex": [
  (r"打包器（BGE 排序，1,024 token） & Qwen-7B & Llama-8B & Qwen-14B & Qwen-32B & 本步 $\Delta$ & 重复率 \\",
   r"1,024 token & " + HEAD + r" & \shortstack{本步\\$\Delta$} & 重复率 \\"),
 ],
}
for name, reps in E.items():
    p = D + "\\" + name
    t = open(p, encoding="utf-8").read()
    k = t.index("\\label{tab:components}")
    a = t.rindex("\\begin{table}[t]", 0, k)
    blk = t[a:k]
    for old, new in reps:
        if blk.count(old) != 1:
            sys.exit(f"{name}: {blk.count(old)}x {old[:40]!r}")
        blk = blk.replace(old, new)
    shutil.copy(p, p + ".bak_r51")
    open(p, "w", encoding="utf-8", newline="").write(t[:a] + blk + t[k:])
    print(name, "ok")
