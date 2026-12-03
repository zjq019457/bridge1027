"""Shorten the full-context sentence in Practical implications (the accuracy claim is already in 6.1, related work and the Conclusion)."""
import shutil, sys
P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
EN = [
(r"Against the full context, a 2,048-token \spk{} context with the reranker scores higher on all four models with one sixth of the input, which reduces prefill cost and the per-request KV cache by about the same factor; with Qwen2.5-32B, answering the test set took 6.5 times less GPU time than with the full context.",
 r"The 2,048-token reranker context, which beats the full context, also cuts prefill cost and the per-request KV cache about sixfold; with Qwen2.5-32B, answering the test set took 6.5 times less GPU time than with the full context."),
]
ZH = [
(r"与完整上下文相比，配合重排序器的 2,048 token \spk{} 上下文只用六分之一的输入，就在全部四个模型上高于完整上下文，预填充开销和每个请求的 KV 缓存也大致按同样比例减少；",
 r"配合重排序器的 2,048 token 上下文高于完整上下文，预填充开销和每个请求的 KV 缓存也减少约六倍；"),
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
        shutil.copy(P + "\\" + fname, P + "\\" + fname + ".bak_r82")
        open(P + "\\" + fname, "w", encoding="utf-8").write(t)
        print(fname, "written")
print("all matched" if ok else "fix mismatches first")
