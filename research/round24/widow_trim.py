"""Trim three widow lines in the English body to leave slack before the end of page 8; mirror the one wording change in Chinese."""
import shutil, sys
P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
EN = [
(r"which is why its gain adds to that of a better ranker (Section~\ref{sec:agnostic}); the share of the budget lost to the per-chunk cost",
 r"so its gain adds to that of a better ranker (Section~\ref{sec:agnostic}); the budget share lost to the per-chunk cost"),
(r"padded ranges are therefore never longer than the fixed window",
 r"padded ranges are thus never longer than a fixed window"),
(r"Packing non-overlapping sentence-aligned chunks, which avoids duplication by construction, recovers part of the gain, as the diagnosis predicts; at 1,024 and 2,048 tokens, \spk{} with the same ranker is higher on every model (by 0.31 to 2.21 F1).",
 r"Packing non-overlapping sentence-aligned chunks, which avoids duplication, recovers part of the gain, as the diagnosis predicts; at 1,024 and 2,048 tokens, \spk{} with the same ranker leads on every model, by 0.31--2.21 F1."),
]
ZH = [
(r"把不重叠的句子对齐切块打包，从构造上就避免了重复，能拿回一部分提升",
 r"把不重叠的句子对齐切块打包可以避免重复，能拿回一部分提升"),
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
        shutil.copy(P + "\\" + fname, P + "\\" + fname + ".bak_r81")
        open(P + "\\" + fname, "w", encoding="utf-8").write(t)
        print(fname, "written")
print("all matched" if ok else "fix mismatches first")
