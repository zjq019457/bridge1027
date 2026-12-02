"""6.2: one sentence on the two LangChain transformers. Table 4: differences to DedupPack on the baseline and
control rows too."""
import shutil
P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
FULL = [40.76, 41.67, 45.18, 46.28]
ROWS = [("Chunk packing", "切块打包", [38.85, 39.03, 42.34, 42.54], "22.8"),
        ("MMR re-ranking", "MMR 重排序", [40.22, 39.95, 43.21, 43.50], "8.7"),
        ("Skip overlaps", "跳过重叠块", [39.53, 40.26, 44.24, 43.90], "1.2")]


def d(v, f):
    x = round(v - f, 2)
    return "0.00" if abs(x) < 0.005 else (f"+{x:.2f}" if x > 0 else f"$-${-x:.2f}")


def old(label, vals, dup):
    return label + " & " + " & ".join(f"{v:.2f}" for v in vals) + f" & {dup} \\\\"


def new(label, vals, dup):
    return label + " & " + " & ".join(f"{v:.2f} ({d(v, f)})" for v, f in zip(vals, FULL)) + f" & {dup} \\\\"


EDITS = {"main.tex": [], "main_zh.tex": []}
for le, lz, vals, dup in ROWS:
    EDITS["main.tex"].append((old(le, vals, dup), new(le, vals, dup)))
    EDITS["main_zh.tex"].append((old(lz, vals, dup), new(lz, vals, dup)))
EDITS["main.tex"].append((
    r"the waste of Section~\ref{sec:diag}. Provence and RECOMP",
    r"the waste of Section~\ref{sec:diag}. LangChain's two document transformers, which reorder the chunks or drop near-duplicate ones, change chunk packing by at most 0.86 F1 at 1,024 tokens, and \spk{} with the same BGE-small ranker is 1.55 to 3.94 F1 above both on every model. Provence and RECOMP"))
EDITS["main_zh.tex"].append((
    r"正是第~\ref{sec:diag} 节所说的浪费。Provence 和 RECOMP",
    r"正是第~\ref{sec:diag} 节所说的浪费。LangChain 的两个文档变换器（调整切块顺序，或删除几乎重复的切块）在 1,024 token 时对切块打包的改变不超过 0.86 F1，而使用同一 BGE-small 排序器的 \spk{} 在每个模型上都比两者高 1.55 到 3.94 F1。Provence 和 RECOMP"))

for f, eds in EDITS.items():
    path = P + "\\" + f
    shutil.copy(path, path + ".bak_r72")
    t = open(path, encoding="utf-8").read()
    for o, n in eds:
        assert t.count(o) == 1, (f, o[:60], t.count(o))
        t = t.replace(o, n)
    open(path, "w", encoding="utf-8").write(t)
    print(f, "ok")
for le, lz, vals, dup in ROWS:
    print(new(le, vals, dup))
