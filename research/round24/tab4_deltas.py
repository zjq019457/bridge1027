"""Table 4: ablation rows show (difference to DedupPack) after each F1; DedupPack row in bold (best method,
ablation rows excluded). Differences use the displayed two-decimal values."""
import shutil
P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
FULL = [40.76, 41.67, 45.18, 46.28]
ROWS = {  # label_en, label_zh, values, dup
    "sent": (r"\ w/o sentence padding", r"\ 去掉句子对齐补全", [40.52, 41.05, 44.75, 45.57], "1.2"),
    "merge": (r"\ w/o merging", r"\ 去掉合并", [39.98, 40.10, 43.32, 44.39], "19.7"),
    "bf": (r"\ w/o backfilling", r"\ 去掉回填", [40.78, 41.24, 44.84, 45.86], "1.3"),
    "doc": (r"\ w/o document order", r"\ 去掉按原文顺序输出", [39.96, 41.01, 45.18, 45.31], "1.3"),
}


def cell(v, f):
    d = round(v - f, 2)
    s = "0.00" if abs(d) < 0.005 else (f"+{d:.2f}" if d > 0 else f"$-${-d:.2f}")
    return f"{v:.2f} ({s})"


def row(label, vals, dup):
    return label + " & " + " & ".join(cell(v, f) for v, f in zip(vals, FULL)) + f" & {dup} \\\\"


def old_row(label, vals, dup):
    return label + " & " + " & ".join(f"{v:.2f}" for v in vals) + f" & {dup} \\\\"


EDITS = {"main.tex": [], "main_zh.tex": []}
for k, (le, lz, vals, dup) in ROWS.items():
    EDITS["main.tex"].append((old_row(le, vals, dup), row(le, vals, dup)))
    EDITS["main_zh.tex"].append((old_row(lz, vals, dup), row(lz, vals, dup)))
bold_old = r"\spk{} & 40.76 & 41.67 & 45.18 & 46.28 & 1.3 \\"
bold_new = r"\spk{} & \textbf{40.76} & \textbf{41.67} & \textbf{45.18} & \textbf{46.28} & 1.3 \\"
EDITS["main.tex"] += [
    (bold_old, bold_new),
    (r"are redundancy-aware variants of chunk packing. Dup.:",
     r"are redundancy-aware variants of chunk packing. Parentheses: difference to \spk{}. Bold: best method (ablation rows excluded). Dup.:"),
    (r"(unchanged on Qwen2.5-7B)", r"(+0.02 on Qwen2.5-7B)"),
]
EDITS["main_zh.tex"] += [
    (bold_old, bold_new),
    (r"是考虑冗余的切块打包变体。重复率：",
     r"是考虑冗余的切块打包变体。括号内为与 \spk{} 的差值。粗体：最好的方法（不含消融行）。重复率："),
    (r"（Qwen2.5-7B 上持平）", r"（Qwen2.5-7B 上 +0.02）"),
]
for f, eds in EDITS.items():
    path = P + "\\" + f
    shutil.copy(path, path + ".bak_r66")
    t = open(path, encoding="utf-8").read()
    for old, new in eds:
        assert t.count(old) == 1, (f, old[:70], t.count(old))
        t = t.replace(old, new)
    open(path, "w", encoding="utf-8").write(t)
    print(f, "ok")
for k, (le, lz, vals, dup) in ROWS.items():
    print(row(le, vals, dup))
