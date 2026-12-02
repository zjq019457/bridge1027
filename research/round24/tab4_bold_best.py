"""Table 4: bold the highest F1 in each column over all rows (ties at two decimals both bold)."""
import shutil
P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
COMMON = [
    (r"\spk{} & \textbf{40.76} & \textbf{41.67} & \textbf{45.18} & \textbf{46.28} & 1.3 \\",
     r"\spk{} & 40.76 & \textbf{41.67} & \textbf{45.18} & \textbf{46.28} & 1.3 \\"),
    (r" & 40.78 (+0.02) & ", r" & \textbf{40.78} (+0.02) & "),
    (r" & 45.18 (0.00) & ", r" & \textbf{45.18} (0.00) & "),
]
EDITS = {
    "main.tex": COMMON + [(r"Bold: best method (ablation rows excluded).", r"Bold: best F1 in each column.")],
    "main_zh.tex": COMMON + [(r"粗体：最好的方法（不含消融行）。", r"粗体：每列最高的 F1。")],
}
for f, eds in EDITS.items():
    path = P + "\\" + f
    shutil.copy(path, path + ".bak_r70")
    t = open(path, encoding="utf-8").read()
    for old, new in eds:
        assert t.count(old) == 1, (f, old[:60], t.count(old))
        t = t.replace(old, new)
    open(path, "w", encoding="utf-8").write(t)
    print(f, "ok")
