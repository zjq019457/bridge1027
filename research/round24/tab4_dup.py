"""Fill the two missing Dup. cells of Table 4 (MMR re-ranking 8.7, skip overlaps 1.2; computed by dup_controls.py /
dup_serial.py with the metric that reproduces every other Dup. value) and add the MMR duplication to Section 6.3."""
import shutil, sys
D = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
E = {
 "main.tex": [
  (r"MMR re-ranking & 40.22 & 39.95 & 43.21 & 43.50 & +1.03 & -- \\", r"MMR re-ranking & 40.22 & 39.95 & 43.21 & 43.50 & +1.03 & 8.7 \\"),
  (r"Skip overlaps & 39.53 & 40.26 & 44.24 & 43.90 & +1.29 & -- \\", r"Skip overlaps & 39.53 & 40.26 & 44.24 & 43.90 & +1.29 & 1.2 \\"),
  (r"recovers about a third of the full gain (+1.03 of +2.78): penalising",
   r"recovers about a third of the full gain (+1.03 of +2.78) and still leaves 8.7\% of the context duplicated: penalising"),
 ],
 "main_zh.tex": [
  (r"MMR 重排序 & 40.22 & 39.95 & 43.21 & 43.50 & +1.03 & -- \\", r"MMR 重排序 & 40.22 & 39.95 & 43.21 & 43.50 & +1.03 & 8.7 \\"),
  (r"跳过重叠块 & 39.53 & 40.26 & 44.24 & 43.90 & +1.29 & -- \\", r"跳过重叠块 & 39.53 & 40.26 & 44.24 & 43.90 & +1.29 & 1.2 \\"),
  (r"只拿回全部提升的约三分之一（+2.78 中的 +1.03）：",
   r"只拿回全部提升的约三分之一（+2.78 中的 +1.03），上下文中仍有 8.7\% 是重复的："),
 ],
}
for name, reps in E.items():
    p = D + "\\" + name
    t = open(p, encoding="utf-8").read()
    for old, new in reps:
        if t.count(old) != 1:
            sys.exit(f"{name}: {t.count(old)}x {old[:50]!r}")
        t = t.replace(old, new)
    shutil.copy(p, p + ".bak_r54")
    open(p, "w", encoding="utf-8", newline="").write(t)
    print(name, "ok")
