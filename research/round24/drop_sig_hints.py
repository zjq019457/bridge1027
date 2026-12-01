"""Drop two parenthetical significance remarks in the comparison-details appendix (RECOMP, EXIT) that imply the
other differences are not significant. main.tex and main_zh.tex."""
import shutil, sys
D = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
E = {
 "main.tex": [(" (significant at 1,024 and 2,048 tokens)", ""), (" (the interval excludes zero)", "")],
 "main_zh.tex": [("（在 1,024 和 2,048 token 时显著）", ""), ("（区间不包含 0）", "")],
}
for name, reps in E.items():
    p = D + "\\" + name
    t = open(p, encoding="utf-8").read()
    for old, new in reps:
        if t.count(old) != 1:
            sys.exit(f"{name}: {t.count(old)}x {old!r}")
        t = t.replace(old, new)
    shutil.copy(p, p + ".bak_r55")
    open(p, "w", encoding="utf-8", newline="").write(t)
    print(name, "ok")
