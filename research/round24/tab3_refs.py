import shutil, sys
D = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
E = {
 "main.tex": [
  ("by 2.30, 3.19 and 3.63 F1 pooled at the three budgets (Table~\\ref{tab:sig}).", "by 2.30, 3.19 and 3.63 F1 pooled at the three budgets (per model in Table~\\ref{tab:sig})."),
  ("improves F1 by +2.81, +2.83 and +2.66 at the three budgets (Table~\\ref{tab:sig}).", "improves F1 by +2.81, +2.83 and +2.66 at the three budgets, pooled over the four models (per model in Table~\\ref{tab:sig})."),
  ("over the top 100 BGE spans; Table~\\ref{tab:sig})", "over the top 100 BGE spans; per model in Table~\\ref{tab:sig})"),
 ],
 "main_zh.tex": [
  ("三档预算下合并后分别高 2.30、3.19 和 3.63 F1（表~\\ref{tab:sig}）", "三档预算下合并后分别高 2.30、3.19 和 3.63 F1（各模型结果见表~\\ref{tab:sig}）"),
  ("更换打包器在三档预算下分别提升 +2.81、+2.83 和 +2.66 F1（表~\\ref{tab:sig}）", "四个模型合并后，更换打包器在三档预算下分别提升 +2.81、+2.83 和 +2.66 F1（各模型结果见表~\\ref{tab:sig}）"),
  ("时高 1.85（表~\\ref{tab:sig}）", "时高 1.85（各模型结果见表~\\ref{tab:sig}）"),
 ],
}
for name, pairs in E.items():
    p = D + "\\" + name
    t = open(p, encoding="utf-8").read()
    for old, new in pairs:
        if t.count(old) != 1: sys.exit(f"{name}: {t.count(old)}x {old[:50]}")
        t = t.replace(old, new)
    open(p, "w", encoding="utf-8", newline="").write(t)
    print(name, "ok")
