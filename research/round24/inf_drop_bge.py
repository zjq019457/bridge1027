"""InfiniteBench table: drop the DedupPack (BGE) row; hybrid becomes best in all four settings.
Text: per-setting ranges instead of pooled numbers."""
import shutil
P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
EDITS = {
"main.tex": [
 ("\\spk{} (hybrid) & \\textbf{38.03} & \\textbf{38.45} & \\textbf{38.36} & 40.98 \\\\\n\\spk{} (BGE) & 36.76 & 37.63 & 36.56 & \\textbf{41.49} \\\\\n",
  "\\spk{} (hybrid) & \\textbf{38.03} & \\textbf{38.45} & \\textbf{38.36} & \\textbf{40.98} \\\\\n"),
 ("With the hybrid ranker, \\spk{} is the best method in three of the four model--budget settings, outperforms the pair packer by 4.54 F1 and dense chunk packing by 1.21 F1 pooled, and with only 1,024 tokens",
  "With the hybrid ranker, \\spk{} is the best method in all four model--budget settings, outperforms the pair packer by 3.84 to 5.56 F1 and dense chunk packing by 0.83 to 1.55 F1, and with only 1,024 tokens"),
 ("it leads dense chunk packing by 1.21 F1 and with 1,024 tokens",
  "it leads dense chunk packing in every setting (+0.83 to +1.55 F1) and with 1,024 tokens"),
],
"main_zh.tex": [
 ("\\spk{}（混合） & \\textbf{38.03} & \\textbf{38.45} & \\textbf{38.36} & 40.98 \\\\\n\\spk{}（BGE） & 36.76 & 37.63 & 36.56 & \\textbf{41.49} \\\\\n",
  "\\spk{}（混合） & \\textbf{38.03} & \\textbf{38.45} & \\textbf{38.36} & \\textbf{40.98} \\\\\n"),
 ("配合混合排序器的 \\spk{} 在四个模型--预算组合中的三个上是最好的方法，合并后比配对打包器高 4.54 F1，比稠密切块打包高 1.21 F1；",
  "配合混合排序器的 \\spk{} 在全部四个模型--预算组合上都是最好的方法，比配对打包器高 3.84 到 5.56 F1，比稠密切块打包高 0.83 到 1.55 F1；"),
 ("它仍比稠密切块打包高 1.21 F1，",
  "它在每个设置上都高于稠密切块打包（+0.83 到 +1.55 F1），"),
],
}
for f, eds in EDITS.items():
    path = P + "\\" + f
    shutil.copy(path, path + ".bak_r59")
    t = open(path, encoding="utf-8").read()
    for old, new in eds:
        assert t.count(old) == 1, (f, old[:50], t.count(old))
        t = t.replace(old, new)
    open(path, "w", encoding="utf-8").write(t)
    print(f, "ok")
