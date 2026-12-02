"""Table 4: four leave-one-out rows in Figure 2 order (sentence padding, merging, backfilling, document order).
Caption drops the 'all rows skip' sentence (no longer true for w/o backfilling). 6.3 text gains the backfilling clause."""
import shutil
P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
EDITS = {
"main.tex": [
 ("\\ w/o merging & 39.98 & 40.10 & 43.32 & 44.39 & 19.7 \\\\\n\\ w/o sentence padding & 40.52 & 41.05 & 44.75 & 45.57 & 1.2 \\\\\n\\ w/o document order & 39.96 & 41.01 & 45.18 & 45.31 & 1.3 \\\\\n",
  "\\ w/o sentence padding & 40.52 & 41.05 & 44.75 & 45.57 & 1.2 \\\\\n\\ w/o merging & 39.98 & 40.10 & 43.32 & 44.39 & 19.7 \\\\\n\\ w/o backfilling & 40.78 & 41.24 & 44.84 & 45.86 & 1.3 \\\\\n\\ w/o document order & 39.96 & 41.01 & 45.18 & 45.31 & 1.3 \\\\\n"),
 (r" All rows admit spans under the exact budget and skip those that do not fit.", ""),
 (r"removing sentence-aligned padding lowers it by 0.24 to 0.71 on every model, and emitting the merged passages in rank order rather than document order lowers it by 0.66 to 0.97 on three models and leaves it unchanged on Qwen2.5-14B.",
  r"removing sentence-aligned padding lowers it by 0.24 to 0.71 on every model. Emitting the merged passages in rank order rather than document order lowers it by 0.66 to 0.97 on three models (unchanged on Qwen2.5-14B), and stopping at the first span that does not fit instead of backfilling lowers it by 0.34 to 0.43 on three models (unchanged on Qwen2.5-7B)."),
],
"main_zh.tex": [
 ("\\ 去掉合并 & 39.98 & 40.10 & 43.32 & 44.39 & 19.7 \\\\\n\\ 去掉句子对齐补全 & 40.52 & 41.05 & 44.75 & 45.57 & 1.2 \\\\\n\\ 去掉按原文顺序输出 & 39.96 & 41.01 & 45.18 & 45.31 & 1.3 \\\\\n",
  "\\ 去掉句子对齐补全 & 40.52 & 41.05 & 44.75 & 45.57 & 1.2 \\\\\n\\ 去掉合并 & 39.98 & 40.10 & 43.32 & 44.39 & 19.7 \\\\\n\\ 去掉回填 & 40.78 & 41.24 & 44.84 & 45.86 & 1.3 \\\\\n\\ 去掉按原文顺序输出 & 39.96 & 41.01 & 45.18 & 45.31 & 1.3 \\\\\n"),
 (r"所有行都按精确预算纳入片段，放不下的跳过。", ""),
 (r"去掉句子对齐补全会在每个模型上降低 0.24 到 0.71 F1；把合并后的段落按排名顺序而不是原文顺序输出，会在三个模型上降低 0.66 到 0.97 F1，在 Qwen2.5-14B 上持平。",
  r"去掉句子对齐补全会在每个模型上降低 0.24 到 0.71 F1。把合并后的段落按排名顺序而不是原文顺序输出，会在三个模型上降低 0.66 到 0.97 F1（Qwen2.5-14B 上持平）；不回填、遇到第一个放不下的片段就停止，会在三个模型上降低 0.34 到 0.43 F1（Qwen2.5-7B 上持平）。"),
],
}
for f, eds in EDITS.items():
    path = P + "\\" + f
    shutil.copy(path, path + ".bak_r65")
    t = open(path, encoding="utf-8").read()
    for old, new in eds:
        assert t.count(old) == 1, (f, old[:60], t.count(old))
        t = t.replace(old, new)
    open(path, "w", encoding="utf-8").write(t)
    print(f, "ok")
