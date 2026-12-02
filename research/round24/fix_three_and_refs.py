"""(1) One chunk-packing baseline: Table 4 and the merging-at-other-budgets paragraph use Table 2's numbers.
(2) 6.1: precise lexical-ranker wording. (3) 6.2: sentence-chunk comparison scoped to 1,024/2,048 tokens.
(4) Bala citation: singular verb, no 'concurrently', wording matched to the abstract.
(5) references.bib: published versions, corrected authors/titles, protected capitals, one arXiv format."""
import re, shutil
P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"

EN = [
    (r"Chunk packing & 38.85 ($-$1.91) & 39.03 ($-$2.64) & 42.34 ($-$2.84) & 42.54 ($-$3.74) & 22.8 \\",
     r"Chunk packing & 38.85 ($-$1.91) & 38.99 ($-$2.68) & 42.34 ($-$2.84) & 42.40 ($-$3.88) & 22.8 \\"),
    (r" Chunk packing re-implements the baseline of Table~\ref{tab:main}.}", r" Chunk packing is the BGE-small baseline of Table~\ref{tab:main}.}"),
    (r"outperforms chunk packing on every model, by 1.67 to 3.03 F1,", r"outperforms chunk packing on every model, by 1.67 to 3.17 F1,"),
    (r"raises F1 over chunk packing by 1.67 to 3.03 on every model,", r"raises F1 over chunk packing by 1.67 to 3.17 on every model,"),
    (r"merging alone raises F1 from 36.33 to 37.96", r"merging alone raises F1 from 36.27 to 37.96"),
    (r"and from 40.81 to 42.66 at 2,048 tokens.", r"and from 40.85 to 42.66 at 2,048 tokens."),
    (r"The gain holds for lexical, dense, hybrid and cross-encoder rankers (Appendix~\ref{app:rankers}) and adds to the gain from a better ranker:",
     r"The gain holds for dense, hybrid and cross-encoder rankers, and even with a purely lexical ranker \spk{} outperforms dense chunk packing on every model tested (Appendix~\ref{app:rankers}); it adds to the gain from a better ranker:"),
    (r"\spk{} with the same ranker remains 1.7 F1 higher.",
     r"at 1,024 and 2,048 tokens, \spk{} with the same ranker is higher on every model (by 0.31 to 2.21 F1)."),
    (r"Concurrently, \citet{bala2026recall} show that whether the answer survives packing predicts accuracy better than retrieval recall, and select short snippets",
     r"\citet{bala2026recall} shows that whether the gold answer survives packing explains accuracy beyond retrieval recall, and selects short snippets"),
]
ZH = [
    (r"切块打包 & 38.85 ($-$1.91) & 39.03 ($-$2.64) & 42.34 ($-$2.84) & 42.54 ($-$3.74) & 22.8 \\",
     r"切块打包 & 38.85 ($-$1.91) & 38.99 ($-$2.68) & 42.34 ($-$2.84) & 42.40 ($-$3.88) & 22.8 \\"),
    (r"切块打包是对表~\ref{tab:main} 基线的重新实现。", r"切块打包即表~\ref{tab:main} 中的 BGE-small 基线。"),
    (r"也在每个模型上比切块打包高 1.67 到 3.03 F1，并几乎", r"也在每个模型上比切块打包高 1.67 到 3.17 F1，并几乎"),
    (r"也在每个模型上比切块打包高 1.67 到 3.03 F1，大于", r"也在每个模型上比切块打包高 1.67 到 3.17 F1，大于"),
    (r"把 F1 从 36.33 提高到 37.96", r"把 F1 从 36.27 提高到 37.96"),
    (r"从 40.81 提高到 42.66", r"从 40.85 提高到 42.66"),
    (r"这一提升在词法、稠密、混合和交叉编码排序器上都成立（附录~\ref{app:rankers}），并能与更好的排序器叠加：",
     r"这一提升在稠密、混合和交叉编码排序器上都成立；即使只用纯词法排序器，\spk{} 在测试的每个模型上也高于稠密切块打包（附录~\ref{app:rankers}）。它还能与更好的排序器叠加："),
    (r"使用相同排序器的 \spk{} 仍高 1.7 F1。",
     r"在 1,024 和 2,048 token 时，使用相同排序器的 \spk{} 在每个模型上都更高（0.31 到 2.21 F1）。"),
    (r"同期工作 \citet{bala2026recall} 指出，答案能否保留到打包后的上下文中，比检索召回更能预测准确率，并在",
     r"\citet{bala2026recall} 指出，标准答案能否保留到打包后的上下文中，在检索召回之外还能解释准确率，并在"),
]

BIB = {
"bai2023longbench": r"""@inproceedings{bai2023longbench,
  title={{LongBench}: A Bilingual, Multitask Benchmark for Long Context Understanding},
  author={Bai, Yushi and Lv, Xin and Zhang, Jiajie and Lyu, Hongchang and Tang, Jiankai and Huang, Zhidian and Du, Zhengxiao and Liu, Xiao and Zeng, Aohan and Hou, Lei and Dong, Yuxiao and Tang, Jie and Li, Juanzi},
  booktitle={Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages={3119--3137},
  year={2024}
}""",
"jiang2023llmlingua": r"""@inproceedings{jiang2023llmlingua,
  title={{LLMLingua}: Compressing Prompts for Accelerated Inference of Large Language Models},
  author={Jiang, Huiqiang and Wu, Qianhui and Lin, Chin-Yew and Yang, Yuqing and Qiu, Lili},
  booktitle={Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing},
  pages={13358--13376},
  year={2023}
}""",
"jiang2024longllmlingua": r"""@inproceedings{jiang2024longllmlingua,
  title={{LongLLMLingua}: Accelerating and Enhancing {LLMs} in Long Context Scenarios via Prompt Compression},
  author={Jiang, Huiqiang and Wu, Qianhui and Luo, Xufang and Li, Dongsheng and Lin, Chin-Yew and Yang, Yuqing and Qiu, Lili},
  booktitle={Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages={1658--1677},
  year={2024}
}""",
"li2023selectivecontext": r"""@inproceedings{li2023selectivecontext,
  title={Compressing Context to Enhance Inference Efficiency of Large Language Models},
  author={Li, Yucheng and Dong, Bo and Guerin, Frank and Lin, Chenghua},
  booktitle={Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing},
  pages={6342--6353},
  year={2023}
}""",
}
# field-level fixes inside existing entries: (key, old, new)
FIELD = [
    ("zhang2024infinitebench", "year = {2024}", "pages = {15262--15277},\n  year = {2024}"),
    ("eibich2024aragog", r"Mato{\v{s}}", r"Matou{\v{s}}"),
    ("robertson2009probabilistic", "BM25 and Beyond", "{BM25} and Beyond"),
    ("zhang2023h2o", "title={H2O:", "title={{H2O}:"),
    ("li2024snapkv", "title={SnapKV: LLM Knows", "title={{SnapKV}: {LLM} Knows"),
    ("liu2024kivi", "title={KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache}", "title={{KIVI}: A Tuning-Free Asymmetric 2bit Quantization for {KV} Cache}"),
    ("xu2023recomp", "title={RECOMP: Improving Retrieval-Augmented LMs", "title={{RECOMP}: Improving Retrieval-Augmented {LMs}"),
    ("xiao2023cpack", "title={C-Pack:", "title={{C-Pack}:"),
]
ARXIV_MISC = ["sundar2026overlap", "bytedup2026", "eibich2024aragog", "lim2025macrag", "nainwani2025search", "rastogi2026qasc", "bala2026recall"]


def entry_span(b, key):
    m = re.search(r"@\w+\s*\{\s*" + re.escape(key) + r"\s*,", b)
    assert m, key
    depth, i = 0, b.index("{", m.start())
    while True:
        if b[i] == "{": depth += 1
        elif b[i] == "}":
            depth -= 1
            if depth == 0: return m.start(), i + 1
        i += 1


for f, eds in (("main.tex", EN), ("main_zh.tex", ZH)):
    path = P + "\\" + f
    shutil.copy(path, path + ".bak_r73")
    t = open(path, encoding="utf-8").read()
    for old, new in eds:
        assert t.count(old) == 1, (f, old[:60], t.count(old))
        t = t.replace(old, new)
    open(path, "w", encoding="utf-8").write(t)
    print(f, "ok")

bp = P + r"\references.bib"
shutil.copy(bp, bp + ".bak_r73")
b = open(bp, encoding="utf-8").read()
for key, ent in BIB.items():
    s, e = entry_span(b, key); b = b[:s] + ent + b[e:]
for key, old, new in FIELD:
    s, e = entry_span(b, key); body = b[s:e]
    assert body.count(old) == 1, (key, old, body[:200]); b = b[:s] + body.replace(old, new) + b[e:]
for key in ARXIV_MISC:
    s, e = entry_span(b, key); body = b[s:e]
    m = re.search(r"howpublished\s*=\s*\{arXiv:([0-9.]+)\}", body); assert m, key
    body = re.sub(r"^@misc", "@article", body)
    body = body.replace(m.group(0), "journal = {arXiv preprint arXiv:" + m.group(1) + "}")
    b = b[:s] + body + b[e:]
open(bp, "w", encoding="utf-8").write(b)
print("references.bib ok")
