"""Citation fixes after the second check: ARAGOG wording (EN/ZH), SnapKV authors and venue, C-Pack published version,
StreamingLLM/H2O/KIVI published versions, EXIT pages, Lewis accents, IRCoT booktitle."""
import re, shutil
P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"

TEX = {
    "main.tex": [(r"and sentence-window retrieval has been reported to underperform fixed-size chunks \citep{eibich2024aragog}.",
                  r"and sentence-window retrieval has been reported to retrieve precisely but to yield lower answer similarity \citep{eibich2024aragog}.")],
    "main_zh.tex": [(r"并有报告指出句子窗口检索不如固定大小切块 \citep{eibich2024aragog}。",
                     r"并有报告指出句子窗口检索的检索精度高，但答案相似度较低 \citep{eibich2024aragog}。")],
}

ENTRIES = {
"li2024snapkv": r"""@inproceedings{li2024snapkv,
  title={{SnapKV}: {LLM} Knows What You are Looking for Before Generation},
  author={Li, Yuhong and Huang, Yingbing and Yang, Bowen and Venkitesh, Bharat and Locatelli, Acyr and Ye, Hanchen and Cai, Tianle and Lewis, Patrick and Chen, Deming},
  booktitle={Advances in Neural Information Processing Systems},
  volume={37},
  pages={22947--22970},
  year={2024}
}""",
"xiao2023cpack": r"""@inproceedings{xiao2023cpack,
  title={{C-Pack}: Packed Resources For General {C}hinese Embeddings},
  author={Xiao, Shitao and Liu, Zheng and Zhang, Peitian and Muennighoff, Niklas and Lian, Defu and Nie, Jian-Yun},
  booktitle={Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval},
  pages={641--649},
  year={2024}
}""",
"xiao2023streamingllm": r"""@inproceedings{xiao2023streamingllm,
  title={Efficient Streaming Language Models with Attention Sinks},
  author={Xiao, Guangxuan and Tian, Yuandong and Chen, Beidi and Han, Song and Lewis, Mike},
  booktitle={Proceedings of the International Conference on Learning Representations},
  year={2024}
}""",
"zhang2023h2o": r"""@inproceedings{zhang2023h2o,
  title={{H2O}: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models},
  author={Zhang, Zhenyu and Sheng, Ying and Zhou, Tianyi and Chen, Tianlong and Zheng, Lianmin and Cai, Ruisi and Song, Zhao and Tian, Yuandong and R{\'e}, Christopher and Barrett, Clark and Wang, Zhangyang and Chen, Beidi},
  booktitle={Advances in Neural Information Processing Systems},
  volume={36},
  pages={34661--34710},
  year={2023}
}""",
"liu2024kivi": r"""@inproceedings{liu2024kivi,
  title={{KIVI}: A Tuning-Free Asymmetric 2bit Quantization for {KV} Cache},
  author={Liu, Zirui and Yuan, Jiayi and Jin, Hongye and Zhong, Shaochen and Xu, Zhaozhuo and Braverman, Vladimir and Chen, Beidi and Hu, Xia},
  booktitle={Proceedings of the 41st International Conference on Machine Learning},
  year={2024}
}""",
}
FIELD = [
    ("hwang2025exit", "year={2025}", "pages={4895--4924},\n  year={2025}"),
    ("lewis2020retrieval", "Kuttler, Heinrich", r"K{\"u}ttler, Heinrich"),
    ("lewis2020retrieval", "Rocktaschel, Tim", r"Rockt{\"a}schel, Tim"),
    ("trivedi2023interleaving", "Association for Computational Linguistics}", "Association for Computational Linguistics (Volume 1: Long Papers)}"),
]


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


for f, eds in TEX.items():
    path = P + "\\" + f
    shutil.copy(path, path + ".bak_r75")
    t = open(path, encoding="utf-8").read()
    for old, new in eds:
        assert t.count(old) == 1, (f, old[:60], t.count(old))
        t = t.replace(old, new)
    open(path, "w", encoding="utf-8").write(t)
    print(f, "ok")

bp = P + r"\references.bib"
shutil.copy(bp, bp + ".bak_r75")
b = open(bp, encoding="utf-8").read()
for key, ent in ENTRIES.items():
    s, e = entry_span(b, key); b = b[:s] + ent + b[e:]
for key, old, new in FIELD:
    s, e = entry_span(b, key); body = b[s:e]
    assert body.count(old) == 1, (key, old, body.count(old))
    b = b[:s] + body.replace(old, new) + b[e:]
open(bp, "w", encoding="utf-8").write(b)
print("references.bib ok")
