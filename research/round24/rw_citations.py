"""Related work: add 2024-2026 citations, each tied to an existing control; trim two Discussion paragraphs to keep page 8."""
import shutil, sys
P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"

WHY_EN = (r"\paragraph{Why does packing matter so much?} Under an exact budget, every duplicated token is a token not spent on evidence. Standard packing pads each top-ranked chunk independently, but top-ranked chunks are not independent: they cluster in the relevant passages, so their padding overlaps, and almost a quarter of a 1,024-token budget goes to text that is already in the context. Merging the padded ranges removes this waste: even without sentence-aligned padding, \spk{} raises F1 over chunk packing by 1.67 to 3.17 on every model, more than replacing BGE-small with BGE-large (Tables~\ref{tab:main} and~\ref{tab:components})." + "\n\n")
DEPLOY_EN = (r"\paragraph{Deployment.} \spk{} is training-free, runs before the model is called and outputs verbatim source text in document order, so the compressed context can be shown to users and traced back to its sources." + "\n\n")

EN = [
# --- 2.1 compression: Provence family, newer pruners, soft compression; verbatim output (replaces the Deployment paragraph)
(r"CPC scores sentences against the question with a trained encoder \citep{liskavets2025cpc}, EXIT classifies each retrieved sentence as useful or not with a fine-tuned LM \citep{hwang2025exit}, and RECOMP and CompAct train extractive or abstractive compressors \citep{xu2023recomp,yoon2024compact}. \spk{} is training-free, never edits text inside a kept passage, and is complementary to learned scorers: any of them can supply its ranking.",
 r"CPC scores sentences against the question with a trained encoder \citep{liskavets2025cpc}, EXIT classifies each retrieved sentence as useful or not with a fine-tuned LM \citep{hwang2025exit}, Provence prunes sentences with a cross-encoder that also reranks \citep{chirkova2025provence}, EnComp, LEAN and XProvence train lighter or multilingual pruners \citep{do2026encomp,lee2026lean,mohamed2026xprovence}, and RECOMP and CompAct train extractive or abstractive compressors \citep{xu2023recomp,yoon2024compact}; we compare with four of them under the same budget (Section~\ref{sec:external}). Soft compressors map passages to vectors that a trained or adapted reader consumes \citep{cheng2024xrag,louis2025pisco,louis2025oscar}. \spk{} is training-free, outputs verbatim source text that any reader can use and users can check, and is complementary to learned scorers: any of them can supply its ranking."),
# --- 2.2 value-side work, chunking, redundancy-aware selection tied to Table 4 controls
(r"diversity-aware selection \citep{carbonell1998mmr} and multi-hop retrieval \citep{xiong2021answering,trivedi2023interleaving} refine \emph{which} units are selected. We study the complementary question of how selected units are turned into a context under an exact budget, and show that this step alone moves F1 by 2--4 points.",
 r"diversity-aware selection \citep{carbonell1998mmr}, multi-hop retrieval \citep{xiong2021answering,trivedi2023interleaving} and stronger retrievers or enriched indices \citep{mangla2026upgrade} refine \emph{which} units are selected, and chunking work decides what the units are \citep{chen2024densex,duarte2024lumberchunker,sarthi2024raptor,zhao2026qeschunker,bennani2026chunking}. We study the complementary question of how selected units are turned into a context under an exact budget, and show that this step alone moves F1 by 2--4 points, about as much as replacing BGE-small with a cross-encoder reranker (Section~\ref{sec:agnostic}). Redundancy-aware selectors penalise chunks similar to those already chosen, greedily under a token budget \citep{peng2025adagres} or with an overlap gate \citep{khurshid2026bubble}; the duplication we measure is exact, created where the padded windows of neighbouring chunks overlap, so merging removes it without discarding any new text, and MMR re-ranking and skipping overlapping chunks both stay below \spk{} on every model (Table~\ref{tab:components})."),
# --- 2.2 neighbour expansion (SCAR) tied to LlamaIndex rows; OP-RAG tied to the document-order ablation
(r"and LlamaIndex auto-merging replaces sibling chunks by their parent. \citet{bala2026recall}",
 r"SCAR expands only to neighbours relevant to the question, since static windows and parent retrieval cost many tokens \citep{langlois2026scar}, and LlamaIndex auto-merging replaces sibling chunks by their parent; with the same BGE-small ranker, LlamaIndex's two retrievers stay below \spk{} at every budget on every model (Table~\ref{tab:main}). OP-RAG keeps retrieved chunks in document order \citep{yu2024oprag}; \spk{} does too, but keeps most of its gain without it: emitted in rank order, it still outperforms chunk packing on every model, by 1.11 to 2.91 F1 (Table~\ref{tab:components}). \citet{bala2026recall}"),
# --- 2.3 benchmarks; RAG vs long context
(r"LongBench \citep{bai2023longbench} evaluates QA over long inputs, and models under-use evidence in the middle of long contexts \citep{liu2024lost}.",
 r"LongBench \citep{bai2023longbench} and later benchmarks \citep{hsieh2024ruler,yen2025helmet,bai2025longbenchv2} evaluate long-context models, and models under-use evidence in the middle of long contexts \citep{liu2024lost}. Whether retrieval or the full context works better depends on the model and on the amount of retrieved text \citep{li2024selfroute,jin2025longcontext,yu2024oprag}; our best packed context scores above the full context on all four models with one sixth of its tokens (Section~\ref{sec:agnostic})."),
# --- 6.3 keeps the BGE-large comparison from the deleted Discussion paragraph
(r"\spk{} outperforms chunk packing on every model, by 1.67 to 3.17 F1, and removes almost all duplication",
 r"\spk{} outperforms chunk packing on every model, by 1.67 to 3.17 F1, more than replacing BGE-small with BGE-large, and removes almost all duplication"),
# --- Discussion
(WHY_EN, ""),
(r"Most work on context compression compares rankers or learned scorers with a fixed, simple packer. Our results suggest",
 r"Most work on context compression compares rankers or learned scorers with a fixed, simple packer, and a fixed compressor can hide most of a reader upgrade \citep{panthi2026compression}. Our results suggest"),
(DEPLOY_EN, ""),
]

WHY_ZH = (r"\paragraph{为什么打包如此重要？}在精确预算下，每个重复的 token 都是一个没有用在证据上的 token。标准打包对每个高排名块独立地进行补全，但高排名块之间并不独立：它们聚集在相关段落中，所以补全互相重叠，1,024 token 预算中近四分之一花在了上下文里已有的文字上。合并补全区间消除了这一浪费：即使不做句子对齐补全，\spk{} 也在每个模型上比切块打包高 1.67 到 3.17 F1，大于把 BGE-small 换成 BGE-large 的收益（表~\ref{tab:main} 和表~\ref{tab:components}）。" + "\n\n")
DEPLOY_ZH = (r"\paragraph{部署。}\spk{} 无需训练，在调用模型前运行，输出按原文顺序排列的逐字原文，因此压缩后的上下文可以展示给用户，并能追溯到原始出处。" + "\n\n")

ZH = [
(r"CPC 用训练过的编码器按问题给句子打分 \citep{liskavets2025cpc}，EXIT 用微调过的语言模型判断每个检索句子是否有用 \citep{hwang2025exit}，RECOMP 和 CompAct 则训练抽取式或生成式压缩器 \citep{xu2023recomp,yoon2024compact}。\spk{} 无需训练，从不改动保留段落内部的文字，并且与学习型打分器互补：任何打分器都可以为它提供排序。",
 r"CPC 用训练过的编码器按问题给句子打分 \citep{liskavets2025cpc}，EXIT 用微调过的语言模型判断每个检索句子是否有用 \citep{hwang2025exit}，Provence 用一个同时做重排序的交叉编码器剪除句子 \citep{chirkova2025provence}，EnComp、LEAN 和 XProvence 训练了更轻量或多语言的剪枝器 \citep{do2026encomp,lee2026lean,mohamed2026xprovence}，RECOMP 和 CompAct 则训练抽取式或生成式压缩器 \citep{xu2023recomp,yoon2024compact}；我们在相同预算下与其中四种进行了比较（第~\ref{sec:external} 节）。软压缩方法把段落映射为向量，由经过训练或适配的阅读模型读取 \citep{cheng2024xrag,louis2025pisco,louis2025oscar}。\spk{} 无需训练，输出逐字原文，任何阅读模型都能直接使用，用户也能核对，并且与学习型打分器互补：任何打分器都可以为它提供排序。"),
(r"考虑多样性的选择方法 \citep{carbonell1998mmr} 和多跳检索 \citep{xiong2021answering,trivedi2023interleaving} 改进的是\emph{选哪些}单元。我们研究的是与之互补的问题：在精确预算下，如何把选中的单元变成上下文；并且证明仅这一步就能让 F1 变化 2--4 分。",
 r"考虑多样性的选择方法 \citep{carbonell1998mmr}、多跳检索 \citep{xiong2021answering,trivedi2023interleaving} 以及更强的检索器或增强后的索引 \citep{mangla2026upgrade} 改进的是\emph{选哪些}单元，切块研究决定的则是单元本身 \citep{chen2024densex,duarte2024lumberchunker,sarthi2024raptor,zhao2026qeschunker,bennani2026chunking}。我们研究的是与之互补的问题：在精确预算下，如何把选中的单元变成上下文；并且证明仅这一步就能让 F1 变化 2--4 分，与把 BGE-small 换成交叉编码器重排序器的收益相当（第~\ref{sec:agnostic} 节）。考虑冗余的选择方法会惩罚与已选内容相似的切块，例如在 token 预算下贪心选择 \citep{peng2025adagres}，或用重叠门限过滤 \citep{khurshid2026bubble}；而我们测量的重复是逐字的，产生于相邻切块的补全窗口互相重叠之处，因此合并能去掉它而不丢弃任何新文字，MMR 重排序和跳过重叠切块这两种对照都在每个模型上低于 \spk{}（表~\ref{tab:components}）。"),
(r"LlamaIndex auto-merging 则用父切块替换兄弟切块。\citet{bala2026recall}",
 r"SCAR 只向与问题相关的相邻切块扩展，因为静态窗口和父切块检索要花很多 token \citep{langlois2026scar}，LlamaIndex auto-merging 则用父切块替换兄弟切块；在相同的 BGE-small 排序器下，LlamaIndex 的两种检索器在每个预算、每个模型上都低于 \spk{}（表~\ref{tab:main}）。OP-RAG 按原文顺序排列检索到的切块 \citep{yu2024oprag}；\spk{} 也按原文顺序输出，但不依赖这一点也保留了大部分提升：按排名顺序输出时，它仍在每个模型上比切块打包高 1.11 到 2.91 F1（表~\ref{tab:components}）。\citet{bala2026recall}"),
(r"LongBench \citep{bai2023longbench} 评测长输入上的问答，而模型对位于长上下文中间的证据利用不足 \citep{liu2024lost}。",
 r"LongBench \citep{bai2023longbench} 及后续基准 \citep{hsieh2024ruler,yen2025helmet,bai2025longbenchv2} 评测长上下文模型，而模型对位于长上下文中间的证据利用不足 \citep{liu2024lost}。检索与读取完整上下文孰优孰劣，取决于模型以及检索文本的多少 \citep{li2024selfroute,jin2025longcontext,yu2024oprag}；我们最好的打包上下文只用六分之一的 token，就在四个模型上都超过了完整上下文（第~\ref{sec:agnostic} 节）。"),
(r"即使不做句子对齐补全，\spk{} 也在每个模型上比切块打包高 1.67 到 3.17 F1，并几乎去掉了全部重复",
 r"即使不做句子对齐补全，\spk{} 也在每个模型上比切块打包高 1.67 到 3.17 F1，超过把 BGE-small 换成 BGE-large 的收益，并几乎去掉了全部重复"),
(WHY_ZH, ""),
(r"大多数上下文压缩工作在一个固定、简单的打包器上比较排序器或学习型打分器。我们的结果表明",
 r"大多数上下文压缩工作在一个固定、简单的打包器上比较排序器或学习型打分器，而固定的压缩器可能掩盖阅读模型升级带来的大部分提升 \citep{panthi2026compression}。我们的结果表明"),
(DEPLOY_ZH, ""),
]

BIB = r"""

% ---- added 2026-12-03: related-work coverage (metadata checked on arXiv abstract pages)
@article{yu2024oprag,
  title = {In Defense of {RAG} in the Era of Long-Context Language Models},
  author = {Yu, Tan and Xu, Anbang and Akkiraju, Rama},
  journal = {arXiv preprint arXiv:2409.01666},
  year = {2024}
}

@article{peng2025adagres,
  title = {{AdaGReS}: Adaptive Greedy Context Selection via Redundancy-Aware Scoring for Token-Budgeted {RAG}},
  author = {Peng, Chao and Wang, Bin and Long, Zhilei and Sheng, Jinfang},
  journal = {arXiv preprint arXiv:2512.25052},
  year = {2025}
}

@article{khurshid2026bubble,
  title = {Structure and Diversity Aware Context Bubble Construction for Enterprise Retrieval Augmented Systems},
  author = {Khurshid, Amir and Sehgal, Abhishek},
  journal = {arXiv preprint arXiv:2601.10681},
  year = {2026}
}

@inproceedings{langlois2026scar,
  title = {{SCAR}: Semantic Continuity-Aware Retrieval for Efficient Context Expansion in {RAG}},
  author = {Langlois, Nathana{\"e}l},
  booktitle = {Proceedings of the 35th ACM International Conference on Information and Knowledge Management},
  pages = {7416--7420},
  year = {2026}
}

@article{mangla2026upgrade,
  title = {Upgrade the Retriever First: What an {LLM} Call per Chunk Buys in {RAG}},
  author = {Mangla, Bhavik},
  journal = {arXiv preprint arXiv:2603.23533},
  year = {2026}
}

@article{bennani2026chunking,
  title = {A Systematic Analysis of Chunking Strategies for Reliable Question Answering},
  author = {Bennani, Sofia and Moslonka, Charles},
  journal = {arXiv preprint arXiv:2601.14123},
  year = {2026}
}

@article{zhao2026qeschunker,
  title = {{QESChunker}: A Single Objective Unifies Overlapping and Non-Overlapping Chunking for {RAG}},
  author = {Zhao, Yifan and Zhao, Qianyang and Guan, Xinyu and Wei, Kai and Deng, Yuming},
  journal = {arXiv preprint arXiv:2610.36557},
  year = {2026}
}

@article{do2026encomp,
  title = {{EnComp}: Lightweight Encoder-Only Context Compression for Retrieval-Augmented Question Answering},
  author = {Do, Thao and Tran, Dinh Phu and Vo, An and Kim, Seon Kwon and Kim, Daeyoung},
  journal = {arXiv preprint arXiv:2603.09222},
  year = {2026}
}

@article{lee2026lean,
  title = {{LEAN}: Lightweight Evidence Extraction for Advanced Context Compression through Goal-aligned Training},
  author = {Lee, Seungyoon and Hong, Seongtae and Han, Sungbin and Lee, Jungseob and Park, Chanjun and Lim, Heuiseok},
  journal = {arXiv preprint arXiv:2612.03679},
  year = {2026}
}

@article{mohamed2026xprovence,
  title = {{XProvence}: Zero-Cost Multilingual Context Pruning for Retrieval-Augmented Generation},
  author = {Mohamed, Youssef and Elhoseiny, Mohamed and Formal, Thibault and Chirkova, Nadezhda},
  journal = {arXiv preprint arXiv:2601.18886},
  year = {2026}
}

@article{panthi2026compression,
  title = {Compression Is Not Evaluation-Neutral: Fixed {RAG} Compression Can Distort Reader Comparisons},
  author = {Panthi, Sugam and Abdelfattah, Rabab},
  journal = {arXiv preprint arXiv:2606.21807},
  year = {2026}
}

@inproceedings{cheng2024xrag,
  title = {{xRAG}: Extreme Context Compression for Retrieval-augmented Generation with One Token},
  author = {Cheng, Xin and Wang, Xun and Zhang, Xingxing and Ge, Tao and Chen, Si-Qing and Wei, Furu and Zhang, Huishuai and Zhao, Dongyan},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2024}
}

@article{louis2025pisco,
  title = {{PISCO}: Pretty Simple Compression for Retrieval-Augmented Generation},
  author = {Louis, Maxime and D{\'e}jean, Herv{\'e} and Clinchant, St{\'e}phane},
  journal = {arXiv preprint arXiv:2501.16075},
  year = {2025}
}

@article{louis2025oscar,
  title = {{OSCAR}: Online Soft Compression And Reranking},
  author = {Louis, Maxime and Formal, Thibault and D{\'e}jean, Herv{\'e} and Clinchant, St{\'e}phane},
  journal = {arXiv preprint arXiv:2504.07109},
  year = {2025}
}

@inproceedings{chen2024densex,
  title = {Dense {X} Retrieval: What Retrieval Granularity Should We Use?},
  author = {Chen, Tong and Wang, Hongwei and Chen, Sihao and Yu, Wenhao and Ma, Kaixin and Zhao, Xinran and Zhang, Hongming and Yu, Dong},
  booktitle = {Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing},
  pages = {15159--15177},
  year = {2024}
}

@inproceedings{duarte2024lumberchunker,
  title = {{LumberChunker}: Long-Form Narrative Document Segmentation},
  author = {Duarte, Andr{\'e} V. and Marques, Jo{\~a}o and Gra{\c{c}}a, Miguel and Freire, Miguel and Li, Lei and Oliveira, Arlindo L.},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2024},
  year = {2024}
}

@inproceedings{sarthi2024raptor,
  title = {{RAPTOR}: Recursive Abstractive Processing for Tree-Organized Retrieval},
  author = {Sarthi, Parth and Abdullah, Salman and Tuli, Aditi and Khanna, Shubh and Goldie, Anna and Manning, Christopher D.},
  booktitle = {The Twelfth International Conference on Learning Representations},
  year = {2024}
}

@inproceedings{li2024selfroute,
  title = {Retrieval Augmented Generation or Long-Context {LLMs}? A Comprehensive Study and Hybrid Approach},
  author = {Li, Zhuowan and Li, Cheng and Zhang, Mingyang and Mei, Qiaozhu and Bendersky, Michael},
  booktitle = {Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing: Industry Track},
  year = {2024}
}

@inproceedings{jin2025longcontext,
  title = {Long-Context {LLMs} Meet {RAG}: Overcoming Challenges for Long Inputs in {RAG}},
  author = {Jin, Bowen and Yoon, Jinsung and Han, Jiawei and Arik, Sercan O.},
  booktitle = {The Thirteenth International Conference on Learning Representations},
  year = {2025}
}

@inproceedings{bai2025longbenchv2,
  title = {{LongBench} v2: Towards Deeper Understanding and Reasoning on Realistic Long-context Multitasks},
  author = {Bai, Yushi and Tu, Shangqing and Zhang, Jiajie and Peng, Hao and Wang, Xiaozhi and Lv, Xin and Cao, Shulin and Xu, Jiazheng and Hou, Lei and Dong, Yuxiao and Tang, Jie and Li, Juanzi},
  booktitle = {Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year = {2025}
}

@inproceedings{hsieh2024ruler,
  title = {{RULER}: What's the Real Context Size of Your Long-Context Language Models?},
  author = {Hsieh, Cheng-Ping and Sun, Simeng and Kriman, Samuel and Acharya, Shantanu and Rekesh, Dima and Jia, Fei and Zhang, Yang and Ginsburg, Boris},
  booktitle = {First Conference on Language Modeling},
  year = {2024}
}

@inproceedings{yen2025helmet,
  title = {{HELMET}: How to Evaluate Long-Context Language Models Effectively and Thoroughly},
  author = {Yen, Howard and Gao, Tianyu and Hou, Minmin and Ding, Ke and Fleischer, Daniel and Izsak, Peter and Wasserblat, Moshe and Chen, Danqi},
  booktitle = {The Thirteenth International Conference on Learning Representations},
  year = {2025}
}
"""

texts, ok = {}, True
for fname, edits in (("main.tex", EN), ("main_zh.tex", ZH)):
    t = open(P + "\\" + fname, encoding="utf-8").read()
    for old, new in edits:
        if t.count(old) != 1:
            print("MISMATCH", fname, t.count(old), old[:70]); ok = False; continue
        t = t.replace(old, new)
    texts[fname] = t
b = open(P + "\\references.bib", encoding="utf-8").read()
for key in ("yu2024oprag", "peng2025adagres", "hyen2025helmet"):
    pass
dup = [k for k in __import__("re").findall(r"@\w+\{(\w+),", BIB) if "{" + k + "," in b]
if dup:
    print("BIB KEY ALREADY PRESENT", dup); ok = False
if ok and "--apply" in sys.argv:
    for fname, t in texts.items():
        shutil.copy(P + "\\" + fname, P + "\\" + fname + ".bak_r79")
        open(P + "\\" + fname, "w", encoding="utf-8").write(t)
        print(fname, "written")
    shutil.copy(P + "\\references.bib", P + "\\references.bib.bak_r79")
    open(P + "\\references.bib", "w", encoding="utf-8").write(b.rstrip("\n") + "\n" + BIB)
    print("references.bib written")
print("all matched" if ok else "fix mismatches first")
