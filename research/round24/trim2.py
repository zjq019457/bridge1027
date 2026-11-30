"""Drop the last sentence of the 'Implications for compression research' paragraph (repeated in Deployment)."""
import re, shutil
D = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
for name, pat in (("main.tex", r" ?[^.\n]*needs only the downstream tokenizer[^.\n]*default packer[^.\n]*\."),
                  ("main_zh.tex", r"[^。\n]*只需要下游[^。\n]*默认打包器[^。\n]*。")):
    p = D + "\\" + name
    t = open(p, encoding="utf-8").read()
    m = list(re.finditer(pat, t))
    assert len(m) == 1, (name, len(m))
    print(name, "removing:", m[0].group(0).strip()[:160])
    t = t[:m[0].start()] + t[m[0].end():]
    shutil.copy(p, p + ".bak_r44")
    open(p, "w", encoding="utf-8", newline="").write(t)
