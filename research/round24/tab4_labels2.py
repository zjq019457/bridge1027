P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
EDITS = {
    "main.tex": [(r"\ + sentence padding (\spk{}) &", r"\ + sentence padding &")],
    "main_zh.tex": [(r"\ + 句子对齐补全（\spk{}） &", r"\ + 句子对齐补全 &")],
}
for f, eds in EDITS.items():
    path = P + "\\" + f
    t = open(path, encoding="utf-8").read()
    for old, new in eds:
        assert t.count(old) == 1, (f, old)
        t = t.replace(old, new)
    open(path, "w", encoding="utf-8").write(t)
    print(f, "ok")
