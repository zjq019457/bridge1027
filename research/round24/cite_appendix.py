D = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
EDITS = (
    ("main.tex", r"on every model tested (Tables~\ref{tab:main} and~\ref{tab:trained}).",
                 r"on every model tested (Tables~\ref{tab:main} and~\ref{tab:trained}, Appendix~\ref{app:trained})."),
    ("main_zh.tex", r"（表~\ref{tab:main} 和表~\ref{tab:trained}）。只用六分之一",
                    r"（表~\ref{tab:main}、表~\ref{tab:trained} 和附录~\ref{app:trained}）。只用六分之一"),
)
for name, old, new in EDITS:
    p = D + "\\" + name
    t = open(p, encoding="utf-8").read()
    if new in t:
        print(name, "already done"); continue
    assert t.count(old) == 1, (name, t.count(old))
    open(p, "w", encoding="utf-8", newline="").write(t.replace(old, new))
    print(name, "ok")
