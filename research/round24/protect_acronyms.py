"""Find title words with 2+ capitals (or a capital after the first letter) that are not inside braces; protect them."""
import re, shutil, sys
P = r"C:\Users\dell\Desktop\BridgePack_ACL\paper\references.bib"
b = open(P, encoding="utf-8").read()
fixes = []


def protect(m):
    title = m.group(2)
    out, depth, i = [], 0, 0
    # walk the title, wrap unbraced tokens that contain an inner capital or 2+ capitals
    tokens = re.split(r"(\{|\}|\s+|[:,;()])", title)
    for tok in tokens:
        if tok == "{": depth += 1; out.append(tok); continue
        if tok == "}": depth -= 1; out.append(tok); continue
        if depth == 0 and tok and re.search(r"[A-Z]", tok[1:]) and re.fullmatch(r"[A-Za-z0-9.\-]+", tok):
            fixes.append(tok); out.append("{" + tok + "}")
        else:
            out.append(tok)
    return m.group(1) + "".join(out) + m.group(3)


new = re.sub(r"(\btitle\s*=\s*\{)((?:[^{}]|\{[^{}]*\})*)(\})", protect, b)
print("protected:", fixes)
if "--apply" in sys.argv and new != b:
    shutil.copy(P, P + ".bak_r76")
    open(P, "w", encoding="utf-8").write(new)
    print("written")
