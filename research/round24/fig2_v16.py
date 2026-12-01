"""Figure 2 v16 from the user's v12: card 3 (exact fill + backfill) 0.40 in narrower with its drawing scaled to fit and a
two-line title like the other cards; card 4 (document order) 0.40 in wider with its icon enlarged 1.25x and centred.
Edits existing shapes only (python-pptx); v12 itself is not touched."""
import copy
from pptx import Presentation
from pptx.util import Emu, Pt

D = r"C:\Users\dell\Desktop\BridgePack_ACL\paper"
IN = 914400
prs = Presentation(D + r"\fig_overview_v12.pptx")
S = {}


def walk(shapes):
    for sh in shapes:
        if sh.shape_type == 6:
            walk(sh.shapes)
        else:
            S[sh.shape_id] = sh


walk(prs.slides[0].shapes)


def geo(i, l=None, t=None, w=None, h=None):
    sh = S[i]
    if l is not None: sh.left = Emu(round(l * IN))
    if t is not None: sh.top = Emu(round(t * IN))
    if w is not None: sh.width = Emu(round(w * IN))
    if h is not None: sh.height = Emu(round(h * IN))


g = lambda i: tuple(v / IN for v in (S[i].left, S[i].top, S[i].width, S[i].height))

# ---------------- card 3: 7.068 .. 8.872 -> 7.068 .. 8.472
L3, W3old, DW = 7.068, 1.804, 0.40
s = (W3old - DW) / W3old
fx = lambda x: L3 + (x - L3) * s
geo(92, l=L3, w=W3old - DW)
ROWS = {  # shape id -> new (top, height)
    112: (2.470, 0.120), 113: (2.470, 0.120), 116: (2.470, 0.120),    # candidate G (too large), dashed
    119: (2.615, 0.140), 120: (2.615, 0.140),                         # row 1: packed A-E | free
    122: (2.855, 0.140), 123: (2.855, 0.140),                         # row 2: packed A-E | backfill F
    124: (2.450, 0.570),                                              # budget line
    114: (2.880, 0.120),                                              # (empty) budget label
}
for i, (t, h) in ROWS.items():
    l, _, w, _ = g(i)
    geo(i, l=fx(l), w=w * s, t=t, h=h)
geo(112, w=8.330 - g(112)[0])  # dashed candidate ends before the card edge
for i in (117, 118):  # the x mark: right after the dashed box, keep its size
    geo(i, l=8.345, t=2.490)
geo(92, t=2.412, h=1.089)  # align card 3 with cards 1 and 2 (2.412 .. 3.501)
l, t, w, h = g(172)  # down arrow between the rows
geo(172, l=fx(l), t=2.770, h=0.070)
# two-line title, like 'sentence / padding'
title = S[125]
p = title.text_frame.paragraphs[0]
runs = p.runs
runs[0].text = "exact fill"
for r in runs[1:]:
    r._r.getparent().remove(r._r)
geo(125, l=L3 + 0.013, w=W3old - DW - 0.026, t=3.073, h=0.187)
new = copy.deepcopy(title._element)
title._element.addnext(new)
walk(prs.slides[0].shapes)  # refresh map (new shape shares the id; find it by text)
sp2 = [sh for sh in prs.slides[0].shapes if sh._element is new][0]
sp2.text_frame.paragraphs[0].runs[0].text = "+ backfill"
sp2.top = Emu(round(3.254 * IN))
sp2.name = "Rectangle 120b"
mx = max(int(e.get("id")) for e in prs.slides[0].shapes._spTree.iter() if e.tag.endswith("}cNvPr"))
new.find(".//{http://schemas.openxmlformats.org/presentationml/2006/main}cNvPr").set("id", str(mx + 1))

# ---------------- arrow card 3 -> card 4
l, t, w, h = g(96)
geo(96, l=l - DW)

# ---------------- card 4: 9.012 .. 9.928 -> 8.612 .. 9.928, icon x1.25, centred
L4, R4 = 9.012 - DW, 9.928
cx_old, cx_new, yc, k = (9.012 + 9.928) / 2, (L4 + R4) / 2, 2.719, 1.25
geo(93, l=L4, w=R4 - L4, h=1.089)  # same height as the other cards
for i in (126, 127, 128, 129, 130, 131, 132):
    l, t, w, h = g(i)
    geo(i, l=cx_new + (l - cx_old) * k, t=yc + (t - yc) * k, w=w * k, h=h * k)
    for para in S[i].text_frame.paragraphs:
        for r in para.runs:
            if r.font.size:
                r.font.size = Pt(r.font.size.pt * k)
for i in (133, 134):
    l, t, w, h = g(i)
    geo(i, l=cx_new - w / 2)

prs.save(D + r"\fig_overview_v16.pptx")
print("saved v16; card3 width", round(W3old - DW, 3), "card4 width", round(R4 - L4, 3))
